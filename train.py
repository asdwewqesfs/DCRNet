"""Training script for DCRNet on Camouflaged Object Detection.

Default training configuration:
    - Backbone: PVTv2-B4 (ImageNet-1K pretrained, drop_path_rate=0.1)
    - Input size: 416 x 416
    - Epochs: 50, Batch size: 16
    - Optimizer: AdamW (lr=8e-5, weight_decay=1e-4, grad_clip=0.5)
    - Schedule: 3-epoch linear warmup + cosine annealing to 1e-6
    - Loss: Multi-scale hybrid E-loss + online 3x3 morphological edge loss (lambda=0.5)
"""

import argparse
import logging
import math
import os
import platform
from datetime import datetime

import torch
import torch.backends.cudnn as cudnn
from torch import optim

from MyNet import DCRNet
from utils import AvgMeter, dcrnet_loss, get_train_loader


def build_adamw_param_groups(model, lr, weight_decay):
    """Exempt 1D parameters, biases, norm layers, and learnable deltas from weight decay."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "delta" in name or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


def train_one_epoch(train_loader, model, optimizer, scaler, amp_dtype, use_amp, epoch, opt):
    model.train()
    total_step = len(train_loader)
    loss_all = 0.0
    loss_edge_meter = AvgMeter()
    loss_seg_meter = AvgMeter()

    for step, (images, gts) in enumerate(train_loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        images = images.cuda(non_blocking=True)
        gts = gts.cuda(non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            outputs = model(images)

        loss, seg_loss, edge_loss = dcrnet_loss(outputs, gts, edge_weight=opt.edge_weight)

        scaler.scale(loss).backward()
        if opt.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=opt.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        loss_all += loss.detach().item()
        loss_edge_meter.update(edge_loss.detach(), opt.batch_size)
        loss_seg_meter.update(seg_loss.detach(), opt.batch_size)

        if step % opt.log_interval == 0 or step == total_step:
            msg = (
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
                f"Epoch [{epoch:03d}/{opt.epochs:03d}] Step [{step:04d}/{total_step:04d}] "
                f"seg_loss: {loss_seg_meter.show():.4f}, edge_loss: {loss_edge_meter.show():.4f}"
            )
            print(msg)
            logging.info(msg)

    avg_loss = loss_all / max(1, total_step)
    logging.info(f"Epoch [{epoch:03d}/{opt.epochs:03d}] Avg Loss: {avg_loss:.4f}")

    if epoch >= opt.save_start_epoch or epoch == opt.epochs:
        ckpt_path = os.path.join(opt.save_dir, f"Net_epoch_{epoch}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"[Checkpoint] Saved: {ckpt_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train DCRNet for Camouflaged Object Detection")
    parser.add_argument("--pretrained_backbone", type=str, default="./pretrained/pvt_v2_b4.pth",
                        help="Path to ImageNet-1K pretrained pvt_v2_b4.pth (auto-downloads if missing)")
    parser.add_argument("--channel", type=int, default=96, help="Unified decoder channel width C")
    parser.add_argument("--drop_path_rate", type=float, default=0.1, help="Stochastic depth rate")

    parser.add_argument("--img_size", type=int, default=416, help="Training input resolution")
    parser.add_argument("--epochs", type=int, default=50, help="Total training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=8e-5, help="Initial learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum cosine annealing LR")
    parser.add_argument("--warmup_epochs", type=int, default=3, help="Linear warmup epochs")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--grad_clip", type=float, default=0.5, help="Gradient L2 norm clipping threshold")
    parser.add_argument("--edge_weight", type=float, default=0.5, help="Weight lambda_edge for CGM supervision")
    parser.add_argument("--no_amp", action="store_true", help="Disable automatic mixed precision (AMP)")

    parser.add_argument("--train_root", type=str, default="./data/TrainDataset",
                        help="Training dataset root containing Imgs/ and GT/")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/dcrnet_pvtv2_b4",
                        help="Directory for logs and checkpoints")
    parser.add_argument("--save_start_epoch", type=int, default=45, help="Save checkpoints from this epoch onward")
    parser.add_argument("--log_interval", type=int, default=20, help="Steps between log prints")
    parser.add_argument("--num_workers", type=int, default=0 if platform.system() == "Windows" else 8)
    parser.add_argument("--gpu_id", type=str, default="0", help="CUDA device id")
    return parser.parse_args()


def main():
    opt = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    cudnn.benchmark = True

    os.makedirs(opt.save_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(opt.save_dir, "train.log"),
        format="[%(asctime)s] %(message)s",
        level=logging.INFO,
        filemode="a",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.info(f"Config: {opt}")
    print(f"Config: {opt}")

    model = DCRNet(
        channel=opt.channel,
        pretrained=True,
        pretrained_path=opt.pretrained_backbone,
        drop_path_rate=opt.drop_path_rate,
    ).cuda()

    param_groups = build_adamw_param_groups(model, lr=opt.lr, weight_decay=opt.weight_decay)
    optimizer = optim.AdamW(param_groups, lr=opt.lr)

    def lr_lambda(curr_epoch):
        if opt.warmup_epochs > 0 and curr_epoch < opt.warmup_epochs:
            return 0.1 + 0.9 * (curr_epoch / float(opt.warmup_epochs))
        progress = (curr_epoch - opt.warmup_epochs) / float(max(1, opt.epochs - opt.warmup_epochs))
        min_ratio = opt.min_lr / opt.lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    train_loader = get_train_loader(
        image_root=os.path.join(opt.train_root, "Imgs"),
        gt_root=os.path.join(opt.train_root, "GT"),
        batch_size=opt.batch_size,
        train_size=opt.img_size,
        num_workers=opt.num_workers,
    )
    print(f"[Data] Training samples: {len(train_loader.dataset)} | Steps/epoch: {len(train_loader)}")

    use_amp = (not opt.no_amp) and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    print(f"[AMP] enabled={use_amp}, dtype={amp_dtype}, grad_scaler={scaler.is_enabled()}")

    try:
        for epoch in range(1, opt.epochs + 1):
            curr_lr = optimizer.param_groups[0]["lr"]
            msg = f">>> Epoch [{epoch:03d}/{opt.epochs:03d}] LR: {curr_lr:.6e}"
            print(msg)
            logging.info(msg)

            train_one_epoch(train_loader, model, optimizer, scaler, amp_dtype, use_amp, epoch, opt)
            scheduler.step()
    except KeyboardInterrupt:
        interrupt_path = os.path.join(opt.save_dir, "Net_interrupted.pth")
        torch.save(model.state_dict(), interrupt_path)
        print(f"[Interrupt] Saved checkpoint to {interrupt_path}")


if __name__ == "__main__":
    main()
