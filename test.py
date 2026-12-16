"""Inference script for DCRNet on COD benchmarks or custom RGB image folders."""

import argparse
import os

import numpy as np
from PIL import Image
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from tqdm import tqdm

from MyNet import DCRNet
from utils import CODTestDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with trained DCRNet")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained DCRNet checkpoint (.pth)")
    parser.add_argument("--channel", type=int, default=96, help="Decoder channel width (must match training)")
    parser.add_argument("--img_size", type=int, default=416, help="Inference input size")

    parser.add_argument("--data_root", type=str, default="./data/TestDataset",
                        help="Root directory containing benchmark subfolders (CAMO, COD10K, NC4K, CHAMELEON)")
    parser.add_argument("--datasets", nargs="+", default=["CAMO", "COD10K", "NC4K", "CHAMELEON"],
                        help="Benchmark datasets to run inference on")
    parser.add_argument("--image_dir", type=str, default="",
                        help="Optional single folder of custom RGB images (overrides --data_root/--datasets)")
    parser.add_argument("--save_dir", type=str, default="./results/dcrnet_pvtv2_b4",
                        help="Output directory for predicted camouflage maps")
    parser.add_argument("--gpu_id", type=str, default="0", help="CUDA device id")
    return parser.parse_args()


@torch.no_grad()
def predict_folder(model, image_root, gt_root, save_dir, img_size, desc="Infer"):
    os.makedirs(save_dir, exist_ok=True)
    dataset = CODTestDataset(image_root=image_root, gt_root=gt_root, test_size=img_size)
    device = next(model.parameters()).device

    for i in tqdm(range(len(dataset)), desc=desc):
        image, gt, orig_hw, save_name = dataset[i]
        target_hw = gt.shape[:2] if gt is not None else orig_hw

        image = image.to(device, non_blocking=True)
        _, _, _, _, pred_logits = model(image)

        pred = F.interpolate(pred_logits, size=target_hw, mode="bilinear", align_corners=False)
        pred = pred.sigmoid().squeeze().cpu().numpy()
        pred_uint8 = np.clip(pred * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(pred_uint8).save(os.path.join(save_dir, save_name))


def main():
    opt = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DCRNet(channel=opt.channel, pretrained=False).to(device)
    state_dict = torch.load(opt.ckpt, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[Model] Loaded DCRNet strictly from {opt.ckpt}")

    if opt.image_dir:
        predict_folder(model, opt.image_dir, None, opt.save_dir, opt.img_size, desc="Custom")
        print(f"[Done] Predictions saved to {opt.save_dir}")
        return

    for ds_name in opt.datasets:
        ds_dir = os.path.join(opt.data_root, ds_name)
        img_root = os.path.join(ds_dir, "Imgs")
        gt_root = os.path.join(ds_dir, "GT")
        if not os.path.isdir(img_root):
            print(f"[Skip] Missing directory: {img_root}")
            continue
        out_dir = os.path.join(opt.save_dir, ds_name)
        predict_folder(model, img_root, gt_root if os.path.isdir(gt_root) else None, out_dir, opt.img_size, desc=ds_name)
        print(f"[Done] {ds_name} -> {out_dir}")


if __name__ == "__main__":
    main()
