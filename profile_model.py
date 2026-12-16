"""Complexity and inference speed profiler for DCRNet.

Measures:
    - Total and per-module parameter counts (Params)
    - Computational complexity (FLOPs, counted as MACs via fvcore)
    - End-to-end GPU inference speed (FPS, batch size 1, FP32)
"""

import argparse

import torch
import torch.backends.cudnn as cudnn

from MyNet import DCRNet


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def parse_args():
    parser = argparse.ArgumentParser(description="Profile DCRNet Params, FLOPs (MACs), and FPS")
    parser.add_argument("--channel", type=int, default=96)
    parser.add_argument("--img_size", type=int, default=416)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--trials", type=int, default=5)
    return parser.parse_args()


def main():
    opt = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = True
    model = DCRNet(channel=opt.channel, pretrained=False).to(device).eval()

    total_p = count_params(model)
    enc_p = count_params(model.context_encoder)
    oce_p = sum(count_params(getattr(model, f"reduce{i}")) for i in range(1, 5))
    cgm_p = count_params(model.cgm)
    anchor_p = count_params(model.anchor_head)
    srfm_p = sum(count_params(getattr(model, f"decoder{i}")) for i in range(2, 5))
    frc_p = count_params(model.frc)
    dec_p = total_p - enc_p

    print(f"Model: DCRNet (PVTv2-B4) | Input: 1x3x{opt.img_size}x{opt.img_size}")
    print(f"  Total Params   : {total_p / 1e6:.2f} M")
    print(f"  - Backbone     : {enc_p / 1e6:.2f} M")
    print(f"  - Decoder      : {dec_p / 1e6:.2f} M "
          f"(OCE={oce_p/1e6:.2f}M, CGM={cgm_p/1e6:.2f}M, "
          f"Anchor={anchor_p/1e6:.2f}M, SRFM={srfm_p/1e6:.2f}M, FRC={frc_p/1e3:.2f}K)")

    x = torch.randn(1, 3, opt.img_size, opt.img_size, device=device)

    try:
        from fvcore.nn import FlopCountAnalysis
        with torch.no_grad():
            fca = FlopCountAnalysis(model, (x,))
            fca.unsupported_ops_warnings(False)
            fca.uncalled_modules_warnings(False)
            macs_g = fca.total() / 1e9
        print(f"  FLOPs (MACs)   : {macs_g:.2f} G (via fvcore)")
    except ImportError:
        print("  FLOPs (MACs)   : skipped (install fvcore to measure MACs)")

    if device.type == "cuda":
        print(f"  Device         : {torch.cuda.get_device_name(0)}")
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        fps_list = []
        with torch.no_grad():
            for _ in range(opt.warmup):
                _ = model(x)
            torch.cuda.synchronize()
            for _ in range(opt.trials):
                starter.record()
                for _ in range(opt.iters):
                    _ = model(x)
                ender.record()
                torch.cuda.synchronize()
                ms_total = starter.elapsed_time(ender)
                fps_list.append(opt.iters / (ms_total / 1000.0))
        mean_fps = sum(fps_list) / len(fps_list)
        best_fps = max(fps_list)
        print(f"  Inference Speed: best={best_fps:.2f} FPS, mean={mean_fps:.2f} FPS (BS=1, FP32, {opt.trials} trials)")


if __name__ == "__main__":
    main()
