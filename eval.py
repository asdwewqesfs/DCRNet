"""Evaluation script for Camouflaged Object Detection benchmarks.

Computes standard COD metrics via py_sod_metrics:
    - Structure-measure (S_alpha)
    - Weighted F-measure (F_beta^w)
    - Mean Absolute Error (M)
    - Mean Enhanced-alignment measure (E_phi^m)
"""

import argparse
import multiprocessing as mp
import os
from functools import partial

import numpy as np
from PIL import Image
from py_sod_metrics import Emeasure, Fmeasure, MAE, Smeasure, WeightedFmeasure
from tqdm import tqdm

VALID_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".bmp")


def evaluate_single_dataset(dataset_name, pred_dir, gt_root):
    mask_root = os.path.join(gt_root, dataset_name, "GT")
    pred_root = os.path.join(pred_dir, dataset_name)

    if not os.path.isdir(mask_root) or not os.path.isdir(pred_root):
        print(f"[Warning] Skipping {dataset_name}: missing {mask_root} or {pred_root}")
        return dataset_name, None

    mask_names = [f for f in sorted(os.listdir(mask_root)) if f.lower().endswith(VALID_EXTS)]

    sm_metric = Smeasure()
    wfm_metric = WeightedFmeasure()
    mae_metric = MAE()
    em_metric = Emeasure()
    fm_metric = Fmeasure()

    for name in tqdm(mask_names, desc=dataset_name):
        gt_path = os.path.join(mask_root, name)
        pred_path = os.path.join(pred_root, name)
        if not os.path.isfile(pred_path):
            stem = os.path.splitext(name)[0]
            pred_path = os.path.join(pred_root, f"{stem}.png")

        if not os.path.isfile(gt_path) or not os.path.isfile(pred_path):
            raise FileNotFoundError(f"Failed to find GT ({gt_path}) or prediction ({pred_path}).")

        with Image.open(gt_path) as f_gt:
            gt = np.asarray(f_gt.convert("L"), dtype=np.uint8)
        with Image.open(pred_path) as f_pred:
            if f_pred.size != (gt.shape[1], gt.shape[0]):
                f_pred = f_pred.resize((gt.shape[1], gt.shape[0]), Image.BILINEAR)
            pred = np.asarray(f_pred.convert("L"), dtype=np.uint8)

        sm_metric.step(pred=pred, gt=gt)
        wfm_metric.step(pred=pred, gt=gt)
        mae_metric.step(pred=pred, gt=gt)
        em_metric.step(pred=pred, gt=gt)
        fm_metric.step(pred=pred, gt=gt)

    sm = sm_metric.get_results()["sm"]
    wfm = wfm_metric.get_results()["wfm"]
    mae = mae_metric.get_results()["mae"]
    em = em_metric.get_results()["em"]
    fm = fm_metric.get_results()["fm"]

    return dataset_name, {
        "S_alpha": float(sm),
        "F_beta_w": float(wfm),
        "MAE": float(mae),
        "E_phi_m": float(em["curve"].mean()),
        "E_phi_max": float(em["curve"].max()),
        "E_phi_adp": float(em["adp"]),
        "F_beta_m": float(fm["curve"].mean()),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DCRNet prediction maps on COD benchmarks")
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="Directory containing per-dataset prediction folders (e.g., ./results/dcrnet_pvtv2_b4)")
    parser.add_argument("--gt_root", type=str, default="./data/TestDataset",
                        help="Test dataset root containing <Dataset>/GT/")
    parser.add_argument("--datasets", nargs="+", default=["CAMO", "COD10K", "NC4K", "CHAMELEON"])
    parser.add_argument("--num_workers", type=int, default=4, help="Number of parallel dataset workers")
    parser.add_argument("--save_txt", type=str, default="", help="Optional path to append formatted metrics")
    return parser.parse_args()


def main():
    opt = parse_args()
    eval_fn = partial(evaluate_single_dataset, pred_dir=opt.pred_dir, gt_root=opt.gt_root)

    workers = min(max(1, opt.num_workers), len(opt.datasets))
    if workers > 1:
        with mp.Pool(processes=workers) as pool:
            outputs = dict(pool.map(eval_fn, opt.datasets))
    else:
        outputs = dict(eval_fn(ds) for ds in opt.datasets)

    header = f"{'Dataset':<12s} | {'S_alpha':>8s} | {'F_beta^w':>8s} | {'MAE':>8s} | {'E_phi^m':>8s}"
    sep = "-" * len(header)
    lines = ["", sep, header, sep]
    for ds in opt.datasets:
        res = outputs.get(ds)
        if res is None:
            continue
        lines.append(
            f"{ds:<12s} | {res['S_alpha']:8.3f} | {res['F_beta_w']:8.3f} | "
            f"{res['MAE']:8.3f} | {res['E_phi_m']:8.3f}"
        )
    lines.append(sep)
    report = "\n".join(lines)
    print(report)

    if opt.save_txt:
        with open(opt.save_txt, "a", encoding="utf-8") as f:
            f.write(f"Predictions: {opt.pred_dir}\n{report}\n")


if __name__ == "__main__":
    main()
