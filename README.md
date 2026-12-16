# DCRNet: Difference-Guided Contour Peeling and Semantic Residual Fusion Network for Camouflaged Object Detection

Official PyTorch implementation of **DCRNet** (*Difference-Guided Contour Peeling and Semantic Residual Fusion Network for Camouflaged Object Detection*).

**Authors:** Zhonghua Li<sup>1,2</sup>, Wenlong Song<sup>1</sup>, Hengliang Zhu<sup>1,2*</sup>, Shiyuan Long<sup>1</sup>  
<sup>1</sup> School of Computing and Data Science, Fujian University of Technology, Fuzhou 350118, China  
<sup>2</sup> School of Artificial Intelligence and Transportation Engineering, Fujian University of Technology, Fuzhou 350118, China  
<sup>*</sup> Corresponding author: `hengliang_zhu@fjut.edu.cn`

---

## Overview

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="DCRNet Architecture">
</p>

DCRNet is an end-to-end hierarchical camouflaged object detection (COD) framework built on **PVTv2-B4** with four synergistic components:

1. **Omni-scale Context Extractor (OCE)**: Integrates five residual-cascaded multi-scale and asymmetric strip-convolutional branches (`1x1`, `3x3`, `1x5 -> 5x1`, dilated `3x3`, and global context) with a **Grouped Dynamic Scale Router (DSR)** and a `7x7` **Spatial-Channel Coupled Gate (SC-Gate)** to adapt receptive fields across varying object scales and shapes.
2. **Contour Guidance Module (CGM)**: Progressively peels object contours top-down across all four scales under a learned deep **semantic envelope** and **confidence self-gating**, trained end-to-end with parameter-free **online `3x3` morphological boundary supervision** (requiring no external edge annotations).
3. **Semantic Residual Fusion Module (SRFM)**: Combines a **contour-protected multiplicative keep mask** (probabilistic union via De Morgan's law) with a multi-prototype **Bipolar Subspace Purifier (BSP)** to suppress shallow background clutter and separate visually similar foreground/background features.
4. **Full-Resolution Calibration Head (FRC)**: A lightweight (`9.09K` parameters, `9x9` receptive field) residual refinement head operating at original input resolution using upsampled predictions, boundary probabilities, compressed decoder features, and `9x9` local RGB contrast.

---

## Benchmark Performance

### Quantitative Results

Evaluated under the standard single-scale RGB COD protocol (`416 x 416`, PVTv2-B4 backbone, final epoch-50 checkpoint, no post-processing):

| Model | Backbone | Input | Params (M) | FLOPs (G) | CAMO ($S_\alpha$ / $F_\beta^\omega$ / $M$ / $E_\phi^m$) | COD10K ($S_\alpha$ / $F_\beta^\omega$ / $M$ / $E_\phi^m$) | NC4K ($S_\alpha$ / $F_\beta^\omega$ / $M$ / $E_\phi^m$) | CHAMELEON ($S_\alpha$ / $F_\beta^\omega$ / $M$ / $E_\phi^m$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DCRNet (Ours)** | PVTv2-B4 | `416x416` | **66.70** (4.66M decoder) | **57.35** | **0.887** / **0.853** / **0.041** / **0.938** | **0.886** / **0.814** / **0.020** / **0.942** | **0.900** / **0.862** / **0.028** / **0.945** | **0.920** / **0.882** / **0.022** / **0.963** |

*Note: FLOPs are counted as multiply-accumulate operations (MACs) via `fvcore`. On a single NVIDIA GeForce RTX 5060 Ti GPU (`batch size=1`, FP32), DCRNet runs at **25.90 FPS**.*

### Qualitative Comparisons

<p align="center">
  <img src="assets/qualitative.jpg" width="95%" alt="Qualitative Comparison">
</p>

---

## Repository Structure

```text
DCRNet/
├── assets/
│   ├── architecture.png        # Overall DCRNet architecture diagram
│   └── qualitative.jpg         # Visual comparisons against representative COD methods
├── lib/
│   ├── __init__.py
│   └── pvtv2.py                # PVTv2-B4 encoder backbone
├── utils/
│   ├── __init__.py
│   ├── dataloader.py           # Training and testing datasets (no external Edge/ folder needed)
│   ├── losses.py               # Hybrid E-loss + online morphological boundary Dice/posBCE loss
│   └── metrics.py              # Sliding-window AvgMeter
├── MyNet.py                    # OCE, CGM, SRFM (with BSP), FRC, and DCRNet
├── train.py                    # End-to-end training script
├── test.py                     # Multi-benchmark and custom-folder inference script
├── eval.py                     # Quantitative evaluation script (S_alpha, F_beta^w, M, E_phi^m)
├── profile_model.py            # Params, FLOPs (MACs), and GPU FPS profiler
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/asdwewqesfs/DCRNet.git
cd DCRNet
conda create -n dcrnet python=3.10 -y
conda activate dcrnet
pip install -r requirements.txt
```

---

## Data & Pretrained Weights Preparation

### 1. Datasets
Download the standard COD datasets ([COD10K](https://github.com/DengPingFan/SINet), [CAMO](https://sites.google.com/view/ltnghia/research/camo), [NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment), and CHAMELEON) and organize them as follows:

```text
data/
├── TrainDataset/          # Combined 4,040 training images (3,040 COD10K + 1,000 CAMO)
│   ├── Imgs/
│   └── GT/
└── TestDataset/
    ├── CAMO/
    │   ├── Imgs/
    │   └── GT/
    ├── COD10K/
    │   ├── Imgs/
    │   └── GT/
    ├── NC4K/
    │   ├── Imgs/
    │   └── GT/
    └── CHAMELEON/
        ├── Imgs/
        └── GT/
```

> **Note:** DCRNet generates binary contour targets online from `GT/` via a parameter-free `3x3` morphological gradient during training, so no pre-computed `Edge/` folder is needed.

### 2. Pretrained Backbone & Trained Checkpoints
- **ImageNet-1K PVTv2-B4 Backbone:** Download `pvt_v2_b4.pth` from the [official PVT v2 releases](https://github.com/whai362/PVT/releases/tag/v2) and place it at `./pretrained/pvt_v2_b4.pth` (or let `train.py` download it automatically).
- **Trained DCRNet Checkpoint & Prediction Maps:**
  - `DCRNet (PVTv2-B4, 416x416)` weights: *[Link to be released upon publication]*
  - Prediction maps on CAMO / COD10K / NC4K / CHAMELEON: *[Link to be released upon publication]*

---

## Usage

### Training

```bash
python train.py \
  --pretrained_backbone ./pretrained/pvt_v2_b4.pth \
  --train_root ./data/TrainDataset \
  --save_dir ./checkpoints/dcrnet_pvtv2_b4 \
  --img_size 416 \
  --epochs 50 \
  --batch_size 16 \
  --lr 8e-5
```

### Inference (Testing)

Run inference on all four standard COD benchmarks:

```bash
python test.py \
  --ckpt ./checkpoints/dcrnet_pvtv2_b4/Net_epoch_50.pth \
  --data_root ./data/TestDataset \
  --datasets CAMO COD10K NC4K CHAMELEON \
  --save_dir ./results/dcrnet_pvtv2_b4
```

Or run standalone inference on any custom folder of RGB images:

```bash
python test.py \
  --ckpt ./checkpoints/dcrnet_pvtv2_b4/Net_epoch_50.pth \
  --image_dir /path/to/your/images \
  --save_dir ./results/custom
```

### Evaluation

```bash
python eval.py \
  --pred_dir ./results/dcrnet_pvtv2_b4 \
  --gt_root ./data/TestDataset \
  --datasets CAMO COD10K NC4K CHAMELEON
```

### Complexity & Speed Profiling

```bash
python profile_model.py --img_size 416
```

---

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@article{li2026dcrnet,
  title   = {DCRNet: Difference-Guided Contour Peeling and Semantic Residual Fusion Network for Camouflaged Object Detection},
  author  = {Li, Zhonghua and Song, Wenlong and Zhu, Hengliang and Long, Shiyuan},
  journal = {Manuscript submitted for publication},
  year    = {2026}
}
```

---

## Acknowledgements

This codebase builds upon the open-source implementations of [PVT v2](https://github.com/whai362/PVT) and [PySODMetrics](https://github.com/lartpang/PySODMetrics). We thank the authors for making their work publicly available.

## Contact

For questions regarding the paper or code, please open a GitHub Issue or contact `hengliang_zhu@fjut.edu.cn`.
