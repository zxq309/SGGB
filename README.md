<div align="center">

# SGGB: Scale-Gated Gradient Bridging for Tiny Person Detection in Aerial Imagery

[![Status](https://img.shields.io/badge/Status-Under%20review%20(Chinese%20Journal%20of%20Aeronautics)-0072B2)](#citation)
[![Python](https://img.shields.io/badge/Python-3.11-5F5F5F)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-5F5F5F)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.80-5F5F5F)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-AGPL--3.0-5F5F5F)](LICENSE)

Xiangqing Zhang<sup>1,2,*</sup>, Yalong Zhang<sup>3</sup>, Zhiyi Zhang<sup>2</sup>, Chenyi Wang<sup>2</sup>, and Zhanhai Yang<sup>2</sup>

<sup>1</sup>Northwestern Polytechnical University &nbsp; <sup>2</sup>College of Mathematics and Computer Science, Yan'an University &nbsp; <sup>3</sup>Yangling Yuanshangyuan Intelligent Technology Co., Ltd.

<sup>*</sup>Corresponding author: zxq1991@mail.nwpu.edu.cn

<img src="assets/teaser.png" width="100%" alt="Tiny-person scene, P3 gradient change, and AP50 gain by object height"/>

</div>

**SGGB** reconnects the NMS-free one-to-one (o2o) head of YOLO26 to the shared feature pyramid during training. The forward pass is unchanged, and inference keeps the same parameters, FLOPs, and latency.

## News

| Date | Update |
|---|---|
| 2026-12-15 | README, figures, and all numbers synchronized with the revised manuscript |
| 2026-08-21 | Figures, tables, and documentation synchronized with the submitted manuscript |
| 2026-07-23 | SGGB, CDG, and DAS released as training-time extensions of Ultralytics YOLO26 |

## Abstract

Detecting persons that occupy only a few pixels in unmanned aerial vehicle (UAV) images remains a key bottleneck for search-and-rescue missions. Dual-head end-to-end detectors such as YOLO26 remove non-maximum suppression (NMS) by pairing a one-to-many (o2m) training head with a one-to-one (o2o) inference head. However, the shared feature pyramid is detached before the o2o head, so the head used at test time never updates the backbone and neck. This training-inference mismatch is most harmful to tiny objects that rely on the high-resolution P3 level. To address this problem, a scale-gated gradient bridge (SGGB) is proposed. SGGB replaces the stop-gradient with a forward-identity gate that passes a λ-scaled o2o gradient to the shared P3-P5 features, and a cosine schedule decays λ to zero to keep late training stable. SGGB adds no parameters, layers, or inference cost, and λ = 0 recovers the original detector exactly. Experiments with 34 training runs on TinyPerson, HERIDAL, and AFO show that SGGB improves the three-seed mean mAP50 on all three datasets. On TinyPerson, the official height-bin AP50 gain reaches +0.020 (+4.5%) for persons shorter than 10 pixels. At 1920-pixel input, the mean mAP50 rises by 0.009 and the seed-to-seed standard deviation drops by 55%.

## Results at a glance

| Item | Result |
|---|---|
| Tiny1 persons (`h < 10 px`), TinyPerson, 1280 px | AP50 **0.441 → 0.461** (+0.020, +4.5%) |
| TinyPerson, 1920 px, three seeds | mAP50 **0.538 → 0.547** (+0.009), SD **0.011 → 0.005** (−55%) |
| Cross-dataset, 1280 px, three seeds | mAP50 gain on all three datasets (+0.005 / +0.005 / +0.003) |
| Shared-feature gradient norm when the bridge opens | **1.45× – 2.03×** |
| Training overhead / inference cost | **< 2%** per step / **unchanged** (21 ms/img at 1920 px, RTX 4090) |

## Method

YOLO26 trains a dense o2m head and a sparse o2o head on one shared pyramid, but the o2o input is detached. The o2o loss therefore trains only its own head, while deployment uses the o2o head on features shaped by the o2m loss alone. SGGB feeds the o2o head with

```text
x_tilde_i = stopgrad(x_i) + lambda * (x_i - stopgrad(x_i)),   i in {P3, P4, P5}
```

In the forward pass `x_tilde_i = x_i`, so activations, logits, and losses stay the same. In the backward pass, the shared features receive `w_m * g_m + lambda * w_o * g_o`. The coefficient follows `lambda(e) = (lambda_max / 2) * (1 + cos(pi * e / E_max))` with `lambda_max = 0.5`. Setting `lambda = 0` reproduces the original YOLO26, and the bridge is closed in evaluation mode.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="SGGB inside dual-head YOLO26"/>
</p>

<details>
<summary><b>Per-level operator and schedules</b></summary>
<br>
<p align="center">
  <img src="assets/bridge_schedule.png" width="100%" alt="Per-level SGGB operator and lambda schedules"/>
</p>
</details>

<details>
<summary><b>Negative controls: CDG and DAS</b></summary>
<br>

CDG (`beta`) projects conflicting o2m/o2o gradients at each position. DAS (`w`) adds a one-way penalty when the o2o score exceeds the o2m score. Neither gives a reliable gain over SGGB alone, so both are kept as negative controls.

<p align="center">
  <img src="assets/negative_controls.png" width="100%" alt="CDG and DAS negative controls"/>
</p>
</details>

## Results

### Input size and stability (TinyPerson)

| Input | Baseline mAP50 | SGGB-fixed (λ = 0.5) | SGGB-cosine | SD: baseline → cosine |
|---:|---:|---:|---:|---:|
| 640 | 0.315 | 0.326 | – | – |
| 1280 | 0.492 ± 0.004 | 0.497 ± 0.013 | **0.497 ± 0.006** | 0.004 → 0.006 |
| 1920 | 0.538 ± 0.011 | 0.541 | **0.547 ± 0.005** | 0.011 → **0.005** |

Values with ± are three-seed mean ± SD; others are seed 0. The fixed gate raises the SD at 1280 px by 3.3×; cosine decay keeps training stable.

<p align="center">
  <img src="assets/resolution_stability.png" width="100%" alt="mAP50 and gain across input sizes"/>
</p>

### Cross-dataset results (1280 px, three seeds)

| Dataset | Scene | Train / val images | Baseline mAP50 | SGGB-cosine mAP50 | Gain |
|---|---|---:|---:|---:|---:|
| TinyPerson | Coastal | 717 / 100 | 0.492 ± 0.004 | **0.497 ± 0.006** | **+0.005** |
| HERIDAL | Wilderness | 978 / 101 | 0.715 ± 0.010 | **0.720 ± 0.006** | **+0.005** |
| AFO | Water surface | 1,896 / 211 | 0.957 ± 0.001 | **0.960 ± 0.002** | **+0.003** |

### Gains by object height (TinyPerson official protocol, 1280 px, seed 0)

| Height bin | #GT | Baseline AP50 | SGGB-cosine AP50 | Gain |
|---|---:|---:|---:|---:|
| Tiny1 (`h < 10 px`) | 535 | 0.441 | **0.461** | **+0.020 (+4.5%)** |
| Tiny2 (`10 ≤ h < 20 px`) | 709 | 0.461 | **0.477** | **+0.016 (+3.5%)** |
| Small (`20 ≤ h < 32 px`) | 369 | 0.462 | **0.470** | +0.008 (+1.7%) |
| Medium (`h ≥ 32 px`) | 526 | 0.486 | **0.492** | +0.007 (+1.4%) |
| All | 2,139 | 0.454 | **0.468** | +0.013 (+2.9%) |

The gain decreases as objects become larger. COCO-style AP_L drops by 0.039, which is reported as a limitation.

<p align="center">
  <img src="assets/object_size_gain.png" width="100%" alt="AP50 by object height and COCO-style size metrics"/>
</p>

### Comparison under the same protocol (TinyPerson val, 1280 px)

| Model | Seeds | mAP50 | mAP50-95 |
|---|---:|---:|---:|
| YOLOv8-S | 0 | 0.466 | 0.160 |
| YOLOv10-S | 0 | 0.461 | 0.157 |
| YOLO26-S | 0, 1, 2 | 0.492 ± 0.004 | 0.174 |
| **YOLO26-S + SGGB-cosine** | **0, 1, 2** | **0.497 ± 0.006** | **0.176** |

### Gradient probes

Ratio of shared backbone/neck gradient norms with `lambda = 0.5` and `lambda = 0` (same weights, same batches):

| Dataset | Baseline weights | SGGB weights |
|---|---:|---:|
| TinyPerson | 1.45× | 1.50× |
| HERIDAL | 1.59× | 1.60× |
| AFO | 2.03× | 1.49× |

The largest spatial change appears on the stride-8 P3 map, which matches the Tiny1/Tiny2 gains.

<p align="center">
  <img src="assets/mechanism_evidence.png" width="100%" alt="Module-wise gradient ratios and spatial gradient maps"/>
</p>

<details>
<summary><b>Training curves and precision-recall curves</b></summary>
<br>
<p align="center">
  <img src="assets/convergence.png" width="100%" alt="Validation mAP50 full trajectory and late-stage convergence at 1280 px"/>
</p>
<p align="center">
  <img src="assets/pr_f1_curves.png" width="100%" alt="Precision-recall curves on three datasets"/>
</p>
</details>

### Visual results

<p align="center">
  <img src="assets/detection_compare.jpg" width="85%" alt="TinyPerson baseline vs. SGGB"/>
</p>

<details>
<summary><b>HERIDAL and AFO</b></summary>
<br>
<p align="center">
  <img src="assets/cross_dataset_compare.jpg" width="85%" alt="HERIDAL and AFO baseline vs. SGGB"/>
</p>
</details>

<details>
<summary><b>Failure cases</b></summary>
<br>

Both models still fail on bright rocks, sun glare on water, low-contrast waves, and forest edges. Gradient bridging does not solve severe appearance confusion.

<p align="center">
  <img src="assets/failure_modes.jpg" width="85%" alt="Failure cases shared by baseline and SGGB"/>
</p>
</details>

## Installation

```bash
# Option 1: Docker (environment used in the paper)
docker compose up -d
pip install -e .

# Option 2: Conda
conda create -n sggb python=3.11 -y
conda activate sggb
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

Set the dataset root (for example `/datasets` in Docker) so that the paths in `configs/*.yaml` resolve.

## Usage

All switches are environment variables. No source edits are needed.

| Variable | Meaning | Paper setting |
|---|---|---|
| `SGGB_LAMBDA` | Bridge coefficient `lambda_max` | `0.5` |
| `SGGB_SCHEDULE` | `cosine` or empty (fixed) | `cosine` |
| `CDG_BETA` | CDG projection strength (negative control) | `0.0` |
| `DAS_W` | DAS penalty weight (negative control) | `0.0` |

```bash
# Baseline YOLO26-S
export SGGB_LAMBDA=0.0 CDG_BETA=0.0 DAS_W=0.0
unset SGGB_SCHEDULE

# SGGB-cosine (recommended)
export SGGB_LAMBDA=0.5 SGGB_SCHEDULE=cosine CDG_BETA=0.0 DAS_W=0.0

yolo detect train model=yolo26s.pt data=configs/tinyperson.yaml \
  imgsz=1280 epochs=100 batch=4 amp=False
```

## Reproduce the paper

```bash
# 1. Baseline and SGGB-cosine, seeds 0-2, 1280 px
bash run_dataset_suite.sh tinyperson configs/tinyperson.yaml yolo26s.pt 0
bash run_dataset_suite.sh heridal    configs/heridal.yaml    yolo26s.pt 0
bash run_dataset_suite.sh afo        configs/afo.yaml        yolo26s.pt 0

# 2. Gradient probe on a trained checkpoint
python gradflow_probe.py --weights runs/detect/<run>/weights/best.pt \
  --data configs/tinyperson.yaml --imgsz 1280 --lam 0.5 --device 0

# 3. Unit and gradient-flow tests
pytest -q tests/test_cdg_math.py tests/test_cdg_gradflow.py
```

| Setting | Value |
|---|---|
| Model | YOLO26-S, COCO-pretrained (122 layers, 9.47 M parameters, 20.5 GFLOPs) |
| Optimizer | AdamW, lr 2e-3, cosine decay, 100 epochs, Mosaic off at epoch 90 |
| Batch | 4 at 640/1280 px, 2 at 1920 px; AMP disabled |
| Hardware | One RTX 4090 (24 GB), PyTorch 2.4.0, CUDA 12.4 |
| Scale | 34 runs, about 200 GPU hours; seeds {0, 1, 2} for main settings |

## Repository structure

```text
├── ultralytics/              # Ultralytics 8.4.80 with SGGB/CDG/DAS
│   ├── nn/modules/head.py    # SGGB bridge and lambda schedule
│   ├── utils/cdg.py          # CDG fork and configuration readers
│   ├── utils/loss.py         # DAS loss
│   └── engine/trainer.py     # Epoch injection for schedules
├── tests/                    # 6 unit tests + 3 gradient-flow tests
├── configs/                  # TinyPerson, HERIDAL, and AFO dataset YAMLs
├── assets/                   # Figures from the paper
├── docker/                   # Reproducible environments
├── run_dataset_suite.sh      # Three-seed baseline/SGGB suite
├── gradflow_probe.py         # Gradient amplification probe
└── RESEARCH_CHANGES.md       # Implementation map
```

## Citation

```bibtex
@article{zhang2026sggb,
  title   = {Scale-Gated Gradient Bridging for Tiny Person Detection in Aerial Imagery},
  author  = {Zhang, Xiangqing and Zhang, Yalong and Zhang, Zhiyi and Wang, Chenyi and Yang, Zhanhai},
  journal = {Chinese Journal of Aeronautics},
  year    = {2026},
  note    = {under review}
}
```

## Acknowledgement and license

This work was supported by the National Natural Science Foundation of China (62601652), the Postdoctoral Fellowship Program (Grade C) of the China Postdoctoral Science Foundation (GZC20260308), the Natural Science Basic Research Program of Shaanxi Province (2023JC-YBQN-923), and the Science and Technology Program of Yan'an (2025-GYGG-004).

This code is built on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) v8.4.80 and follows the [AGPL-3.0 license](LICENSE). Please also cite the TinyPerson, HERIDAL, and AFO dataset papers when using these datasets.
