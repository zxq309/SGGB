# SGGB: Scale-Gated Gradient Bridging for Tiny Person Detection in Aerial Imagery

![Status](https://img.shields.io/badge/Status-Submitted%20to%20IEEE%20TGRS-blue)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-AGPL--3.0-lightgrey)](LICENSE)

Official implementation of **"Scale-Gated Gradient Bridging for Tiny Person Detection in Aerial Imagery"**, submitted to *IEEE Transactions on Geoscience and Remote Sensing*.

Xiangqing Zhang, Yan Feng, Shun Zhang, Nan Wang, Guohua Lu, and Shaohui Mei

<p align="center">
  <img src="assets/teaser.png" width="1000" alt="SGGB concept overview"/>
</p>

## News

- **[2026-08-21]** Synchronized the figures, tables, experimental totals, and documentation with the latest submitted manuscript.
- **[2026-07-23]** Released the SGGB, CDG, and DAS training-time extensions for Ultralytics YOLO26.

## Abstract

NMS-free dual-head detectors train a dense one-to-many (o2m) head together with a sparse one-to-one (o2o) head, but the o2o head consumes detached shared features. Its supervision therefore cannot shape the backbone and neck representations used at inference. **Scale-Gated Gradient Bridging (SGGB)** reopens this blocked path with a forward-identical, backward `lambda`-gated feature view. A cosine schedule gradually closes the bridge near convergence. SGGB adds no parameters, no inference cost, and no architectural change; `lambda = 0` exactly recovers the stock detector.

Across **34 training runs (about 200 GPU hours)** on TinyPerson, HERIDAL, and AFO, SGGB improves the end-to-end detector across datasets, resolutions, and seeds. The largest gain occurs on the tiniest TinyPerson bin (`h < 10 px`): **+0.020 AP50 (+4.5% relative)**. Cosine decay reduces run-to-run variance by up to **58%**. CDG and DAS are retained as controlled negative ablations.

## Highlights

- **Training-only change:** the deployed o2o graph, parameters, and latency are unchanged.
- **Exact ablation:** all switches off reproduces the stock YOLO26 path.
- **Tiny-object signature:** gains decrease as object height increases.
- **Mechanism evidence:** opening the bridge amplifies gradients on shared features by `1.45x-2.03x`.
- **Transparent negative results:** stronger CDG and DAS do not reliably improve on SGGB alone.

## Method

For each shared pyramid feature `x_i`, SGGB feeds the o2o head

```text
x_tilde_i = stopgrad(x_i) + lambda * (x_i - stopgrad(x_i))
```

The forward value equals `x_i`, while the o2o gradient entering shared features is scaled by `lambda`. With the recommended cosine schedule, `lambda` decays from `0.5` to `0` over training.

<p align="center">
  <img src="assets/overview.png" width="650" alt="SGGB gradient bridge and cosine schedule"/>
</p>

CDG (`beta`) tests whether conflicting o2m/o2o gradients should be projected, while DAS (`w`) penalizes over-confident o2o predictions relative to the o2m head. The submitted study identifies both as negative controls rather than recommended components.

## Results

### Cross-dataset generalization

YOLO26-S, input size 1280, three-seed mean +/- standard deviation:

| Dataset | Train / val images | Baseline mAP50 | SGGB-cosine mAP50 | Delta |
|---|---:|---:|---:|---:|
| TinyPerson | 717 / 100 | 0.492 +/- 0.004 | **0.497 +/- 0.006** | **+0.005** |
| HERIDAL | 978 / 101 | 0.715 +/- 0.010 | **0.720 +/- 0.006** | **+0.005** |
| AFO | 1,896 / 211 | 0.957 +/- 0.001 | **0.960 +/- 0.002** | **+0.003** |

### TinyPerson ablation panorama

The bridge is the only component with consistent positive gains. A fixed gate weakens as resolution increases, while the cosine schedule remains stable and produces the largest three-seed gain at 1920.

<p align="center">
  <img src="assets/ablation_panorama.png" width="1000" alt="SGGB ablation panorama"/>
</p>

### Official TinyPerson height-binned protocol

Input size 1280, seed 0:

| Height bin | Number of GT | Baseline AP50 | SGGB-cosine AP50 | Delta | Relative gain |
|---|---:|---:|---:|---:|---:|
| Tiny1 (`h < 10 px`) | 535 | 0.441 | **0.461** | **+0.020** | **+4.5%** |
| Tiny2 (`10 <= h < 20 px`) | 709 | 0.461 | **0.477** | **+0.016** | **+3.5%** |
| Small (`20 <= h < 32 px`) | 369 | 0.462 | **0.470** | +0.008 | +1.7% |
| Medium (`h >= 32 px`) | 526 | 0.486 | **0.492** | +0.007 | +1.4% |
| All | 2,139 | 0.454 | **0.468** | +0.013 | +2.9% |

<p align="center">
  <img src="assets/object_size_gain.png" width="500" alt="Object-size-dependent SGGB gains"/>
</p>

### Comparison under an identical protocol

TinyPerson validation split, input size 1280:

| Model | Parameters | Seeds | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8-S | 11.1 M | 0 | 0.466 | 0.160 |
| YOLOv10-S | 7.2 M | 0 | 0.461 | 0.157 |
| YOLO26-S | 9.47 M | 0, 1, 2 | 0.492 +/- 0.004 | 0.174 |
| **YOLO26-S + SGGB-cosine** | **9.47 M** | **0, 1, 2** | **0.497 +/- 0.006** | **0.176** |

### Mechanism verification

Gradient amplification is measured as the shared-feature gradient norm with `lambda = 0.5` divided by the norm with `lambda = 0`, using identical weights and batches.

| Dataset | Probed weights | Amplification |
|---|---|---:|
| TinyPerson | baseline | 1.45x |
| TinyPerson | SGGB-cosine | 1.50x |
| HERIDAL | baseline | 1.59x |
| HERIDAL | SGGB | 1.60x |
| AFO | baseline | 2.03x |
| AFO | SGGB-cosine | 1.49x |

<p align="center">
  <img src="assets/mechanism_evidence.png" width="1000" alt="Layer-wise and spatial gradient evidence"/>
</p>

### Precision-recall and F1 behavior

<p align="center">
  <img src="assets/pr_f1_curves.png" width="1000" alt="Precision-recall and F1 curves across datasets"/>
</p>

### Qualitative comparisons

TinyPerson at 1280 (top two rows) and 1920 (bottom two rows):

<p align="center">
  <img src="assets/detection_compare.jpg" width="1000" alt="TinyPerson baseline and SGGB detection comparison"/>
</p>

<details>
<summary>HERIDAL and AFO comparisons</summary>

<p align="center">
  <img src="assets/cross_dataset_compare.jpg" width="1000" alt="HERIDAL and AFO baseline and SGGB comparison"/>
</p>

</details>

<details>
<summary>Shared failure modes</summary>

SGGB does not solve every appearance bottleneck. Bright scree can still attract low-confidence hypotheses, and dense swimmers in sun-glitter water can remain missed by both models.

<p align="center">
  <img src="assets/failure_modes.jpg" width="850" alt="Failure modes shared by baseline and SGGB"/>
</p>

</details>

## Repository structure

```text
├── ultralytics/              # Ultralytics 8.4.80 with SGGB/CDG/DAS
│   ├── nn/modules/head.py    # SGGB bridge and lambda schedule
│   ├── utils/cdg.py          # CDG fork and configuration readers
│   ├── utils/loss.py         # DAS loss integration
│   └── engine/trainer.py     # Epoch injection for schedules
├── tests/
│   ├── test_cdg_math.py      # Six mathematical/unit tests
│   └── test_cdg_gradflow.py  # Gradient-flow and schedule endpoint tests
├── configs/                  # TinyPerson, HERIDAL, and AFO dataset YAMLs
├── assets/                   # Figures synchronized with the submitted paper
├── docker/                   # Reproducible environments
├── run_dataset_suite.sh      # Three-seed baseline/SGGB suite
├── gradflow_probe.py         # Gradient isolation and amplification probe
└── RESEARCH_CHANGES.md       # Implementation map and research scope
```

## Installation

```bash
# Docker environment used by the paper
docker compose up -d
pip install -e .

# Bare metal
conda create -n sggb python=3.11 -y
conda activate sggb
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

Set the dataset root (for example, `/datasets` in Docker) so that the relative paths in `configs/*.yaml` resolve correctly.

## Quick start

All mechanisms are controlled by environment variables; no source edits are required.

```bash
# Stock baseline
export SGGB_LAMBDA=0.0 CDG_BETA=0.0 DAS_W=0.0
unset SGGB_SCHEDULE

# Recommended paper configuration
export SGGB_LAMBDA=0.5 SGGB_SCHEDULE=cosine
export CDG_BETA=0.0 DAS_W=0.0

yolo detect train \
  model=yolo26s.pt \
  data=configs/tinyperson.yaml \
  imgsz=1280 epochs=100 batch=4 amp=False
```

Optional negative controls:

```bash
export CDG_BETA=0.25  # Cross-head gradient deconfliction
export DAS_W=0.1      # Disagreement-adaptive supervision
```

## Reproducing the core experiments

```bash
# Three seeds x {baseline, SGGB-cosine} at 1280
bash run_dataset_suite.sh tinyperson configs/tinyperson.yaml yolo26s.pt 0
bash run_dataset_suite.sh heridal   configs/heridal.yaml   yolo26s.pt 0
bash run_dataset_suite.sh afo       configs/afo.yaml       yolo26s.pt 0

# Gradient-flow probe for a trained checkpoint
python gradflow_probe.py \
  --weights runs/detect/<run>/weights/best.pt \
  --data configs/tinyperson.yaml --imgsz 1280 --device 0

# Mathematical and gradient-path checks
pytest -q tests/test_cdg_math.py tests/test_cdg_gradflow.py
```

Paper protocol: YOLO26-S initialized from official COCO-pretrained weights; AdamW with learning rate `0.002`; cosine learning-rate schedule; 100 epochs; AMP disabled; batch 4 at 640/1280 and batch 2 at 1920; single RTX 4090 24 GB. The study reports 34 runs and about 200 GPU hours in total.

## Citation

```bibtex
@article{zhang2026sggb,
  title   = {Scale-Gated Gradient Bridging for Tiny Person Detection in Aerial Imagery},
  author  = {Zhang, Xiangqing and Feng, Yan and Zhang, Shun and Wang, Nan and Lu, Guohua and Mei, Shaohui},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {submitted}
}
```

## Acknowledgement and license

This repository is based on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) v8.4.80 and inherits the [AGPL-3.0 license](LICENSE). Please cite the original TinyPerson, HERIDAL, and AFO dataset papers when using those datasets.
