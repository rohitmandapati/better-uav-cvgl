# Better UAV CVGL

### Out-of-Distribution Detection for Reliable Cross-View UAV Geolocalization

Boston University — EC500: Foundations of Computer Vision

This project extends [Bearing-UAV](https://github.com/liukejia121/bearinguav) to improve the reliability of visual UAV geolocalization when the selected satellite reference region does not contain the UAV's true position.

We investigate reference coverage detection, learned rejection mechanisms, localization-preserving fine-tuning, reference-block recovery, and sequential navigation under unreliable visual localization.

**[Trained Models on Hugging Face](https://huggingface.co/rohitmandapati/better-uav-cvgl)** |
**[Training Documentation](ood/TRAINING.md)** |
**[Dataset](https://huggingface.co/datasets/HaoyZhou/bearinguav)**

---

## Overview

Conventional cross-view localization models assume that the provided satellite reference region contains the UAV's true location. When this assumption fails, the model can return an incorrect position with high confidence.

We investigate:

- Localization robustness under controlled satellite reference shifts.
- Confidence and similarity-based detection of invalid reference regions.
- Learned coverage and adaptive rejection heads.
- Fine-tuning strategies that preserve nominal localization accuracy.
- Reference-block recovery and sequential localization.
- Simulated closed-loop navigation with confidence-gated visual updates.

## Results

### Detection and Localization Trade-off

![Architecture trade-off](outputs/report_figures/fig_architecture_tradeoff.png)

Frozen learned detectors substantially improve reference validity detection without modifying the pretrained localization mapping. Selective pose supervision further improves the trade-off between detection performance and nominal localization accuracy.

### Held-Out Test Results

The following results are obtained on the held-out Bearing-UAV-90K test split.

| Method | Grid AUROC | Continuous AUROC | Position Error (m) | Heading Error (deg) |
|---|---:|---:|---:|---:|
| Pretrained — Max Softmax | 0.739 | 0.671 | 8.55 | 12.63 |
| Pretrained — Max Cosine | 0.913 | 0.826 | 8.55 | 12.63 |
| A1 — Similarity MLP | 0.915 | 0.827 | 8.55 | 12.63 |
| E2 — Frozen Coverage Head | 0.953 | 0.895 | 8.55 | 12.63 |
| E4 — Fine-Tuned Coverage Head | 0.960 | 0.903 | 15.03 | 14.55 |
| E7 — Frozen Adaptive Rejection | 0.950 | 0.892 | 8.55 | 12.63 |
| E8 — Fine-Tuned Adaptive Rejection | 0.958 | 0.902 | 15.38 | 14.57 |
| E9 — Selective Pose Supervision | 0.957 | 0.899 | 9.46 | 14.88 |
| E9-C — Pose-Constrained Selection | 0.946 | 0.883 | 8.89 | 13.69 |

Position and heading errors correspond to unshifted reference blocks. AUROC measures discrimination between valid and invalid reference blocks.

### Selective Localization

![Risk coverage](outputs/report_figures/fig_risk_coverage.png)

Risk-coverage curves characterize the trade-off between accepting visual localization estimates and rejecting potentially unreliable predictions. Learned detectors increase acceptance coverage at low severe-error risk relative to conventional confidence scores.

### Sequential Localization and Navigation

![Navigation](outputs/report_figures/fig_navigation.png)

Sequential experiments investigate error accumulation, motion compensation, and confidence-gated localization. Closed-loop navigation experiments evaluate the effect of rejecting unreliable visual updates using the pretrained model and similarity-based confidence gating.

---

## Installation

Clone the repository and its Bearing-UAV submodule:

```bash
git clone --recurse-submodules \
    https://github.com/rohitmandapati/better-uav-cvgl.git

cd better-uav-cvgl
```

If working directly with the experimental branch:

```bash
git checkout coverage-architecture
git submodule update --init --recursive
```

Create a Python 3.10 environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The provided requirements use PyTorch 2.7.1 with CUDA 12.8. For other hardware, install the appropriate PyTorch and torchvision builds and the remaining dependencies from `requirements/bearinguav-no-torch.txt`.

An NVIDIA GPU is recommended for evaluation. CPU inference is supported in FP32.

## Dataset

We use the official [Bearing-UAV-90K dataset](https://huggingface.co/datasets/HaoyZhou/bearinguav).

Download and extract the dataset such that the following path exists:

```text
data/Bearing_UAV_90K/
```

Alternatively, specify the extracted dataset location using the `--data` argument.

The Test 1 evaluation uses the dataset configuration:

```text
c4m_254k_96bc_b15_s100_v3d
```

The original pretrained Bearing-UAV checkpoint is available from [HaoyZhou/bearinguav](https://huggingface.co/HaoyZhou/bearinguav).

For baseline evaluation and training, place the pretrained checkpoint at:

```text
external/bearinguav/Bearing_UAV/cross_view/best_model.pth
```

Our released checkpoints contain the model parameters and architectural configuration required for inference.

## Released Models

All trained model variants are hosted at:

**https://huggingface.co/rohitmandapati/better-uav-cvgl**

| ID | Architecture / Training Strategy |
|---|---|
| E1 | Frozen backbone, learned scalar rejection logit |
| E2 | Frozen backbone, learned coverage head |
| E3 | Fine-tuned backbone, scalar rejection logit |
| E4 | Fine-tuned backbone, coverage head |
| E5 | Regression-only fine-tuning control |
| E6 | Combined coverage and scalar rejection heads |
| E7 | Frozen backbone, adaptive rejection logit |
| E8 | Fine-tuned backbone, adaptive rejection logit |
| E9 | Adaptive rejection with selective pose supervision |
| E9-C | Pose-constrained checkpoint selection for E9 |
| E10 | Selective pose supervision and rejection gradient routing |

Each model directory includes its inference checkpoint, training configuration, and validation metrics.

### Download the Recommended Models

Download E2 and E9:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="rohitmandapati/better-uav-cvgl",
    allow_patterns=["E2/*", "E9/*"],
    local_dir="models/released",
)
PY
```

To download all released checkpoints, omit the `allow_patterns` argument.

---

## Quick Start: Held-Out Test Examples

The following commands evaluate the released models on a small subset of the held-out Bearing-UAV-90K test split. No training is required.

Run all commands from the repository root.

### E9: Adaptive Rejection

```bash
python ood/eval_shift.py \
    --extended models/released/E9/best_model.pth \
    --data data/Bearing_UAV_90K \
    --split test \
    --grid \
    --limit 20 \
    --workers 0 \
    --out outputs/demo/E9
```

This evaluates 20 held-out UAV observations at four grid-aligned satellite reference shifts, producing 80 evaluation pairs.

### E2: Frozen Coverage Head

```bash
python ood/eval_shift.py \
    --extended models/released/E2/best_model.pth \
    --data data/Bearing_UAV_90K \
    --split test \
    --grid \
    --limit 20 \
    --workers 0 \
    --out outputs/demo/E2
```

### CPU Inference

For CPU-only evaluation, append:

```bash
--precision fp32
```

This overrides the original mixed-precision evaluation configuration. Numerical results may differ slightly.

### Expected Outputs

The evaluator generates CSV files and argument metadata in the specified output directory, including:

- Reference-shift geometry and ground-truth validity labels.
- Predicted UAV position.
- Position and heading errors.
- Tile-level similarity scores.
- Learned rejection or coverage scores, depending on the architecture.

The unshifted examples should generally yield more accurate localization than substantially displaced reference blocks. The learned detection heads estimate whether visual localization should be trusted.

The small demonstration subset is intended to verify inference functionality, not reproduce the aggregate results reported above.

## Full Evaluation

Remove `--limit 20` to evaluate the entire held-out test split.

For the continuous reference-shift benchmark, omit `--grid`:

```bash
python ood/eval_shift.py \
    --extended models/released/E9/best_model.pth \
    --data data/Bearing_UAV_90K \
    --split test \
    --out outputs/test1_models/E9
```

The original pretrained model can be evaluated by omitting `--extended` and supplying the original checkpoint with `--weights`.

## Training and Experiment Reproduction

Training is not required to use the released models.

The following documentation provides the experimental configurations, training commands, evaluation procedures, and implementation details.

| Documentation | Description |
|---|---|
| [Training](ood/TRAINING.md) | E1–E10 architecture and training ablations |
| [Shift Dataset](ood/SHIFT_DATASET.md) | Reference-shift generation and validity labels |
| [Sequential Localization](ood/NAVIGATION.md) | Tests 2–3 |
| [Closed-Loop Navigation](ood/GOAL_NAVIGATION.md) | Test 4 |

## Repository Structure

```text
better-uav-cvgl/
├── external/
│   └── bearinguav/           # Original localization framework
├── ood/
│   ├── models/              # Extended model architectures
│   ├── train_coverage.py    # Model training
│   ├── losses.py            # Training objectives
│   ├── feature_cache.py     # Frozen feature extraction
│   ├── shift_dataset.py     # Shifted reference dataset
│   ├── shift_geometry.py    # Reference coverage geometry
│   ├── coverage_head.py     # Similarity-based detection
│   ├── coverage_metrics.py  # Detection and selective risk metrics
│   ├── eval_shift.py        # Test 1 evaluation
│   ├── eval_navigation.py   # Sequential localization
│   ├── eval_goal_navigation.py
│   ├── analyze_coverage.py
│   ├── plot_report_figures.py
│   └── tests/
├── outputs/                 # Experiment results and figures
├── requirements/
└── requirements.txt
```

## Acknowledgments

This work builds upon the Bearing-UAV cross-view geolocalization framework and the Bearing-UAV-90K dataset.

- Original implementation: https://github.com/liukejia121/bearinguav
- Original pretrained models: https://huggingface.co/HaoyZhou/bearinguav
- Original dataset: https://huggingface.co/datasets/HaoyZhou/bearinguav

Developed as a final project for EC500: Foundations of Computer Vision at Boston University.
