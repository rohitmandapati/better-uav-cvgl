# Better UAV CVGL

Out-of-distribution detection for reliable cross-view UAV geo-localization, building on [Bearing-UAV](https://github.com/liukejia121/bearinguav) (CVPR 2026).

This project investigates localization failures when the UAV's true position falls outside its selected satellite reference tiles. We aim to detect invalid reference blocks and improve localization robustness.

## Boston-CVGL dataset

[Boston-CVGL](datasets/boston_cvgl/README.md) is an architecture-independent geographic localization
dataset built from MassGIS 2019 / 2021 / 2023 orthophotography of central Boston, with the Boston-SY
(SameYear) and Boston-CY (CrossYear) benchmarks. It installs separately, without PyTorch.

## Baseline Results

Evaluation on the full 9,000-sample test split across four cities:

| Metric | Original Paper | Reproduced |
|---|---|---|
| Mean localization error | 8.61 m | 8.60 m |
| Mean heading error | 12.90° | 12.63° |

Results, predictions, and visualizations are available in [`outputs/baselines/original_90k/`](outputs/baselines/original_90k/).

## Setup

### 1. Clone and install dependencies

```bash
git clone --recurse-submodules https://github.com/rohitmandapati/better-uav-cvgl.git
cd better-uav-cvgl

python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The provided `requirements.txt` uses PyTorch 2.7.1 with CUDA 12.8, configured for NVIDIA Blackwell GPUs. For other GPUs or CUDA versions, adjust the PyTorch installation to match your hardware and driver.

The remaining Bearing-UAV dependencies are provided separately in `requirements/bearinguav-no-torch.txt`.

### 2. Download dataset and pretrained weights

Download the official [Bearing-UAV-90K dataset](https://huggingface.co/datasets/HaoyZhou/bearinguav) and [pretrained weights](https://huggingface.co/HaoyZhou/bearinguav).

Extract them into `~/data/bearinguav/`, then symlink them into the submodule:

```bash
ln -s "$HOME/data/bearinguav/Bearing_UAV_90K" external/bearinguav/Bearing_UAV_90K
ln -s "$HOME/data/bearinguav/Bearing_UAV" external/bearinguav/Bearing_UAV
```

The dataset and weights are excluded from Git.

### 3. Configure Bearing-UAV

In `external/bearinguav/config/base_info.py`, set:

```python
rsi_type = "254k"
```

This should be there by default in the forked submodule, otherwise make this adjustment. This is required for the 90K evaluation. Set the appropriate GPU ID using `--device_id` when running inference.

## Reproduce Baseline

From the Bearing-UAV submodule directory:

```bash
cd external/bearinguav

python -m cvphr.test.cvphr_test \
    --rsi_id 96 \
    --n_sample 100 \
    --is_3d 1 \
    --bestpth_dir ./Bearing_UAV/cross_view \
    --device_id 0
```

This evaluates the pretrained cross-view model on the 9,000-sample test split.

Results are generated under `~/models/Bearing_UAV/cross_view/test_results_*/` (simlinked at external/bearinguav/Bearing_UAV/cross_view/), including per-sample predictions, localization and heading errors, and visualizations.
