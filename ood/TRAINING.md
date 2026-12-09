# Training and evaluating the coverage architectures (E1–E6)

Files: `ood/train_coverage.py` (trainer), `ood/losses.py`, `ood/coverage_metrics.py`,
`ood/feature_cache.py` (optional frozen-feature cache), `ood/analyze_coverage.py` (test comparison),
`ood/check_training.py` (real-data checks), `ood/train_coverage.qsub` (SCC job). Data: see
`ood/SHIFT_DATASET.md`. Architecture: `ood/models/`.

## Experiments

All runs initialize from the released checkpoint
`external/bearinguav/Bearing_UAV/cross_view/best_model.pth`. They use the same training manifest
(`outputs/shift_dataset/train_seed0_epoch0.csv.gz`, reused every epoch) and the same validation
manifests (`val_grid`, `val_continuous`: Test 1 plans of the validation split, seed 0). The
defaults are AdamW, batch 16, 10 epochs, detector lr 1e-3, shared lr 1e-5, weight decay 1e-4,
loss weights 0.8 / 0.2 / 1 / 1 / 1, fp16 autocast on CUDA, seed 0.

| | mode | strategy | trains |
|---|---|---|---|
| E1 | `fifth_logit` | `frozen` | scalar b only |
| E2 | `coverage` | `frozen` | coverage MLP only |
| E3 | `fifth_logit` | `finetune` | encoder, cross-attention, coord encoder, pose heads, b (VGG-16 frozen) |
| E4 | `coverage` | `finetune` | same, with the coverage MLP |
| E5 | `baseline` | `finetune` | same, pose losses only (perturbed-data control) |
| E6 | `combined` | `finetune` | same, with b and the coverage MLP |

**Model selection is validation only.** Detector modes use the mean validation AUROC (Cases 1–2 vs
3–4) over the grid and continuous sets and over the enabled detectors; ties go to the lower
validation detector loss. E5 uses the lowest valid-pair validation pose loss. Only trained epochs
(≥ 1) are eligible; epoch 0 is the initialized model, kept as the localization reference.
Acceptance thresholds (risk = error > 64 m, budget 10%) are calibrated on the selected epoch's
validation predictions and stored in `validation_metrics.json` (per set and pooled). The test
split is read only by `eval_shift.py`.

**Pose-constrained checkpoint (E3, E4, E6).** Besides the unconstrained `best_model.pth`, these runs
save `best_pose_constrained.pth`. It is selected by the same ranking, restricted to trained epochs
whose unshifted validation position and heading errors are at most 110% of the epoch-0
(pretrained) values (`--pose-max-position-ratio`, `--pose-max-heading-ratio`).
- **Reference and sample:** the reference comes from the same epoch-0 validation pass, with the same
  samples, preprocessing and precision.
- **No double counting:** the unshifted pair of an observation appears in both the grid and the
  continuous sets, so errors are averaged per original row and each observation counts once.
- **When no epoch qualifies:** no constrained checkpoint is written, and `validation_metrics.json`
  says so.

`checkpoint_policies` in `validation_metrics.json` records both policies. Each has its selected
epoch, validation AUROC, unshifted position and heading errors, and thresholds; the
pose-constrained policy adds the reference, limits and feasible epochs.

## Commands (repo root)

```bash
# 1. manifests (CPU, ~15 s; deterministic; once)
python ood/shift_dataset.py --out outputs/shift_dataset

# 2. optional: shared frozen features for E1/E2 (one extraction serves both)
python ood/feature_cache.py --manifest outputs/shift_dataset/train_seed0_epoch0.csv.gz \
    outputs/shift_dataset/val_grid.csv.gz outputs/shift_dataset/val_continuous.csv.gz --out outputs/feature_cache

# 3. training (one per experiment; --out must be a new directory).
#    E1/E2: run EITHER the image-based commands OR the cached ones below, not both.
python ood/train_coverage.py --mode fifth_logit --strategy frozen   --out outputs/training/E1
python ood/train_coverage.py --mode coverage    --strategy frozen   --out outputs/training/E2
python ood/train_coverage.py --mode fifth_logit --strategy finetune --out outputs/training/E3
python ood/train_coverage.py --mode coverage    --strategy finetune --out outputs/training/E4
python ood/train_coverage.py --mode baseline    --strategy finetune --out outputs/training/E5
python ood/train_coverage.py --mode combined    --strategy finetune --out outputs/training/E6
#    E1/E2 on cached features instead of images (same heads, same selection; needs step 2):
python ood/train_coverage.py --mode fifth_logit --strategy frozen --feature-cache outputs/feature_cache --out outputs/training/E1_cached
python ood/train_coverage.py --mode coverage    --strategy frozen --feature-cache outputs/feature_cache --out outputs/training/E2_cached
#    resume an interrupted run (configuration must match; --epochs may grow):
python ood/train_coverage.py --mode coverage --strategy finetune --out outputs/training/E4 \
    --resume outputs/training/E4/last_model.pth

# 4. Test 1 benchmarks for a trained checkpoint (test split; architecture read from the checkpoint)
python ood/eval_shift.py --extended outputs/training/E4/best_model.pth --out outputs/test1_models/E4
python ood/eval_shift.py --extended outputs/training/E4/best_model.pth --grid --out outputs/test1_models/E4
#    the pose-constrained checkpoint of E3/E4/E6, into its own directory:
python ood/eval_shift.py --extended outputs/training/E4/best_pose_constrained.pth --out outputs/test1_models/E4_pose_constrained
python ood/eval_shift.py --extended outputs/training/E4/best_pose_constrained.pth --grid --out outputs/test1_models/E4_pose_constrained

# 5. comparison with the baselines (once per benchmark; thresholds from validation only)
python ood/analyze_coverage.py --name grid --calibration grid \
    --csv original=outputs/test1/shift_20261119_165201_grid.csv \
          E1=outputs/test1_models/E1/shift_<ts>_grid.csv E2=... E3=... E4=... E5=... E6=... \
    --val-metrics E1=outputs/training/E1/validation_metrics.json E2=... E3=... E4=... E5=... E6=... \
    --a1-train outputs/a1/shift_20261206_113831_grid_val.csv outputs/a1/shift_20261206_114540_val.csv \
    --out outputs/coverage_analysis
python ood/analyze_coverage.py --name continuous --calibration continuous \
    --csv original=outputs/test1/shift_20261119_151202.csv E1=outputs/test1_models/E1/shift_<ts>.csv ... \
    --val-metrics ... --a1-train ... --out outputs/coverage_analysis
```

The Test 1 CSVs and A1 validation CSVs live on SCC (`outputs/test1/`, `outputs/a1/`). The original
model's thresholds are calibrated on the A1 validation CSVs; `a1_similarity_mlp` is fitted on them too.

## SCC

```bash
python ood/shift_dataset.py --out outputs/shift_dataset                     # once, login node is fine

# Option A (recommended): E1/E2 on the shared feature cache, E3-E6 on images. No image-based E1/E2.
qsub -N feats -v EXP=features ood/train_coverage.qsub
qsub -N E1 -hold_jid feats -v EXP=E1,CACHE=outputs/feature_cache ood/train_coverage.qsub
qsub -N E2 -hold_jid feats -v EXP=E2,CACHE=outputs/feature_cache ood/train_coverage.qsub
for e in E3 E4 E5 E6; do qsub -N $e -v EXP=$e ood/train_coverage.qsub; done

# Option B: everything on images, no cache (do not combine with option A).
for e in E1 E2 E3 E4 E5 E6; do qsub -N $e -v EXP=$e ood/train_coverage.qsub; done

# Test 1 evaluation of a checkpoint (best_model.pth or best_pose_constrained.pth)
qsub -N ev4 -v EXP=eval,CKPT=outputs/training/E4_<job>/best_model.pth ood/train_coverage.qsub
qsub -N ev4c -v EXP=eval,CKPT=outputs/training/E4_<job>/best_pose_constrained.pth ood/train_coverage.qsub
qsub -N e4 -v EXP=E4,ARGS="--epochs 5" ood/train_coverage.qsub               # extra options
```

Runs go to `outputs/training/<EXP>[_cached]_<job>/`, evaluations to
`outputs/test1_models/<run>_<checkpoint name>/`, logs to `outputs/logs/coverage_<job>.log`.
Another SCC project: `qsub -P <project> ...`.

## Outputs of a run

`config.json` holds the arguments, manifest paths with content SHA-256 and sampling config, the
checkpoint SHA-256, metadata SHA-256, git revision, parameter counts and optimizer groups. The run
also writes `history.csv` (per-epoch train and validation terms and metrics; epoch 0 = initialized
model) and `validation_metrics.json` (selection, selected-epoch metrics, thresholds, localization vs
epoch 0). The checkpoints are `last_model.pth`, `best_model.pth` and, for E3/E4/E6, `best_pose_constrained.pth`
(only if an epoch satisfied the constraints): model, arch, optimizer, scaler, scheduler, RNG, epoch and step. They are written atomically and load with
`weights_only=True`. Finally there are `predictions/<set>_{initial,last,best,best_pose_constrained}.csv.gz`
(eval_shift-compatible columns) and `fig_training.png/.pdf`.

## Checks

```bash
OMP_NUM_THREADS=8 python -m pytest ood/tests ood/models/tests -q
python ood/check_training.py overfit --n 256 --epochs 300
python ood/check_training.py frozen --run outputs/training/E2_<job>
```

## Measured performance (local RTX 5070 Ti Laptop GPU, 12 GB, fp16 autocast, 8 workers; 2026-12-09)

| step | throughput | peak GPU memory |
|---|---|---|
| model forward only (batch 64; VGG-16 at 256 px is 0.66 of 0.73 s) | 88 pairs/s | – |
| feature extraction (`feature_cache.py`, batch 64, 2,048 pairs) | 55–66 pairs/s | 2.31 GiB |
| frozen image-based training (E1/E2, batch 16) | 83 pairs/s | 0.71 GiB |
| fine-tuning (E4, batch 16) | 73 pairs/s | 1.25 GiB |
| validation (image-based) | ~75 pairs/s | – |
| cached-head training (E2 / E1, batch 16) | ~4,800 / ~5,800 pairs/s | < 0.1 GiB |

On this GPU one full image-based epoch is about 17 min of training (76,500 pairs) plus 15 min of
validation (67,500 pairs). Ten epochs plus the epoch-0 validation take about 5.5–6 h; SCC GPUs
should be faster. A full feature extraction (train + val, 144,000 pairs) takes about 40 min, after
which cached E1/E2 epochs take seconds. `h_rt=24:00:00` in the qsub leaves a wide margin.
