# Shifted reference-block dataset

Training and validation data for learning whether the UAV is inside its 2×2 reference block
(containment) and how much of its footprint the block covers (overlap). It will train the
fifth-logit, coverage-head, combined and regression-only variants in `ood/models/`.

Files: `ood/shift_geometry.py` (Test 1 geometry, labels, split; moved from `eval_shift.py`),
`ood/shift_dataset.py` (manifests, `ShiftedBlockDataset`, CLI), `ood/check_shift_dataset.py`
(real-data smoke test and figure), `ood/tests/test_shift_dataset.py` (+ frozen reference
`ood/tests/legacy_test1.py`).

## Geometry and labels (Test 1, unchanged)

City image 4096 px at 0.25 m/px; tile 256 px = 64 m; block 512 px = 128 m; one unit = 128 px = 32 m.
A block is identified by its top-left pixel. The true position (x′, y′) is measured from the
centre of the block actually fed to the model, in units (y down). Training positions lie in ±1,
block edges at ±2.

| Case | Rule (from `label()`) | `inside` |
|---|---|---|
| 1 | \|x′\|, \|y′\| ≤ 1 | 1 |
| 2 | inside the block (≤ 2), not Case 1 | 1 |
| 3 | outside the block, footprint overlap > 0 | 0 |
| 4 | no overlap | 0 |

`overlap` is always the computed `overlap_ratio()` (64 m square footprint rotated by θ, sampled on
41 × 41 points). It is never set to 1 by case: 44% of training Case 1 pairs have overlap < 1
because of rotation. Heading targets are the metadata `(x_cosa, y_sina)`. Both edges are inclusive,
as in `label()`. A position exactly at ±2 is Case 2.

## Manifests

Every pair is one manifest row: the `plan()` columns (original row, block origin, shift, x′/y′,
case, inside, overlap, …), plus `split` and `kind`. No shifted image is written to disk.

**Training** (`training_manifest`, train split only). Each pair gets a target case and a perturbation
kind, with exact counts from the configuration, in shuffled order. A perturbation is then drawn
until its *computed* label equals the target:

| kind | used for | proposal |
|---|---|---|
| `unshifted` | Case 1 | original block |
| `grid` | Cases 2–4 | all `grid_tiles` × 8 directions in random order (`grid_origin`); first match |
| `continuous` | Cases 1–4 | d ~ U[`shift_range_m`], φ ~ U[0, 2π) (`shifted_origin`), up to `max_tries` |

Defaults (`SamplingConfig`): Cases 1–4 at 25% each, `unshifted_frac` 0.5 (Case 1),
`grid_frac` 0.5 (Cases 2–4), d in [0, 192] m (Test 1 range), grid shifts of 1–3 tiles. Half of
every case is then tile-aligned and half misaligned, so crop alignment carries no label
information. A grid shift cannot give a shifted Case 1, because one tile moves the position by 2 units.

Candidate origins outside the city image, and zero-displacement candidates, are rejected. If an
observation cannot reach its case (0.46% of training rows for grid Case 2, 0.25% for grid Case 3,
all on city-edge blocks), it is replaced by a random training observation. `redraws` and
`assigned_row` record this. After `max_redraws` replacements a `RuntimeError` names the
case, kind and ranges. Pair *j* uses an RNG seeded by `(seed, epoch, j)`, so the manifest does not
depend on the other pairs, the DataLoader or its worker count. A different `seed` or `epoch` gives a
new manifest.

**Validation / test** (`evaluation_manifest`). This is Test 1's `plan()` exactly as
`eval_shift.py --split val|test [--grid]` runs it: seed 0, d ∈ {0, 16, …, 192} m or 0–3 tiles in one
of 8 directions. It is not balanced or resampled. The validation manifests equal the A1 inputs:
67,500 pairs, valid fraction 0.413. The test manifests reproduce the case counts of
`outputs/test1/analysis*/summary.txt`.

## Split isolation

`split_indices()` is the original 85/5/10 `random_split` with torch seed 42 (76,500 / 4,500 /
9,000 rows; disjoint). A pair keeps the split of its UAV observation, because only the block changes.
`training_manifest` draws only from the train split and calls `check_split`.
`evaluation_manifest` refuses `train`. `check_split(manifest, n_rows, split)` audits any saved
manifest. Satellite tiles are shared across splits, as in the original protocol: the split is over UAV
observations, and each block has ~100 of them.

## Dataset

```python
from shift_dataset import (SamplingConfig, ShiftedBlockDataset, evaluation_manifest,
                           load_metadata, training_manifest)
df = load_metadata()                                    # data/Bearing_UAV_90K, c4m_254k_96bc_b15_s100_v3d
train, info = training_manifest(df, SamplingConfig(seed=0), epoch=0)
val = evaluation_manifest(df, 'val', grid=True)
ds = ShiftedBlockDataset(train)                         # decodes the 4 city images once
item = ds[0]   # patches [5,3,256,256] f32, position [2] f32, heading [2] f32,
               # inside f32, overlap f32, case i64, row i64, index i64 (manifest row)
```

Images are loaded as in Test 1: city and UAV images are decoded with PIL as RGB. Tiles p1..p4
(top-left, top-right, bottom-left, bottom-right) are cropped from the city image, and the UAV image
is patch 5. Every patch goes through Bearing-UAV's `transform_pipeline3()`. `eval_shift.py` uses
the same class through `ShiftGroups` (all shifts of one observation per item, as before).

City images (4 × 48 MB) are decoded once in the parent process. Fork-started DataLoader workers
share them copy-on-write; spawn-started workers decode their own. Per-item work runs on the CPU.
Pass `pin_memory=True` to the DataLoader. The default transform is deterministic, so items do not
depend on the worker count. A random augmentation passed as `transform` would make items depend on
worker seeding.

## Commands (from `better-uav-cvgl/`, CPU)

```bash
python -m pytest ood/tests ood/models/tests -q                    # all tests
python ood/shift_dataset.py --out outputs/shift_dataset           # train seed 0 + val manifests
python ood/shift_dataset.py --seed 1 --epochs 3 --out outputs/shift_dataset   # other seeds/epochs
python ood/check_shift_dataset.py --manifest outputs/shift_dataset/train_seed0_epoch0.csv.gz \
    --out outputs/shift_dataset/smoke                             # smoke test + figure
```

Each manifest (`.csv.gz`) has a JSON sidecar holding the configuration, requested and realized
counts, metadata SHA-256 and git revision. Read manifests with `load_manifest()`, which uses
round-trip float parsing; pandas' default parser changes the last digit.

## Limitations

- Training tiles are crops of the city image, as in Test 1. Bearing-UAV's own training read
  per-tile JPEG files with cv2: they differ from the crops by 0.45/255 on average (smoke test),
  and UAV decoding is identical.
- Continuous Case 1 shifts come from d ~ U[0, 192] m conditioned on Case 1. 46% are below 16 m
  and 3% below 1 m. `--shift-range 16 192` matches Test 1's smallest non-zero shift.
- No augmentation. Upstream training also applied `transform_pipeline1_gentle()`; whether to add it
  belongs to the training stage.
- With 24 intra-op threads, single-process loading costs ~0.25 s per item; with 1 thread it costs
  4.4 ms (thread overhead on small tensors). DataLoader workers use 1 thread.
