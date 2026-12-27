# Zero-shot evaluation on Boston-CVGL (Boston-SY, Boston-CY)

Test 1 (`ood/eval_shift.py`), repeated on an unseen city with the released Bearing-UAV checkpoint and
E1–E10. No weights are trained or changed.

| Benchmark | Reference blocks | Queries |
|---|---|---|
| Boston-SY | 2021 | 2021 |
| Boston-CY | 2019 | 2023 |

| File | Role |
|---|---|
| `datasets/boston_cvgl/export_mosaic.py` | mosaics → `.npy` for memory-mapped reads (`.venv-boston`) |
| `ood/boston_shift.py` | adapter: manifests, partition rule, dataset class |
| `ood/eval_boston.py` | inference, one resumable run per (benchmark, split, model) |
| `ood/analyze_boston.py` | metrics, thresholds, tables, figures |
| `ood/check_boston.py` | example figures, runner parity, convention check |
| `ood/run_boston.sh` | runs everything in order |
| `ood/tests/test_boston_shift.py`, `test_eval_boston.py` | CPU tests |

No existing file was changed. Case labels, overlap, metrics, threshold calibration, the transform and the
models are imported from the Bearing-UAV-90K code.

## Commands

**The full 20,000-observation dataset must exist first.** `full` stops if the test split has fewer than
1,000 observations. The 100-observation smoke generation (20 dev, 20 val, 60 test) is enough only for `smoke`.
The mosaics are reused, so only manifests and PNGs are written (about 7 GB):

```bash
.venv-boston/bin/python -m datasets.boston_cvgl.generate --root data/Boston_CVGL --jobs 8
.venv-boston/bin/python -m datasets.boston_cvgl.validate --root data/Boston_CVGL

bash ood/run_boston.sh smoke      # original, E2, E9
bash ood/run_boston.sh full       # all 12 models, val + test, SY + CY
```

Extra arguments go to `eval_boston.py`: `--batch` (observations, 14 blocks each; default 4), `--workers`
(default 4), `--limit N`, `--models`, `--benchmarks`, `--splits`. Re-running a command skips finished runs and
resumes an interrupted one from its last part (`--save-every`, default 50 batches). Keep `--batch`,
`--save-every` and `--limit` unchanged when resuming: they are part of the run's configuration. A finished run
with another configuration is never replaced unless `--overwrite` is given.

**Checkpoints.** `run_boston.sh` downloads `rohitmandapati/better-uav-cvgl` to `models/released/`. The original
model is read from `external/bearinguav/Bearing_UAV/cross_view/best_model.pth`. All are loaded with `strict=True` from
the architecture stored in the checkpoint before any run starts (`eval_boston.py --verify-only` does only this).

## Outputs (`outputs/boston_cvgl/`)

```text
manifests/{dev,val,test}_{grid,continuous}.csv + .json   pairs shared by every model and both benchmarks
<SY|CY>/<val|test>/<model>/grid.csv, continuous.csv      predictions (eval_shift.py columns + obs_id, region_id)
<SY|CY>/<val|test>/<model>/run.json                      configuration, SHA-256s, elapsed time, throughput, GPU memory
analysis/summary_test.csv, detection_test.csv, localization_test.csv, thresholds.json, curves_test.csv.gz, fig_*
smoke/                                                   the same layout for the smoke run, plus check/
```

The full suite writes about 2.5 GB of CSV. `outputs/` is not git-ignored, so do not `git add` it wholesale.

## Protocol

**Kept from Test 1:** shifts of 0–192 m (11 continuous distances) and 0–3 tiles (grid); one random angle and one of
8 directions per observation (seed 0); Cases 1–4; severe error > 64 m; 10 % risk budget; fp32 for the released model
and each run's own validation precision (fp16) for E1–E10.

**Thresholds** are reported twice:
- `transfer_*`: calibrated on Bearing-UAV-90K validation, from each model's `validation_metrics.json`, applied unchanged.
- `recal_*`: calibrated on the Boston validation split of the same benchmark and shift type.

`retro_coverage_at_risk` (`cov10`) picks its threshold on the test data. It is Test 1's retrospective metric, not an
operating point.

**Primary score** per model: max cosine (original, E5), scalar fifth logit (E1, E3), coverage head (E2, E4, E6),
adaptive fifth logit (E7–E10). `detection_test.csv` has every score.

### Deviations from the Bearing-UAV-90K evaluation

1. **Split.** The 85/5/10 random split is not used. Boston's geographic val and test partitions are. Dev is unused
   (available with `--splits dev`).
2. **Shifts near boundaries.** Test 1 reflects an axis that leaves the 4096 px image. Here a shifted block must lie
   entirely in *core* tiles of the observation's own split, fully valid in both reference years. The candidates (+x, +y),
   (−x, +y), (+x, −y), (−x, −y) are tried in that order. On a rectangle this equals the original rule (tested). Blocks of one
   split therefore stay at least 128 m from the cores of the others. If no candidate fits, the observation is dropped
   for all models and listed in the manifest's JSON. In a scan of all 8,179 nominal blocks (24 grid shifts and 240
   continuous shifts each) none was infeasible; about 8 % of shifts were reflected (`reflect_x`, `reflect_y`).
3. **Order.** Boston manifests are sorted geographically, so observations are put in a seeded random order before the
   shift draws. `--limit N` is then a spatially unbiased subset.
4. **Unshifted pair run once.** The grid and continuous sets share it; its prediction is copied to both CSVs.
5. **Released model's transfer thresholds** come from E2's `validation_metrics.json`, because the original validation
   CSVs are not in the repository. E1, E2 and E7 contain the released network bit for bit and give the same
   thresholds. They were computed in fp16; the released model runs in fp32.
6. **A1 similarity MLP** is not evaluated: fitting it needs those missing validation CSVs.
7. **Queries are planar orthophoto crops**, not UAV images. See below.

## What the results can and cannot show

`check_boston.py convention` compares two kinds of query on 300 unshifted Bearing-UAV-90K test blocks, in the
training cities, with the released model:

| Query | Position error | Heading error, mean / median |
|---|---|---|
| real UAV image | 8.07 m | 10.9° / 6.5° |
| planar crop of the city image (how Boston queries are made) | 11.77 m | 38.5° / 20.7° |

Much of the drop on Boston, above all in heading, therefore comes from the query type and not from the new city.
Do not describe the gap between Bearing-UAV-90K and Boston as pure geographic generalization. SY against CY is a
cleaner comparison: same places and poses, only the imagery years differ.

The large heading errors are not a sign-convention error. Crops rendered with Boston's convention correlate with the
real UAV images (median 0.50); mirrored or rotated alternatives do not (|r| ≤ 0.06).

## Checks

```bash
.venv/bin/python -m pytest ood/tests/test_boston_shift.py ood/tests/test_eval_boston.py -q
.venv/bin/python ood/check_boston.py figures       # smoke/check/shift_examples_{SY,CY}.png
.venv/bin/python ood/check_boston.py parity
.venv/bin/python ood/check_boston.py convention
```

- **Tile order:** unshifted p1–p4 equal the official tile PNGs pixel for pixel.
- **Position and heading:** the SY query re-rendered from the shifted tiles and labels alone matches the query image
  within 1 grey level; a mirrored heading or y axis differs by more than 10.
- **Containment and overlap:** recomputed from easting, northing and heading, and from exact polygons.
- **Isolation:** every block is covered by its split's core polygon in `splits.geojson`.
- **Runner parity:** on 1,200 Bearing-UAV-90K pairs each, E2 and E9 reproduce the saved `eval_shift.py` predictions
  within 0.05 m; similarities agree within 3e-4. The worst single heading differs by 0.6° (E2) and 4.3° (E9).

## Measured performance (RTX 5070 Ti Laptop, 12 GB, batch 4 = 56 blocks, 4 workers)

| | pairs/s | peak allocated / reserved |
|---|---|---|
| released model, fp32 | 51–56 | 3.8 / 5.6 GiB |
| E2, E9, fp16 | 76–89 | 2.0 / 3.1 GiB |

At these rates the full suite (16,000 observations × 14 blocks × 2 benchmarks × 12 models) takes about 18 hours.
