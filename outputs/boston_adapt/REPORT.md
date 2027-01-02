# Adapting Better UAV CVGL to Boston

Branch `boston-validation`, base commit c5b7136 (nothing committed). Run on 2027-01-02.
Full tables for every model: [TABLES.md](TABLES.md). Method and commands: [`ood/ADAPT_BOSTON.md`](../../ood/ADAPT_BOSTON.md).

## 1. Summary

1. **Adaptation recovers part of the detection loss.** On Boston-CY test, fine-tuning E9 on 4,000 dev observations raises
   learned AUROC from .724 / .687 to .791 / .748 (grid / continuous shifts). On Boston-SY the best adapted learned score
   reaches .890 / .849. On 90K, the same models score about .95 / .89.
2. **Map-only adaptation works for detection and position.** Trained without any 2023 image, E9 reaches .778 / .738 on
   Boston-CY, about 80 % of the gain from real 2023 dev queries.
3. **Max cosine remains a strong baseline.** Learned scores beat their own model's cosine clearly only for E9 and E9-C
   trained on CY dev (+.012 and +.015 AUROC). On Boston-SY every learned score has a lower AUROC than cosine.
4. **Selective use is not solved.** With thresholds from Boston val at a 10 % risk budget, adapted models accept at most 2.5 % of
   CY blocks, and no CY result with more than 0.1 % coverage stays within budget. On SY, results within budget reach about
   5 % coverage (6 % for one head seed).
5. **Heading is not repaired.** It stays between 47° and 72° without rotated maps (chance is 90°). The network reads heading mostly from the query
   image and hardly uses the map. Fine-tuning on Boston does not change that.

## 2. Methodology

**Task.** Given a UAV query and a 3 × 3 block of map tiles, predict position and heading, and detect blocks that do not cover the
query. Cases 1-2 are valid and Cases 3-4 invalid. A severe error is a position error above 64 m.

**Benchmarks.** Boston-SY uses 2021 maps and 2021 queries. Boston-CY uses 2019 maps and 2023 queries. Boston queries are
rendered from orthophotos ("planar"); there is no real UAV imagery. Each observation is scored on 14 blocks with grid shifts
(0-3 tiles) and continuous shifts (0-192 m).

**Splits.** These are geographically disjoint:

| Split | Observations | Regions | Use |
|---|---|---|---|
| Dev | 4,000 | 3 | training |
| Val | 4,000 | 3 | epoch, learning rate, thresholds |
| Test | 12,000 | 10 | reporting only |

**Training regimes.** Only the query image differs:

| Regime | Map | Query | Uses 2023 images |
|---|---|---|---|
| SY | 2021 | 2021 | no |
| CY | 2019 | 2023 | yes, dev and val |
| MAP | 2019 | rendered from the 2019 mosaic | no |
| MAPA | 2019 | MAP plus photometric augmentation | no |
| CYrot / MAProt | as CY / MAP, map rotated by random multiples of 90° | | as CY / MAP |

**Models.**
- *Frozen heads:* E2 and E7 heads on cached features, from the trained or a new initialization; 10 epochs, 3 seeds.
- *Shared network:* E9 and E9-C checkpoints, 10 epochs (6 for rotation), 1 seed. Pose loss applies to Case 1 only. VGG-16 stays
  frozen. Shared learning rate 1e-5 or 1e-4, chosen on val.

**Statistics.** Intervals are 95 % bootstrap intervals over the 10 test regions, on the mean of grid and continuous AUROC.

## 3. Results

### 3.1 Why do learned scores lose to max cosine on Boston?

**Planar queries are not the main cause.** Bearing-UAV-90K test, 9,000 observations, AUROC grid / continuous:

| Model | Learned, real | Cosine, real | Learned, planar | Cosine, planar |
|---|---|---|---|---|
| E2 | .953 / .895 | .913 / .826 | .931 / .887 | .920 / .876 |
| E7 | .950 / .892 | .913 / .826 | .934 / .889 | .920 / .876 |
| E9 | .957 / .899 | .945 / .863 | .942 / .898 | .941 / .899 |
| E9-C | .946 / .883 | .941 / .859 | .943 / .897 | .944 / .902 |

Planar queries remove most of the learned score's advantage but cause no collapse. Zero-shot E2 then falls to .785 / .747 on SY
and .705 / .671 on CY. City and image source change together here, so their effects cannot be separated.

**The learned score drifts from query to query.** The share of E2's score variance that lies between queries rises from .26 (90K
real) to .79 (SY). Cosine goes from .40 to .45. Comparing only blocks of the same query, E2 reaches .903 on SY, against .747
pooled. The head therefore still ranks blocks, but its level is not comparable across queries. Zero-shot heads call 93-96 %
of Boston pairs valid. Re-centring the features without labels changes AUROC by only +.01 (E2) and −.01 (E7).

**Pose declines in steps** (released model):

| | 90K real | 90K planar | Boston-SY | Boston-CY |
|---|---|---|---|---|
| Position error (m) | 8.55 | 11.78 | 16.20 | 21.23 |
| Heading error (°) | 12.6 | 34.4 | 51.6 | 69.5 |

Always answering with the block centre gives about 24.5 m.

![Domain shift](figures/fig_domain_shift.png)
![Mechanism](figures/fig_mechanism.png)

### 3.2 Frozen heads

AUROC grid / continuous, range over the two initializations. Position and heading cannot change.

| Head | CY: zero-shot | CY: trained on CY | CY: trained on MAP | CY: trained on MAPA | SY: zero-shot | SY: trained on SY |
|---|---|---|---|---|---|---|
| E2 | .705 / .671 | .756-.757 / .716 | .755-.757 / .716-.718 | .749-.751 / .711-.712 | .785 / .747 | .855-.858 / .815-.819 |
| E7 | .723 / .686 | .758-.760 / .718-.720 | .755-.759 / .716-.719 | .750-.755 / .711-.715 | .810 / .772 | .861-.865 / .822-.824 |
| Max cosine | .747 / .713 | | | | .877 / .850 | |

- Every adapted head beats its zero-shot version, and every interval excludes zero.
- No head clearly beats max cosine. Differences are 0 to +.011 on CY and −.019 to −.028 on SY, and all intervals include zero.
- Trained and new initialization perform about equally.

![Frozen heads](figures/fig_heads_auroc.png)

### 3.3 Shared-network adaptation

**Boston-CY test**

| Model | Trained on | Learned AUROC | Cosine AUROC | Learned − own cosine | Learned AURC | Position (m) | Heading (°) |
|---|---|---|---|---|---|---|---|
| E9 | zero-shot | .724 / .687 | .742 / .708 | −.019 [−.026, −.014] | .523 / .452 | 21.5 | 72.0 |
| E9-C | zero-shot | .723 / .685 | .750 / .715 | −.027 [−.037, −.018] | .519 / .448 | 21.0 | 70.8 |
| E9 | CY | .791 / .748 | .774 / .740 | **+.012 [+.002, +.025]** | .455 / .388 | 19.8 | 71.3 |
| E9-C | CY | .789 / .745 | .770 / .734 | **+.015 [+.006, +.026]** | .451 / .383 | 20.1 | 71.5 |
| E9 | MAP | .778 / .738 | .772 / .738 | +.003 [−.009, +.015] | .463 / .391 | 20.1 | 62.7 |
| E9-C | MAP | .779 / .739 | .770 / .737 | +.006 [−.006, +.018] | .462 / .389 | 20.0 | 62.7 |
| E9 | MAPA | .756 / .718 | .752 / .720 | +.001 [−.005, +.008] | .479 / .409 | 20.6 | 67.6 |
| E9-C | MAPA | .759 / .721 | .759 / .727 | −.003 [−.013, +.009] | .478 / .409 | 20.8 | 71.4 |
| E9 | SY | .742 / .706 | .753 / .720 | −.012 [−.022, −.001] | .494 / .421 | 20.5 | 63.3 |
| E9-C | SY | .756 / .715 | .764 / .730 | −.012 [−.020, −.000] | .487 / .415 | 20.8 | 62.5 |
| E9 | CYrot | .798 / .753 | .791 / .756 | +.002 [−.011, +.017] | .450 / .381 | 19.9 | 92.4 |
| E9 | MAProt | .764 / .724 | .759 / .725 | +.002 [−.008, +.013] | .476 / .403 | 20.3 | 90.5 |

**Boston-SY test**

| Model | Trained on | Learned AUROC | Cosine AUROC | Learned − own cosine | Learned AURC | Position (m) | Heading (°) |
|---|---|---|---|---|---|---|---|
| E9 | zero-shot | .817 / .779 | .876 / .848 | −.064 [−.072, −.055] | .442 / .362 | 16.3 | 55.6 |
| E9-C | zero-shot | .817 / .777 | .882 / .854 | −.071 [−.083, −.057] | .436 / .356 | 15.9 | 53.5 |
| E9 | SY | .872 / .834 | .887 / .860 | −.020 [−.037, +.000] | .383 / .307 | 15.5 | 49.7 |
| E9-C | SY | .876 / .836 | .894 / .868 | −.024 [−.040, −.004] | .378 / .300 | 15.7 | 47.0 |
| E9 | MAP | .885 / .845 | .896 / .870 | −.018 [−.035, +.004] | .371 / .293 | 14.6 | 56.9 |
| E9-C | MAP | .890 / .849 | .895 / .869 | −.013 [−.029, +.008] | .361 / .285 | 14.5 | 56.9 |
| E9 | MAPA | .870 / .830 | .883 / .856 | −.019 [−.031, −.003] | .379 / .305 | 15.6 | 57.6 |
| E9-C | MAPA | .873 / .834 | .888 / .862 | −.021 [−.037, −.000] | .377 / .301 | 15.6 | 59.2 |
| E9 | CY | .855 / .814 | .870 / .843 | −.022 [−.033, −.009] | .406 / .333 | 16.3 | 52.3 |
| E9-C | CY | .858 / .815 | .862 / .833 | −.012 [−.025, +.004] | .385 / .312 | 16.3 | 54.2 |
| E9 | CYrot | .852 / .812 | .883 / .857 | −.038 [−.045, −.029] | .415 / .341 | 16.7 | 92.2 |
| E9 | MAProt | .876 / .836 | .893 / .867 | −.024 [−.039, −.006] | .392 / .315 | 14.9 | 90.0 |

Changes against the same model zero-shot, on CY:
- **Learned AUROC:** E9-CY +.064 [+.051, +.077]; E9-MAP +.052 [+.035, +.068].
- **Against zero-shot cosine:** E9-CY +.045 [+.030, +.058]; E9-MAP +.033 [+.014, +.050].
- **Position:** E9-CY −1.70 m [−1.89, −1.54]; E9-MAP −1.41 m [−1.56, −1.27].
- **Heading:** E9-MAP −9.4° [−19.2, +2.4], not clear; E9-SY −8.8° [−12.7, −4.3].

Training E9 and E9-C end to end beats training only a head: .791 / .748 against at most .760 / .720 on CY.
Photometric augmentation scored lower than plain MAP on both benchmarks, but the selected learning rates also differ
(1e-5 for MAP, 1e-4 for MAPA).

![Shared network AUROC](figures/fig_shared_auroc.png)
![Shared network pose](figures/fig_shared_pose.png)
![Training curves](figures/fig_shared_training.png)

### 3.4 Selective localization at the 10 % risk budget

Thresholds come from Boston val. Coverage and risk are on test, grid / continuous.

| Benchmark | Model | Score | Coverage | Risk |
|---|---|---|---|---|
| SY | E7 head, new init, SY | learned | 4.0 % / 4.3 % | 12.0 % / 10.6 % |
| SY | E9-C-MAPA | learned | 4.0 % / 5.1 % | 8.3 % / 9.4 % |
| SY | E9-C-MAP | learned | 2.1 % / 6.8 % | 8.5 % / 11.0 % |
| SY | E9-C-CY | learned | 6.9 % / 8.3 % | 14.4 % / 14.2 % |
| SY | E9-C-SY | cosine | 11.2 % / 23.3 % | 19.2 % / 14.4 % |
| CY | E9-C-CY | learned | 2.5 % / 1.7 % | 20.5 % / 19.1 % |
| CY | E7 head, new init, CY | learned | 0.9 % / 1.0 % | 24.7 % / 25.8 % |

The cosine curves have high risk at very low coverage: some of the most confident matches are wrong. Adapted learned scores
remove most of that spike, which is where they help despite a lower AUROC on SY.
These thresholds use the benchmark's own val queries, so for MAP and MAPA on CY they do use 2023 val images. Thresholds set on the
training regime's own val queries are in the CSVs (`own_*`): on CY they also miss the budget, with cosine for E9-MAPA accepting
up to 8.2 % at 30 % risk.

![Risk-coverage, continuous shifts](figures/fig_risk_coverage_continuous.png)
![Risk-coverage, grid shifts](figures/fig_risk_coverage_grid.png)

### 3.5 Heading hardly uses the map

Test: rotate only the map by 90°, 400 observations per domain. A registration-based heading should turn by 90°.

| Released model | Heading unchanged (within 45°) | Heading follows the map |
|---|---|---|
| 90K, real queries | 95 % | 3 % |
| 90K, planar queries | 83 % | 7 % |
| Boston-SY val | 88 % | 7 % |
| Boston-CY val | 82 % | 8 % |

Training with rotated maps, where a query-only cue no longer predicts the label, gives chance heading on test (90-92°).

## 4. Findings and hypotheses

**Supported by the measurements**
- The detector collapse appears with Boston, not with planar rendering alone.
- Zero-shot learned scores are badly offset between queries.
- Adaptation improves detection on unseen Boston regions, including without 2023 images.
- Released heading predictions depend on the query, not on map alignment.

**Hypotheses, not proven**
- *Shadow direction is the heading cue.* Heading offsets are consistent within a region, change with the survey year and match
  the shadows in the crops inspected. No experiment has removed the shadows yet.
- *Pooled descriptors discard the layout needed to register heading.* The rotation result fits this, but it covers
  6 epochs with a frozen VGG.
- *The remaining CY gap comes from real change between 2019 and 2023.* Season, sensor and year are not separated.

## 5. Limitations and deviations

- **Seeds.** Shared-network runs have one seed. Small differences between them, such as E9 against E9-C, should not be ranked.
- **Regions.** The bootstrap has only 10 test regions, and there is no correction for multiple comparisons.
- **Pose constraint.** No epoch of E9-MAP, E9-C-MAP or any rotation run met the 110 % pose limit, because of heading. Their rows
  use the unconstrained best epoch. For the other selected runs both choices coincide.
- **Learning rate.** Val chose 1e-5 for E9-MAP and E9-C-MAP and 1e-4 for all other selected runs, so regimes differ in
  learning rate too.
- **Rotation runs** were added after I had seen heading offsets on test data. Treat them as exploratory.
- **Forgetting.** On 400 real 90K observations, selected 1e-4 models fall to 57-97° heading and 18-20 m position error, and
  1e-5 models to 29° and 12 m (released model: 11.6° and 8.4 m).
- **MAP poses.** MAP uses the poses of the dev observations. No 2023 pixels enter its training or selection (tested by
  recording file access).
- **Selection size.** Shared runs selected epochs on 1,000 val observations; thresholds use all 4,000.
- **90K planar queries.** 332 of 9,000 extend beyond the city image.
- **No real UAV images of Boston** exist in this benchmark.

## 6. Resources

| Item | Value |
|---|---|
| Hardware | RTX 5070 Ti Laptop, 12 GB |
| Shared training / validation | 122 / 31 min (12 runs, 2019), 53 / 19 min (4 runs, 2021), 38 / 12 min (4 rotation runs) |
| Head training | about 53 s each, 48 runs |
| Features / planar control / shared evaluation | about 65 / 20 / 97 min |
| GPU memory | at most 4.7 GiB reserved by the process; 9.1 GB in total on the GPU |
| GPU temperature | at most 68 °C |
| Lowest available RAM | 5.1 GB |
| Disk | 14 GB written, at least 868 GB free |
| Trainable parameters | E2 head 542,146; E7 head 542,081; E9 and E9-C 9,499,336 shared + 542,081 detector |

No safety pause was triggered and no stage failed. Each run folder records its configuration, seed, git commit and
initial checkpoint (with SHA-256 where one was loaded).

## 7. Recommended next experiments

1. **Heading module that compares spatial layouts**, trained with rotated maps. This targets the largest remaining error.
2. **Direct shadow test:** remove or relight shadows, or predict sun azimuth from the query.
3. **Per-query score normalization** for the detector, since within-query ranking is much better than pooled ranking.
4. **Map-only training with more regions and random poses.** It needs no flights, so data is cheap.
5. **Three or more seeds** for E9-CY, E9-MAP and E9-MAPA, with the same learning rate across regimes.
6. **Mix 90K samples into training** to limit forgetting.

## 8. Tests

| Suite | Result |
|---|---|
| `ood/tests`: adapt_boston, eval_boston, losses, coverage_metrics, training, shift_dataset, evaluation | 143 passed |
| `ood/models/tests` | 42 passed |
| `datasets/boston_cvgl/tests` | 15 passed |
| `ood/tests/test_boston_shift.py` | 6 of 8 passed, 1 failed, 1 timed out |

- **Failed:** `test_labels_against_projected_coordinates_and_exact_polygons`. An overlap label differs from the exact polygon by
  0.036; the tolerance is 0.03. The test was written for the smoke data. Its case and containment checks passed. I did not edit it.
- **Timed out at 280 s:** `test_unshifted_patches_equal_official_tiles_and_query`. I ran the same checks in four parallel parts
  over all 12,000 test observations on both benchmarks, and all passed.
- The new inference engine matches saved zero-shot predictions on 16 observations (position within 0.03 m, learned logit within 0.012).

## 9. Files

**Modified tracked files:** none. The zero-shot results in `outputs/boston_cvgl/` were only read.

**New code:** `ood/adapt_engine.py`, `ood/adapt_boston.py`, `ood/analyze_adapt.py`, `ood/adapt_tables.py`,
`ood/check_heading_cue.py`, `ood/plot_adapt.py`, `ood/run_adapt.sh`, `ood/ADAPT_BOSTON.md`, `ood/tests/test_adapt_boston.py`.

**New artifacts in `outputs/boston_adapt/`:**

| Folder | Content |
|---|---|
| `manifests/` | training pairs per epoch |
| `features/` | cached features |
| `heads/` | 48 head checkpoints with histories |
| `shared/` | 20 runs: checkpoints, histories, selection, configuration |
| `shared_eval/`, `planar90k/` | predictions |
| `analysis/`, `figures/`, `logs/` | CSVs, 8 figures (PNG and PDF), logs and resource record |
| `smoke/` | about 5.5 GB of smoke-test output, not used in any result |

**Completed:** all four phases, plus the heading test and rotation runs. **Remaining:** the experiments in section 7, and a decision on
the failing overlap tolerance.

## 10. Methodology paragraph for a paper

We adapted cross-view localization models trained on Bearing-UAV-90K to Boston using geographically disjoint development (3 regions,
4,000 observations), validation (3 regions, 4,000) and test (10 regions, 12,000) splits. We trained coverage heads on a frozen
network (three seeds) and fine-tuned the shared layers with pose supervision restricted to correctly centred map blocks
(one seed), keeping the VGG-16 backbone frozen. Training queries came from the benchmark's query year or, in a map-only setting,
were rendered from the reference-year mosaic, so that no query-year image was used for training or model selection. Epochs,
learning rates and 10 %-risk thresholds were chosen on validation regions. We report AUROC, AUPR, AURC, position error and heading
error under grid and continuous map shifts, compare each learned score with the maximum cosine similarity of the same model,
and give 95 % bootstrap intervals over test regions.
