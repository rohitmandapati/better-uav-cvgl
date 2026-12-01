# Tests 2–3: oracle vs closed-loop reference-block selection

Test 1 showed that a single Bearing-UAV prediction degrades sharply once the true position leaves the
2×2 reference block (Cases 3–4). Tests 2–3 move this to sequential localization along the released
navigation routes:

- **Test 2 (oracle block):** every reference block is chosen from the UAV's *true* position. Only
  block selection is oracle; the network still predicts position and heading. This measures
  per-observation error without recursive selection errors. It is a controlled reference condition
  for this model, not a bound on every localizer, and it is not the "oracle" ranking used in Test 1's
  risk–coverage curves.
- **Test 3 (closed loop):** the block for step *t* is chosen from the model's own estimate at
  step *t − 1*, so a bad estimate can select a block that no longer contains the UAV.

Both run the same fixed observation sequence. Only the block-selection policy differs (and, in the
optional gated modes, whether a prediction is accepted). Two further closed-loop modes propagate the
pose with the model's own predicted heading instead of the true displacement (see Heading
propagation). An implementation ablation switches the output unit and input channel order back to
nav.py's conventions.

Files: `ood/eval_navigation.py` (GPU harness), `ood/analyze_navigation.py` (CPU analysis),
`ood/test23.qsub` (SCC job).

## Upstream navigation (external/bearinguav, unchanged)

`naver/runners/nav.py` (`UAVNavigation.fly()`, run by `scripts/run_nav.sh`) is a **closed-loop
simulator**: the prediction drives both block selection and the UAV's next movement.

| Piece | Upstream behavior |
|---|---|
| Model | **satellite-view** checkpoint (`run_nav.sh`: `--uav_2d3d 2d`, `Bearing_UAV/satellite_view`). Same `PARCASGM_v5a` architecture as the cross-view model of Test 1, but separate weights, trained satellite→satellite on `c4m_254k_96bc_b15_s100`. |
| Observations | satellite crops, not UAV photos: `crop_target_patch` rotates the 4096 px city image (0.25 m/px) by the heading and crops 256 px = 64 m around the true position |
| Routes | `loc2traj/traj_wps_gcs/wps{34,36,37,38}bc_{50,51}.json`: 10–13 **sparse** waypoints, 31–226 m apart, 750–1170 m per route. The four `_50` routes use one pixel waypoint pattern and `37bc_51`/`38bc_51` share another (different city images). |
| Block selection | `get_nearest_block`: nearest of the 15×15 block centres on the 256 px tile grid (haversine distance). Never fails; points off the map get an edge block. |
| Motion | step `uav_step` = 25 m from the *predicted* position toward the next waypoint (`calculate_lon_lat_step_underllcs` uses 111,320 m/° for longitude too, so the true step is 20–25 m depending on direction and latitude); heading = direction of travel; take-off heading 90° (north) |
| Next block | selected from `cur_point_pred + cur_step` (prediction + commanded step); the simulated UAV moves by exactly that step |
| Success / stop | waypoint reached when the true *or* predicted position is within `th_arrive` = 20 m; route done at the last waypoint; stops after 384 steps or if the crop would leave the map |

## What the harness does

**Fixed route.** Each route's waypoints are expanded by running the `fly()` motion logic above with
a *perfect* localizer (prediction = truth). This gives the trajectory the upstream controller would
fly with perfect localization: 25 m steps, the 20 m arrival rule, and the 90° take-off heading. The
positions, headings and crops are generated once per route and reused by every mode. Predictions
never move the UAV, so feedback acts only through block selection.

The step itself has two options:
- `--motion metric` (default): every step is exactly `--uav-step` = 25 m along the commanded heading,
  in the local Cartesian map frame (square 0.25 m pixels).
- `--motion upstream` (diagnostic): nav.py's `calculate_lon_lat_step_underllcs`, whose longitude step
  is not scaled by cos(lat). A step is then 19.9–24.9 m, depending on direction and latitude. It is
  close to 25 m on the near-equatorial Singapore routes and shortest on east–west legs elsewhere.

Heading, arrival rule and stopping are the same in both. Checked on all eight routes:

| | `metric` (default) | `upstream` |
|---|---|---|
| observations per route | 36–52 (338 in total) | 36–56 (351 in total) |
| trajectory length | 875–1275 m | 814–1271 m |
| step length | 25.00 m | 19.9–24.9 m |

Under both, every route finishes without the crop leaving the map, and oracle selection gives
Case 1 at every observation.

**Modes.** Each mode sets the block-selection position. At t = 0 every mode uses the known true
start, so all modes see the same first block and give the same first prediction.

| Mode | Block chosen from (t > 0) | Role |
|---|---|---|
| `oracle` | true position | Test 2 |
| `closed-loop` | previous raw prediction | Test 3 baseline |
| `closed-loop-odom` | previous prediction + true displacement since the previous observation | upstream-compatible variant; equals nav.py's `cur_point_pred + cur_step`, because there the commanded step is the true motion (perfect odometry) |
| `closed-loop-heading` | previous prediction moved 25 m per upstream motion step along (previous *predicted* heading + commanded turn) | dead-reckoned motion term from the model's own output; no true position, heading or displacement |
| `gated@T` | previous *accepted* estimate | diagnostic: accept a prediction if max cosine similarity ≥ T, otherwise keep the previous accepted estimate (zero-motion fallback) |
| `gated-heading@T` | dead-reckoned prior from the previous *posterior* pose | accept predicted position + heading if max cosine ≥ T, otherwise the posterior is the prior pose; propagation continues through rejections |
| `dead-reckoning` | dead-reckoned prior from the previous posterior | baseline: the `gated-heading` logic with every prediction rejected, i.e. motion propagation only. The network still runs on the selected block (logged as `raw_*`), but its output is never used |

The closed-loop baseline never rejects, resets, searches neighbours, or stops at an invalid block.
Why several closed-loop modes: the nearest-block selector moves to the next block only once the selection
position is more than 1 unit (32 m) from the current block centre. The model was trained on targets
within ±1 unit. Without a motion term, the selected block can therefore stay put while the UAV moves
on; this was seen in the smoke test, and the full run quantifies it. `closed-loop-odom` isolates
error compounding from this lag. It uses ground-truth displacement, so it is an optimistic,
motion-compensated variant, not a deployable estimator. `closed-loop-heading` replaces the true
displacement by one estimated from the model's predicted heading and the known step length.

**Heading propagation** (`closed-loop-heading`, `gated-heading@T`, `dead-reckoning`).
- Upstream motion: the crop at observation *k* is rotated by the commanded heading *h_k*, and the
  UAV reached it by one step along *h_k*. The commanded turn of a step is *h_k − h_{k−1}* (wrapped
  to ±180°). It is a relative control input, taken from the fixed route.
- Prior pose at *t > 0*: start from the previous pose (position *p*, heading *θ*). For each upstream
  motion step *i* since the previous evaluated observation, move `--uav-step` (25 m) along
  *θ + r_i*, where *r_i* is the commanded heading change since that observation. The prior heading is
  *θ + r_last*. At stride 1 this is a single step along *θ* + the commanded turn. At strides 2 and 4
  the intervening steps and turns are summed, so all strides are supported.
- `closed-loop-heading`: the previous pose is the previous raw prediction (position + predicted
  heading), and the posterior is always the new prediction.
- `gated-heading@T`: the previous pose is the previous posterior. If max cosine ≥ T (the same rule
  as `gated@T`), the posterior is the predicted position and heading; otherwise it is the prior pose.
  The block is always selected from the prior position.
- Start pose: the known start position (as in every mode) and the upstream take-off heading, 90°.
- `--self-check` verifies the propagation against the route with the true heading over strides 1,
  2 and 4. The direction is always exact.
  - `metric` motion: the position is exact too (residual < 1e-9 m).
  - `upstream` motion: the only residual is step length, because the true step is 20–25 m and the
    propagation uses the nominal 25 m. On 34bc_50 that costs 2.71 m per step on average, 4.66 m at
    most.
- The commanded turns together with the take-off heading reproduce the true heading exactly. The
  `dead-reckoning` baseline (= `gated-heading` rejecting everything) therefore has zero heading
  error.
  - `metric` motion: its position is exact as well. The self-check measures a maximum drift of
    3e-9 m over 12 observations of 34bc_50.
  - `upstream` motion: it drifts only by the accumulated step-length bias (35.5 m after the same 12
    observations).
- The turns are the controller's commands along the fixed route, i.e. computed from true positions:
  a deployed controller would compute them from its own estimate.

**Deliberate deviations from nav.py.** Every other part of nav.py is reused unchanged.
1. *Position unit.* The model outputs offsets from the block centre in units of **128 px = 32 m**.
   This is the unit of the training labels and of upstream `cvphr_test.MLE`, and the one Test 1
   verified. nav.py's `pred_point_from_norm` multiplies by 256 px, a leftover from an older dataset
   (its ±0.5 clamp and 36 m/unit factor belong to 0.14 m/px maps). `--self-check` regenerates
   satellite-view training patches with `crop_target_patch`. With 128 px they match the stored images
   (mean |diff| 1.4 on a 0–255 scale); with 256 px they do not (47).
2. *Channel order.* Tiles and observations are fed as **RGB**, as in training and testing
   (`RSBlockDatasetPA_v3q` converts BGR→RGB). nav.py feeds raw cv2 BGR arrays.
3. *Feedback.* Predictions do not move the UAV (see Fixed route).
4. *I/O.* The map is read once per route; no per-step image files are written.
5. *Step length.* By default every route step is exactly 25 m (`--motion metric`). nav.py's lon/lat
   step gives 20–25 m; `--motion upstream` reproduces it.

`--self-check` also prints a diagnostic: oracle-block error on the first 12 observations of 34bc_50
under each convention.

| Convention | metric motion (default) | upstream motion |
|---|---|---|
| RGB + 128 px (used here) | 4.42 m, 4.1° | 3.99 m, 2.4° |
| BGR + 256 px (nav.py as written) | 25.9 m, 28.1° | 26.4 m, 20.4° |

Each cell is mean position error and mean heading error. The two motions give different crops, so
the columns differ.

**Implementation ablation.** Deviations 1 and 2 have independent switches: `--unit-px 128|256`
and `--channels RGB|BGR`. The default is the training-consistent 128 px / RGB. Both switches accept
several values, and every combination is then run on the same observations and blocks. Non-default
combinations carry a mode-label suffix, e.g. `oracle[256px,BGR]`, and every row records `unit_px`
and `channel_order`. Only the conversion of the model output (block centre + output × unit) and the
channel order of the five input images change. Image sizes, block geometry and the Case labels stay
at 128 px. Run the ablation in oracle mode, so that block selection cannot confound it:
`--mode oracle --unit-px 128 256 --channels RGB BGR`. The switches also apply to any other mode.

## Geometry and coordinates

- Map: 4096 × 4096 px, 0.25 m/px in both axes (checked from the map JSON), 1024 m square. Tile =
  256 px = 64 m; block = 2 × 2 tiles = 512 px = 128 m; block (bx, by) has top-left pixel
  (256·bx, 256·by) and centre (256·(bx+1), 256·(by+1)). Tiles p1..p4 = top-left, top-right,
  bottom-left, bottom-right.
- Model output (x, y): offset from the block centre in units of 128 px, x right, y **down**.
  Block edges are at ±2 units and the training region at ±1 unit.
- Global frame for all positions and errors: **map meters**, x east, y north, origin at the
  south-west (bottom-left) corner of the city image. Errors are Euclidean distances in meters. The
  self-check confirms they agree with upstream haversine to within 0.2%.
- Heading: degrees counter-clockwise from east (upstream CCS convention, verified against the
  training crops). Predicted heading = atan2 of the direction output. Error = wrapped absolute
  difference in [0°, 180°].
- Cases 1–4 use Test 1's `label()` from `ood/eval_shift.py`. The navigation footprint is the same
  64 m square rotated by the heading, so the overlap test transfers unchanged.
  - Case 1: true position within ±1 unit (the training region).
  - Case 2: inside the block but outside the training region.
  - Case 3: outside the block, footprint still overlapping it.
  - Case 4: no overlap.
  - Invalid block = Case 3 or 4.

## Data and checkpoints

| Needed for | Path (via the README symlinks) |
|---|---|
| maps | `external/bearinguav/Bearing_UAV_90K/city_rsi/` (the four `*_city.jpg` + `.json` for 34bc/36bc/37bc/38bc) |
| routes | `external/bearinguav/loc2traj/traj_wps_gcs/` (in the submodule) |
| model | `external/bearinguav/Bearing_UAV/satellite_view/{best_model.pth,training_configure.json}` |
| `--calibrate`, unit check | `data/Bearing_UAV_90K/c4m_254k_96bc_b15_s100/metadata/metadata.csv` and the `city?/sat_254k_*` patches it lists |
| first model build | torchvision VGG16 ImageNet weights (downloaded once; set `TORCH_HOME` as the qsub files do) |

Missing files stop the run with a message naming the path. Nothing is downloaded by the scripts.

## Commands

Run everything from the `better-uav-cvgl/` root.

```bash
# checks: geometry, feedback, heading propagation, ablation switches, observation consistency,
# 128 px unit (pass/fail), conventions (diagnostic)
python ood/eval_navigation.py --self-check

# smoke test: one route, 20 observations, oracle + closed-loop
python ood/eval_navigation.py --mode both --limit-routes 1 --limit-steps 20

# single modes
python ood/eval_navigation.py --mode oracle
python ood/eval_navigation.py --mode closed-loop

# full Tests 2-3 (all routes, upstream-compatible mode, stride study), then analysis
python ood/eval_navigation.py --mode all --stride 1 2 4 --run-id test23_local
python ood/analyze_navigation.py --csv outputs/navigation/test23_local/steps.csv

# optional gating: held-out thresholds first, then pass them explicitly
python ood/eval_navigation.py --calibrate --out outputs/navigation/test23_local
python ood/eval_navigation.py --mode all --stride 1 2 4 --threshold <tpr80> <tpr90> <tpr95> <tpr99> --run-id test23_local

# heading propagation only (all = the five base modes + gated and gated-heading at each threshold)
python ood/eval_navigation.py --mode oracle closed-loop-heading dead-reckoning gated-heading --threshold <tpr80> <tpr90> <tpr95> <tpr99>

# diagnostic: the same evaluation on routes generated with nav.py's original lon/lat steps (20-25 m)
python ood/eval_navigation.py --motion upstream --mode all --stride 1 2 4 --threshold <tpr80> <tpr90> <tpr95> <tpr99> --run-id test23_local_upstream_motion

# implementation ablation: oracle blocks, all four unit / channel-order combinations
python ood/eval_navigation.py --mode oracle --unit-px 128 256 --channels RGB BGR --run-id test23_local_ablation
python ood/analyze_navigation.py --csv outputs/navigation/test23_local_ablation/steps.csv
```

The analysis labels thresholds as held-out only when they match `calibration.json` in the run
directory. To reuse an earlier calibration, copy that file into the new run directory.

On SCC, from the repo root: `qsub ood/test23.qsub`. The job runs the self-check, gets the held-out
thresholds, runs the full evaluation (all modes, strides 1, 2, 4, both gated families at the four
thresholds) and the oracle implementation ablation, and analyses both. All of this uses the default
metric motion; the upstream-motion diagnostic is a commented-out step in the job. To reuse an existing
calibration instead of recomputing it, submit with
`qsub -v CAL=outputs/navigation/test23_<earlier job id>/calibration.json ood/test23.qsub`. It is
copied into the new run directory. Outputs go to `outputs/navigation/test23_<job id>/` and
`outputs/navigation/test23_<job id>_ablation/`, the log to `outputs/logs/test23_<job id>.log`, and
the job stops with an error if any step fails.

Other options: `--routes 34bc_50 37bc_51`, `--uav-step` (also the propagation step), `--th-arrive`, `--model-dir`,
`--maps`, `--device cpu|0`, `--seed` (recorded; the pipeline itself is deterministic).
Analysis options: `--persist`, `--persist-error`, `--severe`, `--stride`, `--min-class`.

## Outputs

```text
outputs/navigation/<run_id>/
    steps.csv          one row per evaluated observation per mode (and stride)
    route_runs.csv     per route x stride x mode: planned vs evaluated observations, termination reason
    config.json        checkpoint, model, maps, routes, modes, strides, thresholds, geometry,
                       failure definitions, deviations, parent + submodule commits, timing
    calibration.json   (if --calibrate was given this --out) held-out max-cosine thresholds
    upstream/<route>/nav_base_info.json   written by the upstream UAVNavigation constructor
    analysis/          summary.txt, route_metrics.csv, aggregate_metrics.csv, fig_*.png/.pdf
```

Key `steps.csv` columns. Positions are map meters; `*_norm` are model units.

- `step`: index along the evaluated sequence. `frame`: index along the full-resolution route.
- `distance_traveled_m`: true path length up to this observation.
- `step_displacement_m`: straight-line distance from the previous evaluated observation.
- `time_s`: always empty. Upstream has no timestamps and none are invented.
- `gt_*`: true position and heading. `selection_*`: the position used to pick the block.
- `block_x/y`: grid index of the block. `block_origin_x/y`: its top-left map pixel.
  `block_center_*_m`: its centre in map meters.
- `pred_*`: raw network output. `estimate_*`: the mode's estimate. They are equal except for
  rejected gated steps.
- `raw_position_error_m`: error of the prediction. `position_error_m`: error of the estimate.
  `heading_error_deg`: error of the predicted heading.
- `true_x/y_units`: true position relative to the block, in model units.
- `block_case`, `inside_block`, `overlap_ratio`, `distance_from_block_center_m`,
  `distance_outside_block_m`: block-case geometry (see above).
- `sim1..sim4`: pre-softmax cosine similarities for p1..p4, captured by a forward hook on
  `model.sim_pos_prior.cos` as in Test 1.
- `max_cosine_similarity`, `max_softmax_probability`, `similarity_spread`, `top1_top2_gap`:
  confidence scores. The softmax is the model's own, at T = 1 over the four cosines.
- `accepted`, `threshold`: gating decision and threshold.
- `severe_error_32m/64m`: thresholds applied to `position_error_m`.
- `inference_time_ms`, `obs_id`: forward-pass time and an md5 prefix of the observation crop.
- `unit_px`, `channel_order`: implementation variant (default 128, RGB).
- `commanded_turn_deg`: commanded heading change since the previous evaluated observation (route
  property; empty at step 0).
- `prior_position_error_m`: error of the position the block was selected from, i.e. each mode's
  prior. It is 0 for the oracle; in the heading modes it is the dead-reckoned position.
- Heading modes only (empty elsewhere): `prior_heading_deg` and `prior_heading_error_deg` (the
  propagated heading); `estimate_heading_deg` and `estimate_heading_error_deg` (the posterior
  heading). `est_displacement_x/y_m` and `est_displacement_m` give the dead-reckoned displacement
  from the previous pose, and `est_displacement_error_m` is its distance to the true displacement
  (from step 1).

## Metrics (analyze_navigation.py)

- Per route x stride x mode:
  - counts and coverage (evaluated / planned);
  - position error: mean, median, RMSE, p90, p95, max, final;
  - heading error: mean and median;
  - fraction of errors > 32 m and > 64 m;
  - Case 1–4 fractions and fraction inside the block.
- Failure dynamics per route:
  - valid / invalid counts and transitions;
  - first invalid step and the distance traveled before it;
  - invalid episodes: count, mean length, longest;
  - first step with error > 32 m and > 64 m, and the longest such runs;
  - spontaneous recovery: a later step with a valid block and error ≤ 32 m.
- Failure step = invalid block **or** error > 64 m (`--persist-error`). Persistent failure = at
  least 5 consecutive failure steps (`--persist`). Failure-free = no failure step at all.
- **Localization success** = the full planned sequence was evaluated with no persistent failure.
  This is *not* route completion: every mode follows the same fixed route whatever it predicts.
  Physical, controller-level waypoint completion would need upstream `fly()` itself (with the two
  fixes above). It is not run here.
- Paired differences to the oracle are computed at matched (route, stride, step) only, so routes
  that stopped early are never compared on different prefixes.
- Aggregates: **micro** pools all observations; **macro** weights every route equally. The mean
  paired difference also gets a 95% interval from resampling whole routes, because observations
  along a route are correlated and the routes are the independent units.
- Block-validity detection (Cases 1–2 vs 3–4, and Case 2 vs 3) on closed-loop observations only,
  never pooled with the oracle. Conventions follow Test 1: AUROC with the valid block as the positive
  class, AUPR with the invalid block as the positive class. Results are reported as unavailable when
  a class has fewer than 5 observations.
- Risk–coverage (Test 1's `severe_error.py` functions) is a *retrospective* ranking of logged
  predictions, not online gating. The gated mode is the online version.
- Gating thresholds: `summary.txt` labels each one as held-out (it matches `calibration.json` in the
  run directory) or exploratory. Both gated families use the same thresholds. `fig_gated` has one
  row per family. Each sweep is drawn in the colour of the mode it equals when every prediction is
  accepted (`gated` → `closed-loop`, `gated-heading` → `closed-loop-heading`), with that mode and the
  oracle as dashed references.
- Prior vs posterior pose: for every mode, the mean prior position error, the posterior (estimate)
  position error and the raw heading error. Heading modes also get prior and posterior heading
  error and the dead-reckoned displacement error, plus a per-route table with acceptance.
- Implementation ablation (if the CSV has suffixed modes): pooled error, heading error and severe
  rates per variant. Paired differences to the 128 px / RGB oracle with route-bootstrap intervals
  are in the report-ready block.
- Dead-reckoning baseline: a separate `summary.txt` section, not part of the figures or the
  report-ready block. It gives the baseline's pooled and route-mean error, final error, severe and
  invalid rates, and persistent failures. It then reports every other mode minus dead reckoning,
  paired at matched (route, step): mean difference, route-bootstrap interval, and the number of
  routes on which the mode beats dead reckoning. A negative difference means visual localization
  helped. The baseline's rows also appear in the aggregate and per-route tables. The `summary.txt`
  header states the route motion.

## Assumptions and limitations

- The maps are the same four city images the satellite-view model was trained on, so this is not a
  held-out-imagery test. The observations are satellite crops, not UAV photographs. Describe the
  experiments as satellite-view (simulated) navigation.
- The 8 routes use 4 distinct waypoint geometries. Each route gives only 36–52 observations at
  stride 1 (36–56 with upstream motion), so per-route statistics are small samples.
- The first observation has the upstream take-off heading (90°), not the direction of travel.
- Strides 2 and 4 subsample the same route, with no interpolation. With metric motion that is 50 m
  and 100 m of path between observations (straight-line spacing is shorter across turns), against
  25 m at stride 1. With upstream motion it is about 40–46 m and 72–85 m, against 20–25 m.
- Calibration uses the validation split of the satellite-view training set. It shares the city
  images, and upstream used it for checkpoint selection. Each threshold is a quantile of max
  cosine similarity on valid in-block samples: TPR q means a fraction q of valid predictions pass.
- The zero-motion fallback of the gated mode goes stale as the UAV moves. A rejected prediction is
  not a correct localization, so read gated results through the retained-estimate error, not the
  acceptance rate.
- The heading modes use the commanded turns of the fixed route and the nominal 25 m step. Both are
  control inputs, not measurements, and no motion noise is simulated. The dead-reckoned heading
  therefore has no drift of its own: heading errors enter only through accepted predictions.
  - Under the default metric motion the commanded motion *is* the true motion. The
    `dead-reckoning` baseline then reproduces the true route exactly, with zero error at every
    step and an oracle-identical block, so no visual mode can beat it. Report it as the
    noise-free motion-propagation reference. "Does visual localization improve on motion
    propagation?" has a non-trivial answer only when the motion model is wrong.
  - Here the only such case is the `--motion upstream` diagnostic: the propagation's 25 m step
    overshoots upstream's true 20–25 m step by up to ~5 m per step, close to 0 on the Singapore
    routes.
  - Likewise, a `gated-heading` run that rejects most predictions behaves like this exact-motion
    baseline rather than the visual localizer, so read it together with its acceptance rate.
- Nearest-block selection always returns a block, so the "estimate off the map" failure never
  makes inference impossible. It is logged as `selection_outside_map`. A non-finite estimate
  would end that mode's run, and the reason is recorded in `route_runs.csv`.

## Methodology paragraph (for the report)

We evaluated sequential localization with the released satellite-view Bearing-UAV checkpoint on
the eight Bearing-Naver routes, using the upstream navigation code unchanged where possible. Each
route's sparse waypoints were expanded into a fixed observation sequence by running the upstream
motion logic with a perfect localizer: 25 m steps toward the next waypoint, a 20 m arrival radius,
and a northward take-off. Each step was taken as exactly 25 m in the local metric map frame. This
corrects the upstream longitude step, which omits the cos(latitude) factor and yields 20–25 m
steps; that convention was kept as a diagnostic. Each observation is a 64 m satellite crop rotated to the direction of
travel, and the identical sequence was evaluated under every block-selection policy. In the oracle
condition (Test 2), the 2×2 reference block was selected by the upstream nearest-block rule from
the true position at every step. In the closed-loop condition (Test 3), it was selected from the
model's previous prediction, starting from the known start position, with no rejection or reset.
We also ran an upstream-compatible variant that adds the true displacement since the previous
observation, as the upstream simulator does with its commanded step. A deployable counterpart
replaces that displacement by dead reckoning: the previous prediction is moved by the nominal 25 m
step along the previous predicted heading plus the commanded turn. A confidence-gated version of it
accepts a predicted pose only when the maximum tile cosine similarity reaches a threshold calibrated
on held-out validation data, and otherwise keeps propagating the prior pose. The same logic with
every prediction rejected gives a dead-reckoning-only baseline. Because no motion noise was
simulated, this baseline is exact under the corrected motion, so it serves as a reference rather
than a competitor. Model outputs were converted
to map coordinates with the 32 m unit of the training labels, and inputs were fed in the training
color order. Both corrected inconsistencies in the upstream navigation script, verified against
the training patches. We quantified their effect by evaluating the oracle condition under all four
combinations of output unit (128 or 256 px) and channel order (RGB or BGR). For every observation
we recorded position and heading error, prior and posterior pose error, the block's
Test 1 case, and the four pre-softmax tile similarities. We report per-route and route-weighted
errors, invalid-block episodes, persistent failure (five consecutive observations with an invalid
block or error above 64 m), paired closed-loop-minus-oracle differences, and the AUROC of the
Test 1 confidence scores for block validity on closed-loop observations.
