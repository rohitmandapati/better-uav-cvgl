# Test 4: closed-loop destination navigation

Tests 2–3 evaluated localization along a **fixed** route: predictions chose the reference block but
never moved the UAV. In Test 4 the UAV gets a start position, a start heading and a destination. It
flies a fixed distance between observations toward the destination, steering from its **own pose
estimate**. Its true trajectory therefore emerges from the estimator–controller–simulator loop. A
localization error changes where the UAV flies next, which crop it sees next, and whether it stops
in the right place.

This is an offline benchmark for comparing localization policies in simulated satellite-view
navigation. It is not a flight controller. Nothing here models obstacles, dynamics or real UAV
imagery.

Files:
- `ood/eval_goal_navigation.py`: GPU harness (tasks, simulator, estimator, logging, `--self-check`).
- `ood/analyze_goal_navigation.py`: CPU metrics and figures.
- `ood/test4.qsub`: SCC job.

Tests 1–3 and the Bearing-UAV submodule are unchanged. The harness imports these pieces from
`ood/eval_navigation.py`:
- the model wrapper with the similarity hook;
- the block-selection rule of every policy (`selection`);
- dead reckoning (`propagate`);
- tile extraction, the coordinate conversions, `heading_err` and `wrap180`;
- the Test 1 `label()` for Cases 1–4.

## What is simulated

**Tasks** (`make_tasks`) are independent of the model and the policies. They are generated as
follows, separately for each of the four city maps of the released routes (34bc Tokyo, 36bc
Taipei, 37bc Singapore, 38bc San Francisco):
- `--tasks-per-city` tasks per map (default 20, so 80 in total);
- start: uniform in the square that lies `--margin` = 128 m inside the 1024 m map;
- destination: at a uniform distance in [`--min-dist`, `--max-dist`] = [300, 600] m, in a uniform
  direction, redrawn until it lies inside the same square;
- start heading: uniform in [0°, 360°). The satellite-view training headings are uniform too.

Each map has its own RNG stream, seeded from (`--seed`, city). The *i*-th task of a city therefore
never changes when tasks or cities are added. The tasks are saved as `tasks.csv` with an md5 in
`config.json`, and `--tasks <csv>` re-evaluates a saved task set. With seed 42 the default 80
tasks are 305–589 m long (mean 435 m).

**Simulator (ground truth, hidden from the estimator).** The simulator holds the true position and
heading. At each step:
1. *Observation.* It produces the upstream `crop_target_patch`: 256 px = 64 m, rotated by the true
   heading, centred on the true pixel, exactly as in Tests 2–3.
2. *Execution.* It executes the command: turn by the commanded turn *relative to the true heading*,
   then move the commanded step along the new true heading.
3. *Map edge.* It ends the episode (`out-of-map`) when the true crop would leave the map. This is
   the upstream `flag_out_of_map` bound.

**Estimator and controller.** Each observation is processed in this order:
1. The estimator selects a reference block from its prior. This is the upstream nearest-block rule,
   with the policy-specific rule from Tests 2–3.
2. It runs the network and forms a posterior pose (position + heading).
3. It declares arrival when the posterior is within `--arrive-radius` = 20 m (upstream
   `th_arrive`) of the destination.
4. Otherwise it commands:
   - bearing β = direction from the posterior to the destination;
   - turn = β − posterior heading;
   - step = min(spacing, estimated remaining distance). Only the final approach step is shortened,
     so the UAV stops at the estimated destination instead of oscillating around it.
5. The next prior is the posterior moved by this own command (dead reckoning).

The controller and the arrival decision never read the simulator. Every policy starts from the
**known start position and heading** (t = 0).

**Why turns are relative.** No compass or other absolute heading reference is assumed. The
posterior heading error therefore steers the true UAV off the commanded bearing: the true heading
after a turn = β + (true heading − posterior heading). This keeps Tests 2–3's assumption that
relative turns are known but absolute heading comes from estimation. It differs from nav.py, which
moves the true UAV exactly along the commanded absolute bearing.

**Motion conditions** (`--motion`, both by default; simulator-only):

| Condition | True motion | Role |
|---|---|---|
| `exact` | commanded turn and step executed exactly | exact-motion condition: dead reckoning from the known start is perfect here |
| `noisy` | executed turn += N(0, σ_h·√(L/25 m)); executed step = L·(1 + N(0, σ_s·√(25 m/L))), σ_h = `--heading-noise-deg` = 2°, σ_s = `--step-noise` = 0.05 | realistic: the estimator does not know the actuation errors |

- *Spacing-independent drift.* The noise is specified per 25 m commanded and scaled with the step
  length L. The accumulated error per distance flown is therefore the same at 25 m and 50 m spacing.
- *Heading drift.* Turns are relative, so heading errors accumulate as a random walk, as gyro drift
  would without a compass.
- *Common random numbers.* The noise draws depend only on (seed, task, spacing), so all modes of a
  task see the same sequence.
- *Assumed values.* The noise magnitudes are assumptions, not calibrated to an airframe. They are
  chosen so that, on these tasks, dead-reckoning drift is on the scale of the arrival radius to a
  few block widths.

**Spacing** (`--spacing 25 50`): the commanded movement between observations. Unlike Tests 2–3's
stride, the UAV actually flies 50 m between crops. The observation budget is
ceil(`--budget-factor` × straight-line distance / spacing) + 1 observations, with budget factor 2.

## Modes and the information each may use

| Mode | Block chosen from (t > 0) | Posterior pose (drives the controller) | Simulator information used | Role |
|---|---|---|---|---|
| `true-pose` | true position | true pose (network output logged only) | true position + heading | navigation reference (perfect localization) |
| `oracle` | true position | raw prediction | true position, for block selection only | oracle-assisted localization (Test 2 analogue) |
| `closed-loop` | previous raw prediction | raw prediction | none | realistic; Test 3 baseline |
| `closed-loop-odom` | previous prediction + true displacement | raw prediction | true displacement between observations | exact-motion reference (perfect odometry; nav.py-compatible) |
| `closed-loop-heading` | previous prediction + own commanded step | raw prediction | none | realistic |
| `gated-heading@T` | previous posterior + own commanded step (prior) | prediction if max cosine ≥ T, else the prior | none | realistic; T held out via `eval_navigation.py --calibrate` |
| `dead-reckoning` | prior (as gated-heading) | prior (network output logged only) | none | motion-only baseline; exact-motion reference under `exact` |

- *`closed-loop-heading` = Tests 2–3's definition.* Its prior equals Tests 2–3's "previous
  predicted heading + commanded turn". The commanded turn here is computed from that same
  posterior heading, so the prior is exactly the previous prediction moved by the command.
- *`gated` (zero-motion fallback) is not run.* It defines no heading, and the controller needs one.
- *What `--self-check` verifies:*
  - every selection rule;
  - `gated-heading@-2` (accepts everything) = `closed-loop-heading`;
  - `gated-heading@2` (rejects everything) = `dead-reckoning`;
  - under `exact` motion, `dead-reckoning` flies the `true-pose` path exactly;
  - dead-reckoning estimates and commands are identical with and without simulator noise
    (estimator isolation).

## Termination

| Reason | Meaning |
|---|---|
| `arrived` | arrival declared from the estimate and the true position within r (success) |
| `false-arrival` | arrival declared, true position farther than r |
| `max-steps` | observation budget exhausted without a declaration |
| `out-of-map` | the true crop would leave the map |
| `non-finite` | non-finite selection position (not observed so far) |
| `limit-steps` | `--limit-steps` (smoke test) reached before the budget |

The analysis also reports two diagnostics:
- *true reach:* some observed or final true position was within r, whether or not arrival was
  declared;
- *missed arrival:* true reach without a declaration.

## Deviations from nav.py

nav.py's satellite-view checkpoint, block grid, nearest-block rule, crop, take-off convention
(known start) and 20 m arrival radius are reused. The deviations are:
1. 1 unit = 128 px and RGB input, as Tests 2–3 (verified by `eval_navigation.py --self-check`).
2. Arrival is decided from the estimate only. nav.py also accepts the true position, which would
   leak the simulator into the stopping rule.
3. A single destination instead of a waypoint list. The final step is shortened to the estimated
   remaining distance.
4. Turns are executed relative to the true heading (see above). nav.py moves the true UAV exactly
   along the commanded absolute bearing.
5. Exact metric steps in the local map frame, as Tests 2–3's default `--motion metric`.
6. An observation budget instead of `MAX_DISTANCE / uav_step` (384 steps). No per-step image files.

## Commands

Run everything from the `better-uav-cvgl/` root.

```bash
# checks: tasks, geometry, noise, selection rules, controller, simulator, arrival, estimator isolation,
# false-arrival detection, observation = upstream crop at the true pose
python ood/eval_goal_navigation.py --self-check

# smoke test: one city, two tasks, 15 observations per episode, all modes (exploratory threshold)
python ood/eval_goal_navigation.py --cities 34bc --limit-tasks 2 --limit-steps 15 --mode all --threshold 0.57
python ood/analyze_goal_navigation.py

# full Test 4: held-out thresholds first (or copy an earlier calibration.json into the run dir)
python ood/eval_navigation.py --calibrate --out outputs/goal_navigation/test4_local
python ood/eval_goal_navigation.py --mode all --threshold <tpr80> <tpr90> <tpr95> <tpr99> --run-id test4_local
python ood/analyze_goal_navigation.py --csv outputs/goal_navigation/test4_local/steps.csv

# tasks only (no model), and re-evaluating a saved task set
python ood/eval_goal_navigation.py --write-tasks outputs/goal_navigation/tasks_seed42.csv
python ood/eval_goal_navigation.py --tasks outputs/goal_navigation/tasks_seed42.csv --mode oracle closed-loop-heading
```

On SCC, from the repo root: `qsub ood/test4.qsub`. The job runs both self-checks, gets the held-out
thresholds (or copies `CAL=...`, as `test23.qsub` does), runs the full benchmark and the analysis,
and stops with an error if any step fails. Outputs go to `outputs/goal_navigation/test4_<job id>/`
and the log to `outputs/logs/test4_<job id>.log`.

Size and speed: the default benchmark is 80 tasks × 2 spacings × 2 motions × 10 modes = 3,200
episodes. Observations are not shared between modes, because each mode flies its own path. On the
local RTX 5070 laptop GPU the smoke test took ≈ 40 ms per observation.

Experiment options:
- `--cities`, `--tasks-per-city`, `--min-dist`, `--max-dist`, `--margin`, `--seed`;
- `--spacing`, `--motion`, `--heading-noise-deg`, `--step-noise`;
- `--arrive-radius`, `--budget-factor`;
- `--limit-tasks` (per city), `--limit-steps`;
- `--model-dir`, `--maps`, `--device`.

Analysis options: `--severe`, `--persist`, `--persist-error`, `--min-class`, `--examples`.

## Outputs

```text
outputs/goal_navigation/<run_id>/
    tasks.csv          task_id, city, start_x/y_m, goal_x/y_m, start_heading_deg, straight_dist_m
    steps.csv          one row per observation (task x spacing x motion x mode x step)
    episodes.csv       one row per episode: termination, n_obs, budget, final true pose, path length
    config.json        model, maps, map sizes, task generation + md5, modes and their simulator inputs,
                       controller, simulator / noise model, termination definitions, deviations, commits
    calibration.json   (if --calibrate was run into this directory) held-out thresholds
    upstream/<city>/nav_base_info.json   written by the upstream UAVNavigation constructor
    analysis/          summary.txt, task_metrics.csv, aggregate_metrics.csv, paired.csv,
                       fig_goal_outcomes, fig_goal_terminal_distance, fig_goal_trajectories (.png/.pdf)
```

`steps.csv` reuses Tests 2–3's column names wherever the meaning is the same. Positions are in map
meters.

- *Simulator:*
  - `gt_x/y_m`, `gt_heading_deg`: true pose at the observation;
  - `true_dist_to_goal_m`;
  - `distance_traveled_m`: true path length so far;
  - `step_displacement_m`;
  - `obs_center_px_x/y`, `obs_id`: the crop centre and an md5 prefix of the crop;
  - `act_turn_error_deg`, `act_step_scale`: the hidden execution error of this row's command.
- *Estimator:*
  - `selection_*`: where the block was chosen from;
  - `block_*`;
  - `pred_*`: raw network output;
  - `accepted`;
  - `estimate_x/y_m`, `estimate_heading_deg`: the posterior;
  - `est_dist_to_goal_m`, `declared_arrival`;
  - `cmd_bearing_deg`, `cmd_turn_deg`, `cmd_step_m`: empty on an episode's last row.
- *Evaluation:*
  - `raw_position_error_m`, `position_error_m` (posterior), `heading_error_deg` (raw),
    `estimate_heading_error_deg`;
  - `prior_position_error_m`;
  - heading-mode prior and displacement columns, as in Tests 2–3;
  - `block_case` and the other Case geometry;
  - `sim1..4` and the four confidence scores;
  - `severe_error_32m/64m`, `inference_time_ms`.

## Metrics (analyze_goal_navigation.py)

- *Per episode* (`task_metrics.csv`):
  - success, false arrival, declared, true reach, missed arrival, termination;
  - terminal true distance to the destination and terminal localization error;
  - observation count, path length, path length / straight-line distance;
  - every Tests 2–3 sequence metric, via `analyze_navigation.seq_metrics`: error statistics, Case
    fractions, invalid-block episodes, first invalid step, severe-error runs, persistent failure
    (≥ 5 consecutive steps with an invalid block or error > 64 m), acceptance for gated modes.
- *Per spacing × motion × mode* (`aggregate_metrics.csv`):
  - success and false-arrival rates with 95% task-bootstrap intervals;
  - termination shares;
  - terminal distance (median, mean, p90; median for false arrivals);
  - localization error, pooled over observations and averaged over tasks;
  - invalid-block rate and share of tasks with any invalid block;
  - persistent failures, observation counts, path ratios.
- *Paired* (`paired.csv`, same tasks): every mode against `oracle` and against `true-pose`:
  - success and false-arrival differences with task-bootstrap intervals;
  - discordant task counts;
  - median terminal-distance difference;
  - path ratio and observation difference over tasks where both succeed.
- *Also in `summary.txt`:*
  - termination counts;
  - success per city;
  - success with vs without any invalid block;
  - block-validity detection (AUROC / AUPR of the Test 1 confidence scores, valid vs invalid
    blocks) on estimate-driven observations;
  - consistency checks recomputed from the logs (arrival rule, controller, simulator motion, oracle
    selection, step-0 identity, exact-motion dead-reckoning = true-pose path).
- *Figures:*
  - `fig_goal_outcomes`: termination shares per mode, with success intervals;
  - `fig_goal_terminal_distance`: terminal distance per task, coloured by termination;
  - `fig_goal_trajectories`: true paths of every policy on one example task per city, for each
    condition.
- *Gating thresholds* are labelled held-out only if they match `calibration.json` in the run
  directory.

## Assumptions and limitations

- **Imagery.** The maps are the satellite-view training maps, and the observations are satellite
  crops, not UAV photographs. This is simulated satellite-view navigation, not a held-out-imagery
  test. Tasks on one map share imagery: the bootstrap resamples tasks, and the per-city table shows
  the map dependence.
- **Motion model.** It is kinematic only: no dynamics, wind, altitude, turn-rate limits or
  obstacles. Turns snap to the command.
  - Exact motion makes `dead-reckoning` equal to `true-pose` by construction. Treat it as an
    exact-motion reference, not a competitor.
  - The noisy condition's magnitudes are assumptions, not calibrated values.
  - `closed-loop-odom` reads the true displacement in both conditions and stays an optimistic
    reference.
- **Heading reference.** No absolute heading reference is assumed (no compass). A compass-equipped
  UAV, as nav.py implicitly assumes, would not be steered off course by heading-estimate errors.
- **Initialization.** The start position and heading are known exactly, for every mode.
- **Observation-instant checks.** True reach and arrival are checked at observation instants only.
  The path between observations may pass closer to the destination.
- **Block lag (smoke test).** In the smoke test, the predictions stayed within about ±1 model unit
  (32 m) of the block centre. The nearest-block rule moves to the next block only beyond 1 unit, so
  without a motion term (`closed-loop`) the block did not follow the UAV. The UAV then flew on from
  a stale estimate and left the map. This was seen on 4 tasks only; the full run quantifies it.
- **Detection confound.** Block-validity detection on `closed-loop` observations is confounded with
  episode phase: valid blocks are mostly the first few observations. Read it as descriptive.
- **Scope.** Observations along an episode are correlated: tasks are the independent units. This is
  a comparative benchmark, not evidence of deployable performance.

## Methodology paragraph (for the report)

We evaluated closed-loop destination navigation with the released satellite-view Bearing-UAV
checkpoint. Tasks were generated reproducibly on the four city maps used by the released
navigation routes: 20 per map, each with a uniform start at least 128 m from the map edge, a
destination 300–600 m away, and a uniform start heading. Seed 42 was used, with one random stream
per map. In each episode the UAV started from a known position and heading. At every step it
observed a 64 m satellite crop centred on its true position and rotated by its true heading. A
2×2 reference block was selected by the upstream nearest-block rule, and the network estimated
position and heading. The UAV then turned toward the destination by the difference between the
bearing from its estimated position and its estimated heading, and flew a fixed 25 m or 50 m. The
final step was shortened to the estimated remaining distance. Arrival was declared when the
estimated position was within 20 m of the destination. A declaration was a success when the true
position was also within 20 m, and a false arrival otherwise. Episodes also ended when the
observation budget (twice the straight-line distance) was exhausted, or when the UAV left the map.
Turns were executed relative to the true heading, so heading-estimate errors deflected the true
path. Motion was either exact or perturbed by unobserved turn and step-length errors (2° and 5%
standard deviation per 25 m flown, identical across policies for a task). Policies differed only in
how the block and the pose estimate were formed:
- a perfect-localization reference;
- oracle-assisted localization, with blocks chosen from the true position;
- the closed loop from the previous prediction;
- an upstream-compatible variant adding the true displacement;
- a dead-reckoned prior from the UAV's own commands, with and without gating on held-out
  maximum-cosine thresholds;
- dead reckoning alone.

Model outputs used the 32 m unit and RGB input order of the training data. We report success and
false-arrival rates with task-bootstrap 95% intervals, terminal distance to the destination,
localization error, invalid-block rates and episodes, observation counts, path length relative to
the straight line, and termination reasons. Paired differences to oracle-assisted localization are
computed on identical tasks.
