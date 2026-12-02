"""Test 4: closed-loop destination navigation. The UAV gets a start position, start heading and
destination, and flies a fixed distance between observations toward the destination, steering from its
own pose estimate. Unlike Tests 2-3 there is no predetermined trajectory: the true path emerges from the
estimator + controller + simulator loop, so localization errors change where the UAV goes and what it
observes next. Method, outputs and caveats: ood/GOAL_NAVIGATION.md.

Three parts are kept separate:
  tasks       make_tasks(): reproducible start/destination/start-heading tuples on the four city maps;
              depend only on the seed, the map sizes and the task arguments (never on the model).
  simulator   ground-truth pose (true position + heading), the observation (upstream crop_target_patch at
              the true pose), execution of the commanded turn and step (exact or with actuation noise),
              and the true-distance check behind arrival / false arrival. Hidden from the estimator.
  estimator   prior pose -> reference block -> network -> posterior pose; the controller steers from the
              posterior only, and arrival is declared from the posterior only. Which simulator quantities a
              mode may read is listed in INFO (and written to config.json).
Per-observation logs and raw episode outcomes are written here; every metric is computed in
ood/analyze_goal_navigation.py.

Reused unchanged from ood/eval_navigation.py (Tests 2-3): Route's px <-> lon/lat <-> map-meter
conversions, Model (upstream position_angle_regression_ + the pre-softmax similarity hook), tiles_of,
selection (block-selection rule of every policy), propagate (dead reckoning), heading_err, wrap180,
upstream, load_model_files, git_rev, seed_all; Cases 1-4 from ood/eval_shift.py label(). Upstream
(external/bearinguav, unchanged): UAVNavigation (checkpoint, get_nearest_block, lnglat2xy),
crop_target_patch, generate_grid_blocks, vector2angle. Training-consistent conventions as in Tests 2-3:
1 model unit = 128 px = 32 m, RGB input, satellite-view checkpoint.

Modes (policy[@threshold]); at t = 0 every mode starts from the known true start pose:
  true-pose            navigation reference: the controller gets the simulator pose (perfect localization);
                       block from the true position, network output logged only
  oracle               oracle-assisted localization (Test 2 analogue): block from the true position,
                       pose = raw prediction
  closed-loop          block from the previous raw prediction, pose = raw prediction (Test 3 baseline)
  closed-loop-odom     block from previous prediction + true displacement (perfect odometry; exact-motion
                       reference, upstream-compatible)
  closed-loop-heading  block from previous prediction + own commanded step (= previous predicted heading +
                       commanded turn), pose = raw prediction
  gated-heading@T      prior = previous posterior + own commanded step; posterior = prediction if max cosine
                       >= T, else the prior pose (held-out T: eval_navigation.py --calibrate)
  dead-reckoning       gated-heading rejecting everything: commanded motion only (exact under --motion exact)
The zero-motion `gated` mode of Tests 2-3 is not run: it defines no heading, which the controller needs.

Run from better-uav-cvgl/:
  python ood/eval_goal_navigation.py --self-check                                        # checks only
  python ood/eval_goal_navigation.py --cities 34bc --limit-tasks 2 --limit-steps 15      # smoke test
  python ood/eval_goal_navigation.py --mode all --threshold <tpr80> <tpr90> <tpr95> <tpr99>   # Test 4
  python ood/eval_goal_navigation.py --write-tasks outputs/goal_navigation/tasks.csv     # tasks only
Outputs: <out>/<run_id>/steps.csv (one row per observation), episodes.csv (one row per task x spacing x
motion x mode), tasks.csv, config.json
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np, pandas as pd
from eval_shift import label                       # test 1 Cases 1-4: label(x, y, theta) in units
from eval_navigation import (TILE, UNIT, HEADING, Route, Model, upstream, device_id, need, load_model_files,
                             tiles_of, selection, propagate, heading_err, wrap180, git_rev, seed_all)

CITIES = ['34bc', '36bc', '37bc', '38bc']          # the four maps of the released routes (Tests 2-3)
POLICIES = ['true-pose', 'oracle', 'closed-loop', 'closed-loop-odom', 'closed-loop-heading', 'dead-reckoning']
GATED = ['gated-heading']
NOISE_REF_M = 25.0                                 # actuation noise is specified per 25 m of commanded travel
TASK_COLS = ['task_id', 'city', 'start_x_m', 'start_y_m', 'goal_x_m', 'goal_y_m', 'start_heading_deg',
             'straight_dist_m']
INFO = {   # what each mode's estimator may read from the simulator (everything else: own outputs + commands)
    'true-pose': dict(role='navigation reference (perfect localization)', block='true position',
                      pose='true position and heading (network output logged only)',
                      simulator_inputs='true position and heading at every step'),
    'oracle': dict(role='oracle-assisted localization (Test 2 analogue)', block='true position',
                   pose='raw prediction (position + heading)', simulator_inputs='true position, for block selection only'),
    'closed-loop': dict(role='realistic: estimator inputs only (Test 3 baseline)', block='previous raw prediction',
                        pose='raw prediction', simulator_inputs='none'),
    'closed-loop-odom': dict(role='exact-motion reference (perfect odometry; upstream nav.py-compatible)',
                             block='previous prediction + true displacement since the previous observation',
                             pose='raw prediction', simulator_inputs='true displacement between observations'),
    'closed-loop-heading': dict(role='realistic: estimator inputs only',
                                block='previous prediction + own commanded step (previous predicted heading + '
                                      'commanded turn)', pose='raw prediction', simulator_inputs='none'),
    'gated-heading': dict(role='realistic: estimator inputs only',
                          block='prior = previous posterior + own commanded step',
                          pose='prediction if max cosine >= T, else the prior pose', simulator_inputs='none'),
    'dead-reckoning': dict(role='motion-only baseline; exact-motion reference under --motion exact',
                           block='prior = previous posterior + own commanded step',
                           pose='prior pose (network output logged only)', simulator_inputs='none'),
}


def parse_args():
    ap = argparse.ArgumentParser(description='Test 4: closed-loop destination navigation')
    ap.add_argument('--mode', nargs='+', default=['all'], choices=POLICIES + GATED + ['all'],
                    help='all = the six policies (+ gated-heading at each --threshold)')
    ap.add_argument('--threshold', type=float, nargs='+', default=[],
                    help='gated-heading: max-cosine acceptance threshold(s); no default on purpose')
    ap.add_argument('--spacing', type=float, nargs='+', default=[25.0, 50.0],
                    help='commanded movement between observations (m)')
    ap.add_argument('--motion', nargs='+', default=['exact', 'noisy'], choices=['exact', 'noisy'],
                    help='simulator actuation: exact = commands executed exactly; noisy = turn and step-length '
                         'errors unknown to the estimator (--heading-noise-deg, --step-noise)')
    ap.add_argument('--heading-noise-deg', type=float, default=2.0,
                    help='noisy: std of the executed-turn error per 25 m commanded (deg); accumulates, no compass')
    ap.add_argument('--step-noise', type=float, default=0.05,
                    help='noisy: relative std of the executed step length per 25 m commanded')
    ap.add_argument('--arrive-radius', type=float, default=20.0, help='arrival radius (m), upstream th_arrive')
    ap.add_argument('--budget-factor', type=float, default=2.0,
                    help='observation budget: ceil(factor x straight-line distance / spacing) + 1 observations')
    ap.add_argument('--cities', nargs='+', default=CITIES, choices=CITIES)
    ap.add_argument('--tasks-per-city', type=int, default=20, help='generated tasks per city')
    ap.add_argument('--min-dist', type=float, default=300.0, help='start-destination distance range (m)')
    ap.add_argument('--max-dist', type=float, default=600.0)
    ap.add_argument('--margin', type=float, default=128.0,
                    help='starts and destinations lie at least this far (m) from the map edge')
    ap.add_argument('--tasks', default='', help='evaluate this tasks.csv instead of generating tasks')
    ap.add_argument('--write-tasks', default='', help='write the generated tasks to this CSV and exit')
    ap.add_argument('--limit-tasks', type=int, default=0, help='smoke test: first N tasks of each city')
    ap.add_argument('--limit-steps', type=int, default=0, help='smoke test: at most N observations per episode')
    ap.add_argument('--model-dir', default='external/bearinguav/Bearing_UAV/satellite_view',
                    help='best_model.pth + training_configure.json (upstream navigation uses satellite_view)')
    ap.add_argument('--bearing', default='external/bearinguav', help='Bearing-UAV code dir')
    ap.add_argument('--maps', default='', help='dir with the city_rsi images (default: upstream config path)')
    ap.add_argument('--out', default='outputs/goal_navigation')
    ap.add_argument('--run-id', default='', help='default: timestamp')
    ap.add_argument('--seed', type=int, default=42, help='tasks and actuation noise')
    ap.add_argument('--device', default='auto', help="'auto', 'cpu', or a CUDA index such as 0")
    ap.add_argument('--self-check', action='store_true', help='run task/simulator/estimator checks and exit')
    return ap.parse_args()


def policy(mode):
    return mode.split('@')[0]


# ---------------------------------------------------------------- tasks (independent of the model)
def map_file(U, args, city):
    return os.path.join(args.maps or U.base.rsi_dir_city8_25pp_4096bc, U.base.id_image_map[city])


def map_size_m(U, args, city):
    js = os.path.splitext(map_file(U, args, city))[0] + '.json'
    need(js, 'map metadata', 'download Bearing-UAV-90K (city_rsi/) and link it as in README.md (step 2)')
    J = U.base.rsijson2info(js)
    return J['width_pixel'] * J['lngm_per_pixel'], J['height_pixel'] * J['latm_per_pixel']


def make_tasks(sizes, cities, n, seed, dmin, dmax, margin):
    """n tasks per city in map meters (x east, y north, origin = SW corner). Start uniform in the box
    [margin, size - margin]^2; destination at a uniform distance in [dmin, dmax] in a uniform direction,
    redrawn until it lies in the box; start heading uniform in [0, 360) deg CCW from east (training
    headings are uniform too). One RNG stream per city (seed, city), so task i of a city depends only on
    the seed, the city and i: adding tasks or cities never changes existing ones."""
    if not 0 < dmin <= dmax:
        raise SystemExit('need 0 < --min-dist <= --max-dist')
    rows = []
    for city in cities:
        w, h = sizes[city]
        if dmax > math.hypot(w - 2 * margin, h - 2 * margin):
            raise SystemExit(f'--max-dist {dmax} m does not fit in the {city} box left by --margin {margin} m')
        rng = np.random.default_rng([seed, 0, int(city[:2])])
        for i in range(n):
            for _ in range(10000):
                sx, sy = rng.uniform(margin, w - margin), rng.uniform(margin, h - margin)
                for _ in range(100):
                    d, a = rng.uniform(dmin, dmax), rng.uniform(0, 2 * math.pi)
                    gx, gy = sx + d * math.cos(a), sy + d * math.sin(a)
                    if margin <= gx <= w - margin and margin <= gy <= h - margin:
                        break
                else:
                    continue                                   # no destination fits: redraw the start
                break
            rows.append(dict(task_id=f'{city}_g{i:03d}', city=city, start_x_m=sx, start_y_m=sy, goal_x_m=gx,
                             goal_y_m=gy, start_heading_deg=rng.uniform(0, 360), straight_dist_m=d))
    return pd.DataFrame(rows, columns=TASK_COLS)


def load_tasks(U, args):
    if args.tasks:
        need(args.tasks, 'task file', 'write one with --write-tasks or drop --tasks to generate tasks')
        T = pd.read_csv(args.tasks)
        miss = [c for c in TASK_COLS if c not in T]
        if miss:
            raise SystemExit(f'{args.tasks}: missing columns {miss}')
        T = T[T.city.isin(args.cities)].reset_index(drop=True)
    else:
        T = make_tasks({c: map_size_m(U, args, c) for c in args.cities}, args.cities, args.tasks_per_city,
                       args.seed, args.min_dist, args.max_dist, args.margin)
    if T.task_id.duplicated().any():
        raise SystemExit('duplicate task_id in the task table')
    return T


def tasks_md5(T):
    return hashlib.md5(T[TASK_COLS].to_csv(index=False, float_format='%.6f').encode()).hexdigest()


# ---------------------------------------------------------------- map (shared by simulator and estimator)
class CityMap(Route):
    """One city map: RGB image, 15x15 block grid and upstream UAVNavigation (checkpoint, get_nearest_block,
    lnglat2xy, position_angle_regression_), built as eval_navigation.Route builds them but without a
    released route. fly() is never called, so the start/end/waypoints handed to UAVNavigation are
    placeholders (the map centre). Inherits Route.ll2px / px2ll / m."""

    def __init__(self, U, args, city, out_dir):
        import cv2
        self.id = self.city = city
        img = map_file(U, args, city)
        hint = 'download Bearing-UAV-90K (city_rsi/) and link it as in README.md (step 2)'
        need(img, 'navigation map', hint); need(os.path.splitext(img)[0] + '.json', 'map metadata', hint)
        load_model_files(args)
        J = U.base.rsijson2info(os.path.splitext(img)[0] + '.json')
        if J['lngm_per_pixel'] != J['latm_per_pixel']:
            raise SystemExit(f'{img}: pixels are not square ({J["lngm_per_pixel"]} vs {J["latm_per_pixel"]} m)')
        self.gsd, self.W, self.H = J['latm_per_pixel'], J['width_pixel'], J['height_pixel']
        blocks = U.base.generate_grid_blocks(self.W, self.H, J['lng'], J['lat'], J['lng_per_pixel'],
                                             J['lat_per_pixel'], n_block=15)      # as main_nav_test
        mc, mk = U.models.load_config_and_model(args.model_dir)
        d = os.path.join(out_dir, 'upstream', city)
        os.makedirs(d, exist_ok=True)                                              # nav writes nav_base_info.json
        c = [J['lng'], J['lat']]
        step = min(args.spacing)
        self.nav = U.nav.UAVNavigation(
            start_point=c, end_point=c, waypoints=[c, c], block_cnt_point_dict=blocks, uav_2d3d='2d',
            uav_step=step, max_steps=int(U.base.MAX_DISTANCE / step), output_dir=d, th_arrive=args.arrive_radius,
            rs_traj_id=f'goal_{city}', rs_image_dir=img, rsi_type='254k', device_id=device_id(args),
            posreg_model_dir=os.path.join(args.model_dir, 'best_model.pth'), model_class=mc, model_kwargs=mk)
        self.img = cv2.cvtColor(U.utils.uniform_rsi_image(cv2.imread(img)), cv2.COLOR_BGR2RGB)
        self.map_path = img

    def px(self, xm, ym):
        """Map meters -> map pixels (inverse of Route.m)."""
        return xm / self.gsd, self.H - ym / self.gsd


def bearing(a, b):
    """Direction from map px a to map px b, deg CCW from east (map y points down)."""
    return math.degrees(math.atan2(a[1] - b[1], b[0] - a[0])) % 360.0


def out_of_map(C, ix, iy):
    """The 256 px observation crop would leave the map (nav.get_patches flag_out_of_map, as build_route)."""
    return iy - TILE // 2 < 0 or iy + TILE // 2 > C.H or ix - TILE // 2 < 0 or ix + TILE // 2 > C.W


# ---------------------------------------------------------------- simulator actuation (hidden from the estimator)
def noise_draws(seed, task_id, spacing, n):
    """Standard normals (turn, step) for each of n commands. Depend only on (seed, task, spacing): every
    mode of a task sees the same sequence (common random numbers)."""
    h = int(hashlib.md5(task_id.encode()).hexdigest()[:8], 16)
    return np.random.default_rng([seed, 1, h, int(round(spacing * 1000))]).standard_normal((n, 2))


def actuation(motion, z, args):
    """Simulator: (executed-turn error in deg, executed/commanded step-length ratio) of command t for a
    commanded step of L m. Variances scale with L so the accumulated error per distance flown does not
    depend on the observation spacing (std per 25 m = --heading-noise-deg and --step-noise)."""
    if motion == 'exact':
        return lambda t, L: (0.0, 1.0)

    def act(t, L):
        L = max(L, 1e-9)
        return (args.heading_noise_deg * math.sqrt(L / NOISE_REF_M) * z[t, 0],
                max(0.0, 1.0 + args.step_noise * math.sqrt(NOISE_REF_M / L) * z[t, 1]))
    return act


def budget(task, spacing, args):
    return int(math.ceil(args.budget_factor * task['straight_dist_m'] / spacing)) + 1


# ---------------------------------------------------------------- one episode
def run_episode(U, C, model, task, mode, spacing, act, max_obs, args, base, cache):
    """Fly one task with one mode. Returns per-observation rows and the raw episode outcome.
    Simulator state: p (map px), h (deg). Estimator state: prior / posterior (est, est_h) and the previous
    raw prediction. The controller reads (est, est_h) only; arrival is declared from est only."""
    pol = policy(mode)
    gate = pol in GATED or pol == 'dead-reckoning'
    thr = math.inf if pol == 'dead-reckoning' else (float(mode.split('@')[1]) if '@' in mode else np.nan)
    r, g = args.arrive_radius, C.px(task['goal_x_m'], task['goal_y_m'])
    p, h = C.px(task['start_x_m'], task['start_y_m']), float(task['start_heading_deg'])   # simulator
    p_prev, path = None, 0.0
    prior, prior_h = p, h                                         # estimator: known start pose
    prev_pred = est = est_h = None
    rows, term = [], None
    for t in range(max_obs):
        # ---- simulator: observation at the true pose
        ix, iy = C.nav.lnglat2xy(C.px2ll(p))                     # crop centre as nav.get_patches / build_route
        if out_of_map(C, ix, iy):
            term = 'out-of-map'; break
        if (ix, iy, h) not in cache:
            cache[(ix, iy, h)] = np.ascontiguousarray(U.visnav.crop_target_patch(ix, iy, h, C.img))
        obs = cache[(ix, iy, h)]
        # ---- estimator: block selection (simulator values reach it only for oracle / true-pose / odom)
        f, fp = dict(px=p[0], py=p[1]), (dict(px=p_prev[0], py=p_prev[1]) if t else None)
        src, src_h = est, est_h                                   # previous posterior (heading-mode prior source)
        sel = selection('oracle' if pol == 'true-pose' else pol, t, f, fp, prev_pred, est, prior)
        if not all(map(math.isfinite, sel)):
            term = 'non-finite'; break
        _, (bx, by) = C.nav.get_nearest_block(C.px2ll(sel))      # upstream nearest-block selection
        cx, cy = (bx + 1) * TILE, (by + 1) * TILE
        pos, d, sim, ms = model(tiles_of(C, bx, by), obs)
        pred, ph = (cx + pos[0] * UNIT, cy + pos[1] * UNIT), U.utils.vector2angle(d[0], d[1])
        acc = bool(sim.max() >= thr) if gate else True
        if pol == 'true-pose':
            est, est_h = p, h                                     # reference: the simulator pose
        elif pol in HEADING:
            est, est_h = (pred, ph) if acc else (prior, prior_h)
        else:
            est, est_h = pred, ph
        # ---- estimator: arrival decision and command (posterior pose only)
        d_est, d_true = C.gsd * math.dist(est, g), C.gsd * math.dist(p, g)
        declared = d_est <= r
        last = declared or t == max_obs - 1
        beta = turn = L = dh = sc = np.nan
        if not last:
            beta = bearing(est, g)
            turn, L = wrap180(beta - est_h), min(spacing, d_est)   # last step stops at the estimated goal
            dh, sc = act(t, L)                                    # simulator: execution error of this command
        # ---- log (evaluation only: errors use the simulator pose)
        xu, yu = (p[0] - cx) / UNIT, (p[1] - cy) / UNIT
        case, inside, ov, dist_out = label(xu, yu, h)
        q = np.exp(sim - sim.max()); q /= q.sum()                 # the model's own softmax (T = 1)
        s = np.sort(sim)
        gt, pm, em, sm, bm = C.m(p), C.m(pred), C.m(est), C.m(sel), C.m((cx, cy))
        dd = (np.nan,) * 4                                        # dead-reckoned displacement (heading modes)
        if t and pol in HEADING:
            a_, b_, g0 = C.m(src), C.m(prior), C.m(p_prev)
            dd = (b_[0] - a_[0], b_[1] - a_[1], math.dist(a_, b_),
                  math.dist((b_[0] - a_[0], b_[1] - a_[1]), (gt[0] - g0[0], gt[1] - g0[1])))
        hp = pol in HEADING
        rows.append(dict(
            base, mode=mode, policy=pol, threshold=thr if gate else np.nan, step=t,
            gt_x_m=gt[0], gt_y_m=gt[1], gt_heading_deg=h, true_dist_to_goal_m=d_true, distance_traveled_m=path,
            step_displacement_m=C.gsd * math.dist(p, p_prev) if t else 0.0, obs_center_px_x=ix, obs_center_px_y=iy,
            obs_id=hashlib.md5(obs.tobytes()).hexdigest()[:12],
            selection_x_m=sm[0], selection_y_m=sm[1], selection_outside_map=not (0 <= sel[0] < C.W and 0 <= sel[1] < C.H),
            block_x=bx, block_y=by, block_center_x_m=bm[0], block_center_y_m=bm[1], pred_x_norm=pos[0],
            pred_y_norm=pos[1], pred_x_m=pm[0], pred_y_m=pm[1], pred_heading_deg=ph, accepted=acc,
            estimate_x_m=em[0], estimate_y_m=em[1], estimate_heading_deg=est_h, est_dist_to_goal_m=d_est,
            declared_arrival=declared, cmd_bearing_deg=beta, cmd_turn_deg=turn, cmd_step_m=L,
            act_turn_error_deg=dh, act_step_scale=sc,
            raw_position_error_m=math.dist(pm, gt), position_error_m=math.dist(em, gt),
            heading_error_deg=heading_err(ph, h), estimate_heading_error_deg=heading_err(est_h, h),
            prior_position_error_m=math.dist(sm, gt), prior_heading_deg=prior_h if hp else np.nan,
            prior_heading_error_deg=heading_err(prior_h, h) if hp else np.nan,
            est_displacement_x_m=dd[0], est_displacement_y_m=dd[1], est_displacement_m=dd[2],
            est_displacement_error_m=dd[3],
            true_x_units=xu, true_y_units=yu, block_case=case, inside_block=inside, overlap_ratio=ov,
            distance_from_block_center_m=math.hypot(xu, yu) * UNIT * C.gsd, distance_outside_block_m=dist_out,
            sim1=sim[0], sim2=sim[1], sim3=sim[2], sim4=sim[3], max_cosine_similarity=s[-1],
            max_softmax_probability=q.max(), similarity_spread=s[-1] - s[0], top1_top2_gap=s[-1] - s[-2],
            severe_error_32m=math.dist(em, gt) > 32, severe_error_64m=math.dist(em, gt) > 64,
            inference_time_ms=ms))
        if declared:
            term = 'arrived' if d_true <= r else 'false-arrival'; break
        if last:
            term = 'max-steps'; break
        # ---- estimator: prior for t + 1 = own pose moved by own command (dead reckoning)
        prior, prior_h = propagate(est, est_h, [turn], L / C.gsd)
        prev_pred = pred
        # ---- simulator: execute the command (turn relative to the true heading, then move)
        p_prev = p
        p, h = propagate(p, h, [turn + dh], L * sc / C.gsd)
        path += L * sc
    gm = C.m(p)
    return rows, dict(base, mode=mode, policy=pol, threshold=thr if gate else np.nan, n_obs=len(rows),
                      termination=term, final_x_m=gm[0], final_y_m=gm[1], final_heading_deg=h,
                      final_true_dist_to_goal_m=C.gsd * math.dist(p, g), path_length_m=path)


# ---------------------------------------------------------------- bookkeeping
def expand_modes(args):
    modes = []
    for m in args.mode:
        modes += POLICIES if m == 'all' else ([] if m in GATED else [m])
    gated = 'gated-heading' in args.mode or ('all' in args.mode and args.threshold)
    if gated:
        if not args.threshold:
            raise SystemExit('gated-heading needs --threshold (held-out values: python ood/eval_navigation.py --calibrate)')
        modes += [f'gated-heading@{t:g}' for t in args.threshold]
    elif args.threshold:
        raise SystemExit('--threshold only applies to gated-heading: add --mode gated-heading (or all)')
    return list(dict.fromkeys(modes))


def main():
    args = parse_args()
    U = upstream(args)
    seed_all(args.seed)
    if args.self_check:
        return self_check(U, args)
    T = load_tasks(U, args)
    if args.write_tasks:
        os.makedirs(os.path.dirname(os.path.abspath(args.write_tasks)), exist_ok=True)
        T.to_csv(args.write_tasks, index=False)
        return print(f'saved {len(T)} tasks ({tasks_md5(T)}): {args.write_tasks}')
    modes = expand_modes(args)
    if min(args.spacing) <= 0 or args.arrive_radius < 0 or args.budget_factor < 1:
        raise SystemExit('need --spacing > 0, --arrive-radius >= 0, --budget-factor >= 1')
    load_model_files(args)
    smoke = bool(args.limit_tasks or args.limit_steps)
    run_id = args.run_id or time.strftime('%Y%m%d_%H%M%S') + ('_smoke' if smoke else '')
    out_dir = os.path.join(args.out, run_id)
    os.makedirs(out_dir, exist_ok=True)
    T.to_csv(os.path.join(out_dir, 'tasks.csv'), index=False)
    E = pd.concat([g.head(args.limit_tasks or None) for _, g in T.groupby('city', sort=False)])
    import torch
    mcfg = json.load(open(os.path.join(args.model_dir, 'training_configure.json')))
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = dict(
        run_id=run_id, command=' '.join(sys.argv), test='Test 4: closed-loop destination navigation',
        model_dir=args.model_dir, checkpoint=os.path.join(args.model_dir, 'best_model.pth'),
        model_type=f"Bearing-UAV {mcfg.get('model_class')}, satellite-view checkpoint (upstream navigation model)",
        model_training_dataset=mcfg.get('dataset'),
        observations='satellite crops (upstream crop_target_patch, 256 px = 64 m, rotated by the true heading, '
                     'centred on the true position)',
        conventions='1 model unit = 128 px = 32 m; RGB input (training-consistent, as Tests 2-3 default)',
        maps=args.maps or str(U.base.rsi_dir_city8_25pp_4096bc), cities=args.cities,
        map_size_m={c: map_size_m(U, args, c) for c in args.cities},
        tasks=dict(file=args.tasks or 'generated', md5=tasks_md5(T), n_tasks=len(T), n_evaluated=len(E),
                   tasks_per_city=None if args.tasks else args.tasks_per_city, min_dist_m=args.min_dist,
                   max_dist_m=args.max_dist, margin_m=args.margin,
                   generation='start uniform in [margin, size - margin]^2, destination at a uniform distance in '
                              '[min, max] and uniform direction (redrawn until inside the box), start heading '
                              'uniform in [0, 360); one RNG stream per (seed, city)'),
        modes=modes, information=INFO, spacing_m=args.spacing, motion=args.motion, seed=args.seed,
        thresholds=args.threshold, arrive_radius_m=args.arrive_radius, budget_factor=args.budget_factor,
        limit_tasks=args.limit_tasks, limit_steps=args.limit_steps,
        controller='bearing from the posterior position to the destination; commanded turn = bearing - posterior '
                   'heading; commanded step = min(spacing, estimated distance to the destination); arrival '
                   'declared when the estimated distance <= arrive_radius_m (no simulator information)',
        simulator=dict(turns='executed relative to the true heading (no absolute heading reference), so the '
                             'posterior heading error steers the UAV off the commanded bearing',
                       exact='commanded turn and step executed exactly',
                       noisy=dict(heading_noise_deg_per_25m=args.heading_noise_deg, step_noise_per_25m=args.step_noise,
                                  model='executed turn += N(0, sd_h sqrt(L/25)); executed step = L (1 + N(0, sd_s '
                                        'sqrt(25/L))); same draws for every mode of a (task, spacing)'),
                       stop='out-of-map when the true 256 px crop would leave the map (as upstream)'),
        termination=['arrived: declared and true distance <= arrive_radius_m',
                     'false-arrival: declared and true distance > arrive_radius_m',
                     'max-steps: observation budget exhausted', 'out-of-map', 'non-finite estimate',
                     'limit-steps: smoke-test limit reached before the budget'],
        geometry=dict(m_per_px=0.25, tile_px=TILE, block_px=2 * TILE, unit_px=UNIT, unit_m=32.0,
                      global_frame='map meters: x east, y north, origin = SW image corner',
                      heading='deg CCW from east'),
        deviations_from_nav_py=['1 unit = 128 px and RGB input (as Tests 2-3 default)',
                                'arrival from the estimate only (nav.py also accepts the true position)',
                                'single destination instead of waypoint lists; last step shortened to the '
                                'estimated remaining distance',
                                'turns executed relative to the true heading (nav.py moves along the commanded '
                                'absolute bearing exactly)',
                                'exact metric steps in the map frame (as Tests 2-3 --motion metric)',
                                'observation budget instead of MAX_DISTANCE / uav_step', 'no per-step image files'],
        commits=dict(parent=git_rev(repo), bearinguav=git_rev(os.path.abspath(args.bearing))),
        torch=torch.__version__, cuda=torch.cuda.is_available() and args.device != 'cpu',
        started=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(cfg, open(os.path.join(out_dir, 'config.json'), 'w'), indent=2)
    print(f'run {run_id}: {len(E)} of {len(T)} tasks, cities {list(E.city.unique())}\n  modes {modes}\n'
          f'  spacing {args.spacing} m  motion {args.motion}  arrive radius {args.arrive_radius} m')

    rows, eps, t_start = [], [], time.time()
    for city, tasks in E.groupby('city', sort=False):
        C = CityMap(U, args, city, out_dir)
        model = Model(C.nav)
        try:
            for _, task in tasks.iterrows():
                for spacing in args.spacing:
                    nb = budget(task, spacing, args)
                    max_obs = min(nb, args.limit_steps or nb)
                    z = noise_draws(args.seed, task.task_id, spacing, nb)
                    for motion in args.motion:
                        cache = {}
                        base = dict(run_id=run_id, task_id=task.task_id, city=city, spacing_m=spacing, motion=motion,
                                    seed=args.seed)
                        for mode in modes:
                            r, ep = run_episode(U, C, model, task, mode, spacing, actuation(motion, z, args), max_obs,
                                                args, base, cache)
                            if ep['termination'] == 'max-steps' and max_obs < nb:
                                ep['termination'] = 'limit-steps'
                            ep.update({k: task[k] for k in TASK_COLS[2:]}, budget_obs=nb, max_obs=max_obs,
                                      arrive_radius_m=args.arrive_radius)
                            rows += r; eps.append(ep)
                            e = np.array([x['position_error_m'] for x in r] or [np.nan])
                            print(f'  {task.task_id} {spacing:g} m {motion:>5} {mode:>22}: {len(r):3d}/{nb} obs  '
                                  f'mean loc err {np.nanmean(e):7.2f} m  final dist {ep["final_true_dist_to_goal_m"]:7.1f} m  '
                                  f'invalid {np.mean([x["block_case"] >= 3 for x in r] or [np.nan]):.2f}  '
                                  f'[{ep["termination"]}]', flush=True)
        finally:
            model.close()
            del C, model
    steps = pd.DataFrame(rows)
    steps.to_csv(os.path.join(out_dir, 'steps.csv'), index=False)
    pd.DataFrame(eps).to_csv(os.path.join(out_dir, 'episodes.csv'), index=False)
    cfg.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t_start, 1),
               n_rows=len(steps), n_episodes=len(eps))
    json.dump(cfg, open(os.path.join(out_dir, 'config.json'), 'w'), indent=2)
    print(f'\nsaved {len(steps)} rows / {len(eps)} episodes: {out_dir}/steps.csv, episodes.csv (+ tasks.csv, config.json)')
    print(f'analysis: python ood/analyze_goal_navigation.py --csv {out_dir}/steps.csv')


# ---------------------------------------------------------------- self-check
def self_check(U, args):
    """Task generation, geometry, simulator / estimator separation, controller, arrival and observation checks."""
    import tempfile
    fails = []

    def check(name, ok, detail=''):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'   {detail}' if detail else ''))
        if not ok:
            fails.append(name)

    # tasks
    sizes = {c: map_size_m(U, args, c) for c in CITIES}
    mk = lambda n, s: make_tasks(sizes, CITIES, n, s, args.min_dist, args.max_dist, args.margin)
    A, B, L8 = mk(5, args.seed), mk(5, args.seed), mk(8, args.seed)
    check('task generation is reproducible (same seed -> identical tasks)', A.equals(B), tasks_md5(A))
    check('adding tasks keeps the existing ones (per-city streams)',
          pd.concat([g.head(5) for _, g in L8.groupby('city', sort=False)]).reset_index(drop=True).equals(A))
    check('another seed gives other tasks', not mk(5, args.seed + 1)[TASK_COLS[2:]].equals(A[TASK_COLS[2:]]))
    lo, hi = args.margin, [sizes[c] for c in L8.city]
    ok = all(lo <= v <= s[i] - lo for (_, r), s in zip(L8.iterrows(), hi)
             for v, i in ((r.start_x_m, 0), (r.start_y_m, 1), (r.goal_x_m, 0), (r.goal_y_m, 1)))
    dist = np.hypot(L8.goal_x_m - L8.start_x_m, L8.goal_y_m - L8.start_y_m)
    check('starts / destinations inside the margin box, distance in range, heading in [0, 360)',
          ok and np.allclose(dist, L8.straight_dist_m) and dist.between(args.min_dist, args.max_dist).all()
          and L8.start_heading_deg.between(0, 360).all(), f'{len(L8)} tasks, {dist.min():.0f}-{dist.max():.0f} m')
    # map geometry
    T = A[A.city == CITIES[0]].reset_index(drop=True)
    C = CityMap(U, args, CITIES[0], tempfile.mkdtemp())
    x = (123.4, 876.5)
    check('map meters -> px -> map meters round trip', math.dist(C.m(C.px(*x)), x) < 1e-9)
    a, b = (1000.0, 3000.0), (1400.0, 2700.0)
    hv, _ = C.nav.calculate_distance(C.px2ll(a), C.px2ll(b))
    check('map-meter distance matches upstream haversine', abs(math.dist(C.m(a), C.m(b)) - hv) / hv < 0.01)
    check('bearing: east = 0, north (map y up) = 90, west = 180, south = 270',
          [round(bearing((0, 0), q), 9) for q in [(1, 0), (0, -1), (-1, 0), (0, 1)]] == [0, 90, 180, 270])
    p0, g0 = (1000.0, 2000.0), (1300.0, 1600.0)
    q, qh = propagate(p0, 37.0, [wrap180(bearing(p0, g0) - 37.0)], math.dist(p0, g0))
    check('propagate along the commanded bearing by the remaining distance lands on the destination',
          math.dist(q, g0) < 1e-9 and abs(qh - bearing(p0, g0)) < 1e-9)
    check('out-of-map predicate = upstream crop bound (128 px from the edge)',
          not out_of_map(C, 128, 128) and out_of_map(C, 127, 2000) and out_of_map(C, 2000, C.H - 127)
          and not out_of_map(C, C.W - 128, C.H - 128))
    z1, z2 = noise_draws(args.seed, 'x', 25.0, 30), noise_draws(args.seed, 'x', 25.0, 30)
    check('actuation noise: common random numbers per (task, spacing), different across spacings',
          np.array_equal(z1, z2) and not np.array_equal(z1, noise_draws(args.seed, 'x', 50.0, 30)))
    act = actuation('noisy', np.ones((2, 2)), args)
    (h25, s25), (h50, s50) = act(0, 25.0), act(0, 50.0)
    check('actuation noise per distance flown is spacing-independent (variance per m equal at 25 and 50 m)',
          abs(h25 ** 2 / 25 - h50 ** 2 / 50) < 1e-12 and abs((25 * (s25 - 1)) ** 2 / 25 - (50 * (s50 - 1)) ** 2 / 50) < 1e-9)
    # episodes with the real network on the shortest of the first tasks
    task = T.loc[T.straight_dist_m.idxmin()]
    sp = min(args.spacing)
    nb = budget(task, sp, args)
    z = noise_draws(args.seed, task.task_id, sp, nb)
    model = Model(C.nav)
    run = lambda m, act_, s=sp: run_episode(U, C, model, task, m, s, act_, budget(task, s, args), args, {}, {})
    ex, ny = actuation('exact', z, args), actuation('noisy', z, args)
    goal = C.px(task.goal_x_m, task.goal_y_m)
    try:
        R = {m: run(m, ex) for m in POLICIES + ['gated-heading@-2', 'gated-heading@2']}
        Rn = {m: run(m, ny) for m in ('true-pose', 'dead-reckoning')}
        biased = run('dead-reckoning', lambda t, L: (0.0, 1.2))   # overshoot < the 96 m crop-safe margin
        wide = run('true-pose', ex, max(args.spacing))
        obs_ok = True
        for r in R['closed-loop'][0][:4]:
            o = np.ascontiguousarray(U.visnav.crop_target_patch(r['obs_center_px_x'], r['obs_center_px_y'],
                                                                r['gt_heading_deg'], C.img))
            obs_ok &= hashlib.md5(o.tobytes()).hexdigest()[:12] == r['obs_id']
    finally:
        model.close()
    print(f'self-check episodes on {task.task_id}: {task.straight_dist_m:.0f} m, spacing {sp:g} m, budget {nb} obs')
    tp, ep = R['true-pose']
    check('true-pose, exact motion: straight to the destination and arrives',
          ep['termination'] == 'arrived' and all(abs(r['cmd_turn_deg']) < 1e-6 for r in tp[1:-1])
          and abs(ep['path_length_m'] + tp[-1]['true_dist_to_goal_m'] - task.straight_dist_m) < 1e-6
          and all(abs(r['step_displacement_m'] - sp) < 1e-6 for r in tp[1:-1]),
          f'{ep["n_obs"]} obs, final distance {ep["final_true_dist_to_goal_m"]:.2f} m')
    w, we = wide
    check(f'true-pose at {max(args.spacing):g} m spacing: every step {max(args.spacing):g} m but the last',
          we['termination'] == 'arrived' and all(abs(r['step_displacement_m'] - max(args.spacing)) < 1e-6 for r in w[1:-1]),
          f'{we["n_obs"]} obs')
    dr = R['dead-reckoning'][0]
    check('dead-reckoning, exact motion: same true path as true-pose and zero estimate error (exact-motion reference)',
          len(dr) == len(tp) and max(math.dist((a['gt_x_m'], a['gt_y_m']), (b['gt_x_m'], b['gt_y_m'])) for a, b in zip(dr, tp)) < 1e-6
          and max(r['position_error_m'] for r in dr) < 1e-6)
    r0 = [R[m][0][0] for m in R]
    check('identical step-0 observation, block and prediction in all modes',
          len({(r['obs_id'], r['block_x'], r['block_y']) for r in r0}) == 1
          and max(abs(r['pred_x_m'] - r0[0]['pred_x_m']) + abs(r['pred_y_m'] - r0[0]['pred_y_m']) for r in r0) < 1e-6)
    sel = lambda r: (r['selection_x_m'], r['selection_y_m'])
    check('true-pose / oracle select the block from the true position',
          all(math.dist(sel(r), (r['gt_x_m'], r['gt_y_m'])) < 1e-6 for m in ('true-pose', 'oracle') for r in R[m][0]))
    cl, co, ch = R['closed-loop'][0], R['closed-loop-odom'][0], R['closed-loop-heading'][0]
    check('closed-loop selects from the previous prediction',
          all(math.dist(sel(cl[t]), (cl[t - 1]['pred_x_m'], cl[t - 1]['pred_y_m'])) < 1e-6 for t in range(1, len(cl))))
    check('closed-loop-odom selects from the previous prediction + true displacement',
          all(math.dist(sel(co[t]), (co[t - 1]['pred_x_m'] + co[t]['gt_x_m'] - co[t - 1]['gt_x_m'],
                                     co[t - 1]['pred_y_m'] + co[t]['gt_y_m'] - co[t - 1]['gt_y_m'])) < 1e-6
              for t in range(1, len(co))))
    cmd = lambda r: (r['pred_x_m'] + r['cmd_step_m'] * math.cos(math.radians(r['cmd_bearing_deg'])),
                     r['pred_y_m'] + r['cmd_step_m'] * math.sin(math.radians(r['cmd_bearing_deg'])))
    check('closed-loop-heading selects from the previous prediction + own commanded step (map meters, north up)',
          all(math.dist(sel(ch[t]), cmd(ch[t - 1])) < 1e-6 for t in range(1, len(ch))))
    same = lambda a, b: all((x['block_x'], x['block_y'], round(x['estimate_x_m'], 9), round(x['estimate_y_m'], 9))
                            == (y['block_x'], y['block_y'], round(y['estimate_x_m'], 9), round(y['estimate_y_m'], 9))
                            for x, y in zip(a, b)) and len(a) == len(b)
    check('gated-heading accepting everything = closed-loop-heading', same(R['gated-heading@-2'][0], ch))
    check('gated-heading rejecting everything = dead-reckoning', same(R['gated-heading@2'][0], dr))
    gm = lambda r: C.px(r['estimate_x_m'], r['estimate_y_m'])
    allrows = [r for m in R for r in R[m][0]]
    check('controller: commanded bearing = bearing from the posterior to the destination, step = min(spacing, '
          'estimated distance)',
          all(abs(wrap180(r['cmd_bearing_deg'] - bearing(gm(r), goal))) < 1e-6 and abs(r['cmd_step_m'] - min(sp, r['est_dist_to_goal_m'])) < 1e-6
              for r in allrows if not math.isnan(r['cmd_bearing_deg'])))
    mv = True                                                     # simulator: executes the logged command
    for m in R:
        rr = R[m][0]
        for a_, b_ in zip(rr, rr[1:]):
            hn = (a_['gt_heading_deg'] + a_['cmd_turn_deg'] + a_['act_turn_error_deg']) % 360
            Ls = a_['cmd_step_m'] * a_['act_step_scale']
            mv &= heading_err(hn, b_['gt_heading_deg']) < 1e-6 and math.dist(
                (a_['gt_x_m'] + Ls * math.cos(math.radians(hn)), a_['gt_y_m'] + Ls * math.sin(math.radians(hn))),
                (b_['gt_x_m'], b_['gt_y_m'])) < 1e-6
    check('simulator moves by the commanded turn (relative to the true heading) and step', mv)
    check('arrival: declared iff estimated distance <= radius; only the last observation declares; arrived iff '
          'the true distance <= radius there',
          all(r['declared_arrival'] == (r['est_dist_to_goal_m'] <= args.arrive_radius) for r in allrows)
          and all(not r['declared_arrival'] for m in R for r in R[m][0][:-1])
          and all((R[m][1]['termination'] == 'arrived') == (R[m][0][-1]['declared_arrival'] and
                                                             R[m][0][-1]['true_dist_to_goal_m'] <= args.arrive_radius) for m in R))
    check('observations = upstream crop at the logged true pose', obs_ok)
    dn, en = Rn['dead-reckoning']
    check('estimator isolation: dead-reckoning estimates and commands do not change with simulator noise',
          len(dn) == len(dr) and all(abs(a_['estimate_x_m'] - b_['estimate_x_m']) + abs(a_['cmd_turn_deg'] - b_['cmd_turn_deg'])
                                     < 1e-9 if not math.isnan(a_['cmd_turn_deg']) else True for a_, b_ in zip(dn, dr))
          and max(r['position_error_m'] for r in dn) > 1.0,
          f'noisy final true distance {en["final_true_dist_to_goal_m"]:.1f} m, max estimate error '
          f'{max(r["position_error_m"] for r in dn):.1f} m')
    check('true-pose under noise still arrives (feedback from the true pose)', Rn['true-pose'][1]['termination'] == 'arrived')
    bb, be = biased
    check('false arrival: dead-reckoning with steps executed 1.2x long declares at the same observation, true '
          'distance > radius', be['termination'] == 'false-arrival' and len(bb) == len(dr),
          f'declared at estimated {bb[-1]["est_dist_to_goal_m"]:.1f} m, true {bb[-1]["true_dist_to_goal_m"]:.1f} m')
    print('      diagnostic (exact motion, this task): ' + ', '.join(
        f'{m} {R[m][1]["termination"]} {R[m][1]["final_true_dist_to_goal_m"]:.1f} m' for m in POLICIES))
    print(f"\nself-check: {'all passed' if not fails else f'{len(fails)} FAILED: {fails}'}")
    if fails:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
