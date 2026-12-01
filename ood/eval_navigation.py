"""Tests 2-3: sequential localization on the eight released Bearing-Naver routes, with the 2x2
reference block chosen from the true position (Test 2, oracle) or from the model's own previous
estimate (Test 3, closed loop). Method, outputs and caveats: ood/NAVIGATION.md.

Fixed route: each route's sparse waypoints are expanded into observations by running the upstream
navigation motion logic (naver/runners/nav.py fly(): 25 m steps toward the next waypoint, arrival
within 20 m, take-off heading 90 deg) with a perfect localizer. Positions, headings and image crops
are generated once per route and shared by every mode; predictions never move the UAV.
--motion metric (default): each step is exactly --uav-step meters along the commanded heading in the
local Cartesian map frame (square 0.25 m pixels). --motion upstream (diagnostic): nav.py's lon/lat
step, whose longitude part is not scaled by cos(lat), so a step is 20-25 m depending on direction.

Reused unchanged from upstream (external/bearinguav): UAVNavigation (checkpoint loading,
get_nearest_block = block selection, calculate_ref_direct_angle, calculate_distance, lnglat2xy,
position_angle_regression_ = inference), crop_target_patch (observation = rotated satellite crop),
convert_llcs_to_ccs_vector / vector2angle / calculate_lon_lat_step_underllcs, generate_grid_blocks.
Cases 1-4 come from ood/eval_shift.py label() (same 64 m footprint and 32 m unit as test 1).

Two deliberate deviations from nav.py, both checked by --self-check:
  * model output is converted with 1 unit = 128 px = 32 m, the unit of the training labels and of
    upstream cvphr_test.MLE; nav.py's pred_point_from_norm uses 256 px (older dataset version)
  * tiles and observation are fed as RGB as in training; nav.py feeds cv2 BGR arrays
  Ablation: --unit-px 128 256 --channels RGB BGR evaluates every combination on the same observations;
  non-default combinations get a mode-label suffix such as oracle[256px,BGR]. Block geometry and the
  Case labels always use 128 px; only the conversion of the model output and the input order change.

Modes = what picks the block at step t > 0 (every mode starts from the true start position):
  oracle            true position                                        Test 2
  closed-loop       previous raw prediction                              Test 3 baseline
  closed-loop-odom  previous prediction + true displacement since then   upstream-compatible:
                    nav.py selects with cur_point_pred + commanded step, and its simulator moves the
                    UAV by exactly that step, i.e. perfect odometry
  closed-loop-heading  previous prediction moved uav_step (25 m) per upstream motion step along the
                    previous *predicted* heading + the commanded turn of that step (dead reckoning;
                    no true position, heading or displacement)
  gated@T           previous accepted estimate; a prediction is accepted if its max cosine
                    similarity >= T, else the previous accepted estimate is kept (diagnostic only)
  gated-heading@T   dead-reckoned prior from the previous posterior pose (as closed-loop-heading);
                    posterior = predicted position + heading if max cosine >= T, else the prior pose.
                    Start pose = known start position + upstream take-off heading (90 deg)
  dead-reckoning    gated-heading with every prediction rejected: motion propagation only (baseline;
                    the network still runs on the selected block and its output is logged as raw_*)

Run from better-uav-cvgl/:
  python ood/eval_navigation.py --self-check                                    # checks only
  python ood/eval_navigation.py --mode both --limit-routes 1 --limit-steps 20   # smoke test
  python ood/eval_navigation.py --mode all --stride 1 2 4                       # Tests 2-3
  python ood/eval_navigation.py --calibrate                    # held-out max-cosine thresholds
  python ood/eval_navigation.py --mode gated gated-heading --threshold 0.5     # exploratory gating
  python ood/eval_navigation.py --mode oracle --unit-px 128 256 --channels RGB BGR   # ablation
Outputs: <out>/<run_id>/steps.csv (one row per observation per mode), route_runs.csv, config.json
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
import numpy as np, pandas as pd
from eval_shift import label                       # test 1 Cases 1-4: label(x, y, theta) in units

TILE, BLOCK, UNIT = 256, 512, 128                 # px; 1 model unit = 128 px (32 m at 0.25 m/px)
ROUTES = [f'{c}_{t}' for c in ('34bc', '36bc', '37bc', '38bc') for t in (50, 51)]
BASE_MODES = ['oracle', 'closed-loop', 'closed-loop-odom', 'closed-loop-heading', 'dead-reckoning']
GATED = ['gated', 'gated-heading']
HEADING = ['closed-loop-heading', 'gated-heading', 'dead-reckoning']   # prior dead-reckoned from heading + turns
TAKEOFF_HEADING = 90.0                            # upstream fly() take-off heading (deg CCW from east = north)


def parse_args():
    ap = argparse.ArgumentParser(description='Tests 2-3: oracle vs closed-loop block selection')
    ap.add_argument('--mode', nargs='+', default=['both'], choices=BASE_MODES + GATED + ['both', 'all'],
                    help='both = oracle + closed-loop; all = the five base modes '
                         '(+ gated and gated-heading at each --threshold)')
    ap.add_argument('--motion', default='metric', choices=['metric', 'upstream'],
                    help='fixed-route steps: metric = exactly --uav-step m in the local map frame (default); '
                         'upstream = nav.py lon/lat step, 20-25 m (diagnostic)')
    ap.add_argument('--threshold', type=float, nargs='+', default=[],
                    help='gated modes: max-cosine acceptance threshold(s); no default on purpose')
    ap.add_argument('--unit-px', type=int, nargs='+', default=[UNIT], choices=[128, 256],
                    help='ablation: map px per model output unit (128 = training labels; 256 = nav.py)')
    ap.add_argument('--channels', nargs='+', default=['RGB'], choices=['RGB', 'BGR'],
                    help='ablation: channel order fed to the model (RGB = training; BGR = nav.py)')
    ap.add_argument('--routes', nargs='+', default=['all'], help='route ids such as 34bc_50, or all')
    ap.add_argument('--stride', type=int, nargs='+', default=[1], help='use every k-th observation (1 = primary)')
    ap.add_argument('--limit-routes', type=int, default=0, help='smoke test: first N routes only')
    ap.add_argument('--limit-steps', type=int, default=0, help='smoke test: first N observations per route')
    ap.add_argument('--uav-step', type=float, default=25.0, help='upstream step length (m), run_nav.sh default')
    ap.add_argument('--th-arrive', type=float, default=20.0, help='upstream waypoint arrival radius (m)')
    ap.add_argument('--model-dir', default='external/bearinguav/Bearing_UAV/satellite_view',
                    help='best_model.pth + training_configure.json (upstream navigation uses satellite_view)')
    ap.add_argument('--bearing', default='external/bearinguav', help='Bearing-UAV code dir')
    ap.add_argument('--maps', default='', help='dir with the city_rsi images (default: upstream config path)')
    ap.add_argument('--out', default='outputs/navigation')
    ap.add_argument('--run-id', default='', help='default: timestamp')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto', help="'auto', 'cpu', or a CUDA index such as 0")
    ap.add_argument('--self-check', action='store_true', help='run geometry/feedback checks and exit')
    ap.add_argument('--calibrate', action='store_true', help='max-cosine thresholds from held-out val data')
    ap.add_argument('--calib-dset', default='data/Bearing_UAV_90K/c4m_254k_96bc_b15_s100',
                    help='satellite-view training set; its seed-42 validation split is used')
    ap.add_argument('--calib-limit', type=int, default=0, help='use only the first N validation samples')
    return ap.parse_args()


# ---------------------------------------------------------------- upstream code
def upstream(args):
    """Import the upstream modules. They resolve their own data paths relative to the submodule."""
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''   # upstream loader takes cuda whenever it is available
    sys.path.insert(0, os.path.abspath(args.bearing))
    from types import SimpleNamespace
    from config import base_info
    from naver.runners import nav, visnav
    from cvphr.utils import utils
    from cvphr.models.posaglreg import models
    return SimpleNamespace(base=base_info, nav=nav, visnav=visnav, utils=utils, models=models)


def device_id(args):
    return int(args.device) if args.device not in ('auto', 'cpu') else 0


def need(path, what, hint):
    if not os.path.exists(path):
        raise SystemExit(f'missing {what}: {path}\n  {hint}')


def load_model_files(args):
    need(os.path.join(args.model_dir, 'best_model.pth'), 'checkpoint',
         'download the Bearing-UAV weights and link them as in README.md (step 2)')
    need(os.path.join(args.model_dir, 'training_configure.json'), 'model config', 'it ships with the weights')


class Route:
    """One route on one city map: upstream UAVNavigation (built as nav.py main_nav_test does),
    the RGB map, and pixel <-> lon/lat <-> map-meter conversions."""

    def __init__(self, U, args, route, out_dir):
        rsi = route.split('_')[0]
        self.id, self.city = route, rsi
        img = os.path.join(args.maps or U.base.rsi_dir_city8_25pp_4096bc, U.base.id_image_map[rsi])
        wpf = os.path.join(args.bearing, 'loc2traj', 'traj_wps_gcs', f'wps{route}.json')
        hint = 'download Bearing-UAV-90K (city_rsi/) and link it as in README.md (step 2)'
        need(img, 'navigation map', hint); need(os.path.splitext(img)[0] + '.json', 'map metadata', hint)
        need(wpf, 'waypoint file', 'released routes live in external/bearinguav/loc2traj/traj_wps_gcs')
        load_model_files(args)
        J = U.base.rsijson2info(os.path.splitext(img)[0] + '.json')
        if J['lngm_per_pixel'] != J['latm_per_pixel']:
            raise SystemExit(f'{img}: pixels are not square ({J["lngm_per_pixel"]} vs {J["latm_per_pixel"]} m)')
        self.gsd, self.W, self.H = J['latm_per_pixel'], J['width_pixel'], J['height_pixel']
        wps = json.load(open(wpf))
        self.waypoints = [wps[str(i)]['lnglat'] for i in range(len(wps))]
        self.wp_xy = [wps[str(i)]['xy'] for i in range(len(wps))]
        blocks = U.base.generate_grid_blocks(self.W, self.H, J['lng'], J['lat'], J['lng_per_pixel'],
                                             J['lat_per_pixel'], n_block=15)      # as main_nav_test
        mc, mk = U.models.load_config_and_model(args.model_dir)
        os.makedirs(os.path.join(out_dir, 'upstream', route), exist_ok=True)   # nav writes nav_base_info.json
        self.nav = U.nav.UAVNavigation(
            start_point=self.waypoints[0], end_point=self.waypoints[-1], waypoints=self.waypoints,
            block_cnt_point_dict=blocks, uav_2d3d='2d', uav_step=args.uav_step,
            max_steps=int(U.base.MAX_DISTANCE / args.uav_step), output_dir=os.path.join(out_dir, 'upstream', route),
            th_arrive=args.th_arrive, rs_traj_id=route, rs_image_dir=img, rsi_type='254k',
            device_id=device_id(args), posreg_model_dir=os.path.join(args.model_dir, 'best_model.pth'),
            model_class=mc, model_kwargs=mk)
        import cv2
        self.img = cv2.cvtColor(U.utils.uniform_rsi_image(cv2.imread(img)), cv2.COLOR_BGR2RGB)
        self.map_path = img

    # nav.lnglat2xy without the int() and clipping; inverse of nav.xy2lnglat without clipping
    def ll2px(self, ll):
        n = self.nav
        return ((ll[0] - n.rsi_cnt_lng) / n.lng_per_pixel + n.width / 2,
                (n.rsi_cnt_lat - ll[1]) / n.lat_per_pixel + n.height / 2)

    def px2ll(self, p):
        n = self.nav
        return ((p[0] - n.width / 2) * n.lng_per_pixel + n.rsi_cnt_lng,
                n.rsi_cnt_lat - (p[1] - n.height / 2) * n.lat_per_pixel)

    def m(self, p):
        """Map pixels (x right, y down) -> map meters (x east, y north, origin = SW image corner)."""
        return p[0] * self.gsd, (self.H - p[1]) * self.gsd


# ---------------------------------------------------------------- fixed ground-truth route
def build_route(U, R, uav_step, motion='metric'):
    """nav.py fly() with a perfect localizer (pred = real = nominal). Returns one dict per observation
    and the reason the upstream loop stopped. motion: see the module docstring."""
    nav, wp = R.nav, R.waypoints
    cur, head, wi, frames, dist, prev = tuple(wp[0]), TAKEOFF_HEADING, 0, [], 0.0, None
    term = 'completed'
    while wi < len(wp) - 1:
        if len(frames) >= nav.max_steps:
            term = 'max-steps'; break
        ix, iy = nav.lnglat2xy(cur)                               # crop centre, as nav.get_patches
        if iy - TILE // 2 < 0 or iy + TILE // 2 > R.H or ix - TILE // 2 < 0 or ix + TILE // 2 > R.W:
            term = 'out-of-map'; break                            # nav.get_patches flag_out_of_map
        px, py = R.ll2px(cur)
        if prev is not None:
            dist += math.hypot(px - prev[0], py - prev[1]) * R.gsd
        frames.append(dict(frame=len(frames), px=px, py=py, ix=ix, iy=iy, heading=head, wp=wi + 1, dist=dist))
        tgt = wp[wi + 1]
        ref_llcs, _ = nav.calculate_ref_direct_angle(cur, tgt)   # nav.py step 3: heading toward waypoint
        h = U.utils.vector2angle(*U.utils.convert_llcs_to_ccs_vector(ref_llcs, cur[1]))
        if motion == 'metric':                                     # step 4: move exactly uav_step m along h
            s = uav_step / R.gsd
            nxt = R.px2ll((px + s * math.cos(math.radians(h)), py - s * math.sin(math.radians(h))))
        else:                                                      # upstream lon/lat step (20-25 m)
            step = U.utils.calculate_lon_lat_step_underllcs(cur, ref_llcs, uav_step)
            nxt = (cur[0] + step[0], cur[1] + step[1])
        _, reached = nav.calculate_distance(cur, tgt)              # step 5: arrival (before moving)
        prev, cur, head = (px, py), nxt, (h + 360 if h < 0 else h)
        if reached:
            wi += 1
    return frames, term


def observation(U, R, f):
    return np.ascontiguousarray(U.visnav.crop_target_patch(f['ix'], f['iy'], f['heading'], R.img))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def evaluated(frames, stride):
    """Every stride-th observation. Each carries `turns`: for every upstream motion step since the
    previous evaluated observation, the commanded heading change relative to that observation's
    commanded heading (stride 1: one turn). Relative control inputs only, used by the heading modes."""
    F = frames[::stride]
    return [dict(f, turns=[wrap180(frames[i]['heading'] - F[t - 1]['heading'])
                           for i in range(F[t - 1]['frame'] + 1, f['frame'] + 1)] if t else [])
            for t, f in enumerate(F)]


def propagate(p, h, turns, step_px):
    """Dead reckoning in map px (x right, y down): from position p with heading h (deg CCW from east),
    one step_px move per commanded step, along h + that step's commanded turn. Returns the prior
    position and heading."""
    a = [math.radians(h + r) for r in turns]
    return (p[0] + step_px * sum(map(math.cos, a)), p[1] - step_px * sum(map(math.sin, a))), (h + turns[-1]) % 360


# ---------------------------------------------------------------- policy + model
def selection(mode, t, f, f_prev, prev_pred, prev_est, prior=None):
    """Block-selection position (map px) at step t. After t = 0 only the oracle sees the truth."""
    if t == 0 or mode == 'oracle':
        return f['px'], f['py']                                   # t = 0: known start, all modes
    if mode == 'closed-loop':
        return prev_pred
    if mode == 'closed-loop-odom':                                # + true displacement (upstream step)
        return prev_pred[0] + f['px'] - f_prev['px'], prev_pred[1] + f['py'] - f_prev['py']
    if mode in HEADING:                                           # dead-reckoned prior (propagate)
        return prior
    return prev_est                                               # gated: last accepted estimate


def tiles_of(R, bx, by):
    """The four 256-px tiles of block (bx, by) in model order p1..p4 = TL, TR, BL, BR (nav.get_patches)."""
    b = R.img[by * TILE:by * TILE + BLOCK, bx * TILE:bx * TILE + BLOCK]
    return [b[:TILE, :TILE], b[:TILE, TILE:], b[TILE:, :TILE], b[TILE:, TILE:]]


class Model:
    """Upstream inference plus a forward hook on the pre-softmax tile similarities (as in test 1).
    The hook keeps only the latest output, on the CPU, and is removed by close()."""

    def __init__(self, nav):
        self.nav, self.sim, self.calls = nav, None, 0
        self.handle = nav.model.sim_pos_prior.cos.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.sim = output.detach().float().cpu().numpy(); self.calls += 1

    def __call__(self, tiles, obs, bgr=False):
        if bgr:                                                        # ablation: nav.py feeds cv2 BGR
            tiles, obs = [np.ascontiguousarray(x[..., ::-1]) for x in tiles], np.ascontiguousarray(obs[..., ::-1])
        self.sim, c0, t0 = None, self.calls, time.perf_counter()
        pos, d = self.nav.position_angle_regression_(tiles + [obs])   # ToTensor+Normalize, no_grad
        ms = (time.perf_counter() - t0) * 1e3                          # .cpu() inside synchronizes
        if self.calls != c0 + 1 or self.sim is None or self.sim.shape != (1, 4):
            raise RuntimeError('similarity hook did not capture exactly this inference')
        return np.asarray(pos, float), np.asarray(d, float), self.sim[0].astype(float), ms

    def close(self):
        self.handle.remove()


def heading_err(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def impl_tag(unit, channels):
    """Mode-label suffix of an ablation variant; empty for the training-consistent default."""
    return '' if (unit, channels) == (UNIT, 'RGB') else f'[{unit}px,{channels}]'


def run_mode(U, R, model, mode, thr, F, obs, base, unit=UNIT, channels='RGB', uav_step=25.0):
    """One pass over the fixed observations F with one block-selection policy. mode = CSV label
    (policy[@threshold][ablation suffix]); unit/channels = output conversion and input order."""
    rows, prev_pred, prev_est, term = [], None, None, 'completed'
    pol = mode.split('[')[0].split('@')[0]
    gated, dr = pol in GATED or pol == 'dead-reckoning', pol in HEADING
    if pol == 'dead-reckoning':                                   # = gated-heading rejecting every prediction
        thr = math.inf
    prev_ph = prev_eh = None                                      # previous predicted / posterior heading
    for t, f in enumerate(F):
        prior, prior_h, src = None, np.nan, None
        if dr:                                                    # prior pose: known start, then dead reckoning
            if t == 0:
                prior, prior_h = (f['px'], f['py']), TAKEOFF_HEADING
            else:
                src, src_h = (prev_pred, prev_ph) if pol == 'closed-loop-heading' else (prev_est, prev_eh)
                prior, prior_h = propagate(src, src_h, f['turns'], uav_step / R.gsd)
        sel = selection(pol, t, f, F[t - 1] if t else None, prev_pred, prev_est, prior)
        if not np.all(np.isfinite(sel)):
            term = f'non-finite estimate at step {t}'; break
        _, (bx, by) = R.nav.get_nearest_block(R.px2ll(sel))      # upstream nearest-block selection
        cx, cy = (bx + 1) * TILE, (by + 1) * TILE                 # block centre (map px)
        pos, d, sim, ms = model(tiles_of(R, bx, by), obs[t], bgr=channels == 'BGR')
        pred = (cx + pos[0] * unit, cy + pos[1] * unit)
        ph = U.utils.vector2angle(d[0], d[1])
        if t == 0:
            prev_est = (f['px'], f['py'])                         # gated fallback = known start
        acc = bool(sim.max() >= thr) if gated else True
        if dr:                                                    # posterior pose: prediction or prior
            est, est_h = ((pred, ph) if acc else (prior, prior_h))
        else:
            est, est_h = (pred if acc else prev_est), np.nan
        xu, yu = (f['px'] - cx) / UNIT, (f['py'] - cy) / UNIT    # true position in block units, y down
        case, inside, ov, dist_out = label(xu, yu, f['heading'])
        p = np.exp(sim - sim.max()); p /= p.sum()                 # the model's own softmax (T = 1)
        s = np.sort(sim)
        gt, pm, em, sm, bm = R.m((f['px'], f['py'])), R.m(pred), R.m(est), R.m(sel), R.m((cx, cy))
        err, raw = math.dist(em, gt), math.dist(pm, gt)
        dd = (np.nan,) * 4                                        # estimated displacement (heading modes, t > 0)
        if src is not None:
            a, b, g0 = R.m(src), R.m(prior), R.m((F[t - 1]['px'], F[t - 1]['py']))
            dd = (b[0] - a[0], b[1] - a[1], math.dist(a, b),
                  math.dist((b[0] - a[0], b[1] - a[1]), (gt[0] - g0[0], gt[1] - g0[1])))
        rows.append(dict(
            base, mode=mode, threshold=thr if gated else np.nan, step=t, frame=f['frame'],
            waypoint_index=f['wp'], time_s=np.nan, distance_traveled_m=f['dist'],
            step_displacement_m=math.hypot(f['px'] - F[t - 1]['px'], f['py'] - F[t - 1]['py']) * R.gsd if t else 0.0,
            gt_x_m=gt[0], gt_y_m=gt[1], gt_heading_deg=f['heading'],
            selection_x_m=sm[0], selection_y_m=sm[1],
            selection_outside_map=not (0 <= sel[0] < R.W and 0 <= sel[1] < R.H),
            block_x=bx, block_y=by, block_origin_x=bx * TILE, block_origin_y=by * TILE,
            block_center_x_m=bm[0], block_center_y_m=bm[1], pred_x_norm=pos[0], pred_y_norm=pos[1],
            pred_x_m=pm[0], pred_y_m=pm[1], pred_heading_deg=ph, estimate_x_m=em[0], estimate_y_m=em[1],
            raw_position_error_m=raw, position_error_m=err, heading_error_deg=heading_err(ph, f['heading']),
            true_x_units=xu, true_y_units=yu, block_case=case, inside_block=inside, overlap_ratio=ov,
            distance_from_block_center_m=math.hypot(xu, yu) * UNIT * R.gsd, distance_outside_block_m=dist_out,
            sim1=sim[0], sim2=sim[1], sim3=sim[2], sim4=sim[3], max_cosine_similarity=s[-1],
            max_softmax_probability=p.max(), similarity_spread=s[-1] - s[0], top1_top2_gap=s[-1] - s[-2],
            accepted=acc, severe_error_32m=err > 32, severe_error_64m=err > 64, inference_time_ms=ms,
            obs_id=hashlib.md5(obs[t].tobytes()).hexdigest()[:12],
            unit_px=unit, channel_order=channels, commanded_turn_deg=f['turns'][-1] if t else np.nan,
            prior_position_error_m=math.dist(sm, gt), prior_heading_deg=prior_h,
            prior_heading_error_deg=heading_err(prior_h, f['heading']), estimate_heading_deg=est_h,
            estimate_heading_error_deg=heading_err(est_h, f['heading']), est_displacement_x_m=dd[0],
            est_displacement_y_m=dd[1], est_displacement_m=dd[2], est_displacement_error_m=dd[3]))
        prev_pred, prev_est, prev_ph, prev_eh = pred, est, ph, est_h
    return rows, term


# ---------------------------------------------------------------- bookkeeping
def git_rev(path):
    try:
        rev = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        return rev + ('-dirty' if dirty else '')
    except OSError:
        return None


def expand_modes(args):
    modes = []
    for m in args.mode:
        modes += {'both': ['oracle', 'closed-loop'], 'all': BASE_MODES}.get(m, [] if m in GATED else [m])
    gated = [g for g in GATED if g in args.mode or ('all' in args.mode and args.threshold)]
    if gated:
        if not args.threshold:
            raise SystemExit('gated modes need --threshold (held-out values: python ood/eval_navigation.py --calibrate)')
        modes += [f'{g}@{t:g}' for g in gated for t in args.threshold]
    elif args.threshold:
        raise SystemExit('--threshold only applies to gated modes: add --mode gated / gated-heading (or all)')
    return list(dict.fromkeys(modes))


def select_routes(args):
    routes = ROUTES if args.routes == ['all'] else args.routes
    bad = [r for r in routes if r not in ROUTES]
    if bad:
        raise SystemExit(f'unknown route(s) {bad}; choose from {ROUTES}')
    return routes[:args.limit_routes or None]


def seed_all(seed):
    import random, torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------- main experiment
def main():
    args = parse_args()
    U = upstream(args)
    seed_all(args.seed)
    if args.calibrate:
        return calibrate(U, args)
    if args.self_check:
        return self_check(U, args)
    modes, routes = expand_modes(args), select_routes(args)
    impls = list(dict.fromkeys((u, c) for u in args.unit_px for c in args.channels))
    if min(args.stride) < 1:
        raise SystemExit('--stride values must be >= 1')
    load_model_files(args)
    smoke = bool(args.limit_routes or args.limit_steps)
    run_id = args.run_id or time.strftime('%Y%m%d_%H%M%S') + ('_smoke' if smoke else '')
    out_dir = os.path.join(args.out, run_id)
    os.makedirs(out_dir, exist_ok=True)
    import torch
    mcfg = json.load(open(os.path.join(args.model_dir, 'training_configure.json')))
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = dict(
        run_id=run_id, command=' '.join(sys.argv), test='Tests 2-3: oracle vs closed-loop reference-block selection',
        model_dir=args.model_dir, checkpoint=os.path.join(args.model_dir, 'best_model.pth'),
        model_type=f"Bearing-UAV {mcfg.get('model_class')}, satellite-view checkpoint (upstream navigation model)",
        model_training_dataset=mcfg.get('dataset'),
        observations='satellite crops (upstream crop_target_patch, 256 px = 64 m, rotated by heading)',
        maps=args.maps or str(U.base.rsi_dir_city8_25pp_4096bc), routes=routes, modes=modes, seed=args.seed,
        strides=args.stride, thresholds=args.threshold, uav_step_m=args.uav_step, th_arrive_m=args.th_arrive,
        route_motion=args.motion + (': exactly uav_step_m per step in the local map frame' if args.motion == 'metric'
                                    else ': nav.py lon/lat step, longitude not scaled by cos(lat) (20-25 m)'),
        limit_routes=args.limit_routes, limit_steps=args.limit_steps,
        geometry=dict(m_per_px=0.25, tile_px=TILE, block_px=BLOCK, unit_px=UNIT, unit_m=32.0, block_edge_units=2,
                      training_region_units=1, global_frame='map meters: x east, y north, origin = SW image corner',
                      block_origin='top-left map pixel of the 2x2 block (x right, y down)'),
        failure_definitions=dict(invalid_block='Cases 3-4 (true position outside the selected block)',
                                 severe_error_m=[32, 64], persistent='set in analyze_navigation.py --persist'),
        termination=['route completed', 'limit-steps', 'non-finite estimate (selection impossible)',
                     'upstream GT loop stop: out-of-map or max-steps (recorded as gt_termination)'],
        deviations_from_nav_py=['1 unit = 128 px (nav.py pred_point_from_norm uses 256 px); default, see implementations',
                                'RGB input (nav.py feeds BGR); default, see implementations',
                                'predictions do not move the UAV', 'no image files written per step'] +
                               (['exact uav_step m route steps (nav.py lon/lat step gives 20-25 m); see route_motion']
                                if args.motion == 'metric' else []),
        implementations=[dict(unit_px=u, channels=c, mode_label_suffix=impl_tag(u, c)) for u, c in impls],
        heading_modes=dict(step_m=args.uav_step, takeoff_heading_deg=TAKEOFF_HEADING,
                           prior='previous pose moved step_m per upstream motion step along heading + commanded '
                                 'turn (turns from the fixed route; no true position, heading or displacement)',
                           closed_loop_heading='previous raw prediction (position + heading)',
                           gated_heading='previous posterior; posterior = prediction if max cosine >= T else prior'),
        commits=dict(parent=git_rev(repo), bearinguav=git_rev(os.path.abspath(args.bearing))),
        torch=torch.__version__, cuda=torch.cuda.is_available() and args.device != 'cpu',
        started=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(cfg, open(os.path.join(out_dir, 'config.json'), 'w'), indent=2)
    print(f'run {run_id}: routes {routes}\n  modes {modes}  strides {args.stride}  '
          f'implementations {[f"{u}px/{c}" for u, c in impls]}')

    rows, runs, t_start = [], [], time.time()
    for route in routes:
        R = Route(U, args, route, out_dir)
        model = Model(R.nav)
        try:
            frames, gt_term = build_route(U, R, args.uav_step, args.motion)
            cache = {}
            for stride in args.stride:
                F = evaluated(frames, stride)
                n_planned = len(F)
                F = F[:args.limit_steps or None]
                for f in F:                                   # each crop generated once per route
                    if f['frame'] not in cache:
                        cache[f['frame']] = observation(U, R, f)
                obs = [cache[f['frame']] for f in F]
                base = dict(run_id=run_id, route_id=route, city=R.city, seed=args.seed, stride=stride)
                for (unit, ch), mode in [(i, m) for i in impls for m in modes]:
                    thr = float(mode.split('@')[1]) if '@' in mode else None
                    lab = mode + impl_tag(unit, ch)
                    r, term = run_mode(U, R, model, lab, thr, F, obs, base, unit, ch, args.uav_step)
                    if term == 'completed' and len(F) < n_planned:
                        term = 'limit-steps'
                    rows += r
                    runs.append(dict(route_id=route, city=R.city, stride=stride, mode=lab,
                                     n_waypoints=len(R.waypoints), route_length_m=frames[-1]['dist'],
                                     n_frames_full=len(frames), n_planned=n_planned, n_evaluated=len(r),
                                     termination=term, gt_termination=gt_term))
                    e = np.array([x['position_error_m'] for x in r])
                    print(f'  {route} stride {stride} {lab:>24}: {len(r):3d}/{n_planned} obs  '
                          f'mean err {e.mean():7.2f} m  final {e[-1]:7.2f} m  '
                          f'invalid {np.mean([x["block_case"] >= 3 for x in r]):.2f}  [{term}]', flush=True)
        finally:
            model.close()
            del R, model
    steps = pd.DataFrame(rows)
    steps.to_csv(os.path.join(out_dir, 'steps.csv'), index=False)
    pd.DataFrame(runs).to_csv(os.path.join(out_dir, 'route_runs.csv'), index=False)
    cfg.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t_start, 1), n_rows=len(steps))
    json.dump(cfg, open(os.path.join(out_dir, 'config.json'), 'w'), indent=2)
    print(f'\nsaved {len(steps)} rows: {out_dir}/steps.csv  (+ route_runs.csv, config.json)')
    print(f'analysis: python ood/analyze_navigation.py --csv {out_dir}/steps.csv')


# ---------------------------------------------------------------- held-out threshold calibration
def calibrate(U, args):
    """Max-cosine thresholds from the validation split (85/5/10, torch seed 42, as upstream
    par_dataloader) of the satellite-view training set. Every sample there is a valid block with the
    UAV in the training region, so threshold(TPR q) = the (1 - q) quantile of max cosine: a gate at it
    accepts a fraction q of valid predictions. Not tuned on any navigation route."""
    import torch
    from torch.utils.data import DataLoader, Subset, random_split
    csv = os.path.join(args.calib_dset, 'metadata', 'metadata.csv')
    need(csv, 'calibration metadata', 'the satellite-view training set ships with Bearing-UAV-90K')
    load_model_files(args)
    ds = U.models.RSBlockDatasetPA_v3q(csv, is_train=False)          # upstream test-time loading (RGB)
    root = os.path.dirname(os.path.dirname(os.path.abspath(args.calib_dset)))   # csv paths: ./Bearing_UAV_90K/..
    for c in ds.tile_patch_cols + [ds.uav_col]:
        ds.df[c] = [os.path.join(root, p[2:]) for p in ds.df[c]]
    n = len(ds); tr, va = int(0.85 * n), int(0.05 * n)
    _, val, _ = random_split(range(n), [tr, va, n - tr - va], generator=torch.Generator().manual_seed(42))
    idx = list(val.indices)[:args.calib_limit or None]
    mc, mk = U.models.load_config_and_model(args.model_dir)
    base = U.nav.PHR_MODEL_LOADING_BASE(device_id=device_id(args), model_class=mc, model_kwargs=mk,
                                        posreg_model_dir=os.path.join(args.model_dir, 'best_model.pth'))
    model, dev, sims, errs = base.model, base.device, [], []
    h = model.sim_pos_prior.cos.register_forward_hook(lambda m, i, o: sims.append(o.detach().float().cpu().numpy()))
    try:
        with torch.no_grad():
            for b in DataLoader(Subset(ds, idx), batch_size=32, num_workers=4):
                pos, _ = model(b['patches'].to(dev))
                errs.append(np.hypot(*(pos.cpu().numpy() - b['coords'].numpy()).T) * 32.0)
    finally:
        h.remove()
    mx, errs = np.concatenate(sims).max(1), np.concatenate(errs)
    out = dict(source=csv, split='validation (85/5/10, torch seed 42)', n=len(mx), model_dir=args.model_dir,
               val_mean_position_error_m=float(errs.mean()), max_cos_mean=float(mx.mean()),
               thresholds={f'tpr{int(q * 100)}': float(np.quantile(mx, 1 - q)) for q in (0.80, 0.90, 0.95, 0.99)})
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'calibration.json')
    json.dump(out, open(path, 'w'), indent=2)
    print(json.dumps(out, indent=2)); print(f'saved {path}')


# ---------------------------------------------------------------- self-check
def self_check(U, args):
    """Geometry, initialization, oracle-independence, feedback and observation-consistency checks."""
    import tempfile
    fails = []

    def check(name, ok, detail=''):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'   {detail}' if detail else ''))
        if not ok:
            fails.append(name)

    route = select_routes(args)[0]
    R = Route(U, args, route, tempfile.mkdtemp())
    nav = R.nav
    print(f'self-check on route {route}')
    # coordinates
    d = max(math.dist(R.ll2px(ll), xy) for ll, xy in zip(R.waypoints, R.wp_xy))
    check('waypoint lon/lat -> map px matches the route file xy', d < 1.0, f'max {d:.3f} px')
    p = (1234.5, 678.25)
    check('px -> lon/lat -> px round trip', math.dist(R.ll2px(R.px2ll(p)), p) < 1e-6)
    a, b = (1000.0, 3000.0), (1400.0, 2700.0)
    hv, _ = nav.calculate_distance(R.px2ll(a), R.px2ll(b))
    check('map-meter distance matches upstream haversine', abs(math.dist(R.m(a), R.m(b)) - hv) / hv < 0.01,
          f'{math.dist(R.m(a), R.m(b)):.2f} m vs {hv:.2f} m')
    check('map meters: north is +y', R.m((0, 0))[1] > R.m((0, 100))[1])
    blocks = list(nav.block_cnt_point_dict.values())
    check('block centre = ((bx+1)*256, (by+1)*256) px for all 225 blocks',
          all(blk['xy'] == [(blk['block_id'][0] + 1) * TILE, (blk['block_id'][1] + 1) * TILE] for blk in blocks))
    check('heading error wraps (359 vs 1 = 2, 90 vs 270 = 180)',
          heading_err(359, 1) == 2 and heading_err(1, 359) == 2 and heading_err(90, 270) == 180)
    check('case labels (centre=1, 1.5 units=2, 2.5 units=3, 5 units=4)',
          [label(0, 0, 0)[0], label(1.5, 0, 0)[0], label(2.5, 0, 0)[0], label(5, 0, 0)[0]] == [1, 2, 3, 4])
    # map boundary behaviour of the upstream nearest-block selector
    sel = {q: nav.get_nearest_block(R.px2ll(q))[1] for q in [(-900, -900), (5000, 5000), (100, 4000), (2048, 2048)]}
    check('selection far outside the map returns the nearest edge block (no failure)',
          sel[(-900, -900)] == [0, 0] and sel[(5000, 5000)] == [14, 14] and sel[(100, 4000)] == [0, 14], str(sel))
    check('every selectable block lies inside the image',
          all(blk['block_id'][i] >= 0 and blk['block_id'][i] * TILE + BLOCK <= (R.W, R.H)[i] for blk in blocks for i in (0, 1)))
    # route + oracle geometry
    metric = args.motion == 'metric'
    frames, gt_term = build_route(U, R, args.uav_step, args.motion)
    steps = np.diff([f['dist'] for f in frames])
    check(f'fixed route built by the upstream loop ({args.motion} motion' +
          (f': every step exactly {args.uav_step:g} m)' if metric else ')'),
          len(frames) > 2 and (not metric or np.abs(steps - args.uav_step).max() < 1e-3),
          f'{len(frames)} obs, stop={gt_term}, step {steps.min():.3f}-{steps.max():.3f} m')
    cases = [label((f['px'] - (b[0] + 1) * TILE) / UNIT, (f['py'] - (b[1] + 1) * TILE) / UNIT, f['heading'])[0]
             for f in frames for b in [nav.get_nearest_block(R.px2ll((f['px'], f['py'])))[1]]]
    check('oracle selection gives Case 1 at every observation', set(cases) == {1}, f'cases {sorted(set(cases))}')
    # feedback: the selection rule itself
    f0, f1 = frames[0], frames[1]
    pa, pb = (f1['px'] + 300.0, f1['py'] - 200.0), (f1['px'] - 250.0, f1['py'] + 400.0)
    check('oracle selection ignores the previous estimate',
          selection('oracle', 1, f1, f0, pa, pa) == selection('oracle', 1, f1, f0, pb, pb) == (f1['px'], f1['py']))
    check('closed-loop selection follows the previous prediction',
          selection('closed-loop', 1, f1, f0, pa, None) == pa and selection('closed-loop', 1, f1, f0, pb, None) == pb)
    so = selection('closed-loop-odom', 1, f1, f0, pa, None)
    check('closed-loop-odom selection = previous prediction + true step',
          math.dist(so, (pa[0] + f1['px'] - f0['px'], pa[1] + f1['py'] - f0['py'])) < 1e-9)
    check('gated selection follows the last accepted estimate', selection('gated', 1, f1, f0, pa, pb) == pb)
    # dead reckoning: true heading + commanded turns must move along the true steps; with upstream motion
    # the step length differs (true step 20-25 m, propagation uses the nominal uav_step), with metric none
    excess, herr, res = 0.0, 0.0, []
    for s in (1, 2, 4):
        Fe = evaluated(frames, s)
        for a, b in zip(Fe, Fe[1:]):
            q, qh = propagate((a['px'], a['py']), a['heading'], b['turns'], args.uav_step / R.gsd)
            r = R.gsd * math.dist(q, (b['px'], b['py']))
            short = sum(args.uav_step - frames[i]['dist'] + frames[i - 1]['dist']
                        for i in range(a['frame'] + 1, b['frame'] + 1))      # sum of (nominal - true) step lengths
            excess, herr = max(excess, r - short), max(herr, heading_err(qh, b['heading']))
            res += [r] if s == 1 else []
    check('dead reckoning with the true heading + commanded turns follows the route (strides 1, 2, 4)'
          + (', exactly (metric motion)' if metric else ''),
          excess < 0.01 and herr < 1e-6 and (not metric or max(res) < 1e-3),
          f'direction excess {excess:.4f} m, heading {herr:.1e} deg; stride-1 '
          f'residual (nominal {args.uav_step:g} m vs true step) {np.mean(res):.2e} m mean, {np.max(res):.2e} m max')
    # end to end on a short prefix
    F = evaluated(frames, 1)[:min(len(frames), args.limit_steps or 12)]
    obs = [observation(U, R, f) for f in F]
    model = Model(nav)
    try:
        runs = {m: run_mode(U, R, model, m, float(m.split('@')[1]) if '@' in m else None, F, obs, {},
                            uav_step=args.uav_step)[0]       # threshold 2 > any cosine: rejects all; -2 accepts all
                for m in BASE_MODES + ['gated@2', 'gated-heading@2', 'gated-heading@-2']}
        abl = {(u, c): run_mode(U, R, model, 'oracle' + impl_tag(u, c), None, F, obs, {}, u, c)[0]
               for u, c in [(256, 'RGB'), (256, 'BGR')]}
        # diagnostic (no pass/fail): oracle blocks under nav.py's conventions vs the ones used here
        res = {}
        for t, f in enumerate(F):
            _, (bx, by) = nav.get_nearest_block(R.px2ll((f['px'], f['py'])))
            for order in ('RGB', 'BGR'):
                flip = (lambda x: np.ascontiguousarray(x[..., ::-1])) if order == 'BGR' else (lambda x: x)
                pos, d, _, _ = model([flip(x) for x in tiles_of(R, bx, by)], flip(obs[t]))
                res.setdefault((order, 'heading'), []).append(heading_err(U.utils.vector2angle(d[0], d[1]), f['heading']))
                for u in (UNIT, 2 * UNIT):
                    res.setdefault((order, u), []).append(R.gsd * math.dist(
                        ((bx + 1) * TILE + pos[0] * u, (by + 1) * TILE + pos[1] * u), (f['px'], f['py'])))
    finally:
        model.close()
    r0 = [runs[m][0] for m in BASE_MODES]
    check('identical step-0 block and prediction in all modes',
          len({(r['block_x'], r['block_y']) for r in r0}) == 1
          and max(abs(r['pred_x_m'] - r0[0]['pred_x_m']) + abs(r['pred_y_m'] - r0[0]['pred_y_m']) for r in r0) < 1e-3)
    same = all(runs[m][t][k] == runs['oracle'][t][k] for m in runs for t in range(len(F))
               for k in ('obs_id', 'gt_x_m', 'gt_y_m', 'gt_heading_deg'))
    check('identical observations / ground truth / heading at every step in all modes', same)
    cl = runs['closed-loop']
    check('closed-loop step t>0 selected from the step t-1 prediction',
          all(abs(cl[t]['selection_x_m'] - cl[t - 1]['pred_x_m']) < 1e-6 for t in range(1, len(F))))
    g = runs['gated@2']
    check('gated rejecting everything keeps the start position', all(not r['accepted'] for r in g)
          and all(math.dist((r['estimate_x_m'], r['estimate_y_m']), (g[0]['gt_x_m'], g[0]['gt_y_m'])) < 1e-9 for r in g))
    ch = runs['closed-loop-heading']                          # independent formula, map meters (north up)
    dr = [(ch[t - 1]['pred_x_m'] + args.uav_step * math.cos(math.radians(ch[t - 1]['pred_heading_deg'] + F[t]['turns'][0])),
           ch[t - 1]['pred_y_m'] + args.uav_step * math.sin(math.radians(ch[t - 1]['pred_heading_deg'] + F[t]['turns'][0])))
          for t in range(1, len(F))]
    check('closed-loop-heading step t>0 selected from the t-1 prediction + uav_step along (predicted heading + turn)',
          all(math.dist((ch[t]['selection_x_m'], ch[t]['selection_y_m']), dr[t - 1]) < 1e-6 for t in range(1, len(F))))
    ga, gr, dk = runs['gated-heading@-2'], runs['gated-heading@2'], runs['dead-reckoning']
    same = lambda a, b: (a['block_x'], a['block_y'], a['estimate_x_m'], a['estimate_y_m'], a['estimate_heading_deg']) \
        == (b['block_x'], b['block_y'], b['estimate_x_m'], b['estimate_y_m'], b['estimate_heading_deg'])
    check('gated-heading accepting everything = closed-loop-heading',
          all(a['accepted'] and same(a, b) for a, b in zip(ga, ch)))
    check('dead-reckoning = gated-heading rejecting everything', all(not a['accepted'] and same(a, b) for a, b in zip(dk, gr)))
    drift = max(r['position_error_m'] for r in dk)
    check('dead-reckoning from the start pose: heading = take-off + turns = truth'
          + (', position = truth (metric motion, no noise)' if metric else ''),
          max(r['estimate_heading_error_deg'] for r in dk) < 1e-6 and (not metric or drift < 1e-3),
          f'max position drift over {len(F)} obs: {drift:.2e} m' + ('' if metric else ' (step-length bias only)'))
    o, a2, b2 = runs['oracle'], abl[(256, 'RGB')], abl[(256, 'BGR')]
    check('ablation: 256 px doubles the offset of the same raw output; BGR changes the output, not the observation',
          all(abs(a['pred_x_norm'] - b['pred_x_norm']) + abs(a['pred_y_norm'] - b['pred_y_norm']) < 1e-5
              and abs(a['pred_x_m'] - a['block_center_x_m'] - 2 * (b['pred_x_m'] - b['block_center_x_m'])) < 1e-3
              and abs(a['pred_y_m'] - a['block_center_y_m'] - 2 * (b['pred_y_m'] - b['block_center_y_m'])) < 1e-3
              for a, b in zip(a2, o))
          and any(abs(a['pred_x_norm'] - b['pred_x_norm']) > 1e-3 for a, b in zip(b2, a2))
          and all(a['obs_id'] == b['obs_id'] and a['block_x'] == b['block_x'] for a, b in zip(b2, o)))
    print(f'      diagnostic, oracle blocks, first {len(F)} observations of {route} (mean position / heading error):')
    for order in ('RGB', 'BGR'):
        print(f'        {order} input: {np.mean(res[(order, UNIT)]):6.2f} m with 1 unit = 128 px, '
              f'{np.mean(res[(order, 2 * UNIT)]):6.2f} m with 256 px; heading {np.mean(res[(order, "heading")]):5.2f} deg'
              + ('   <- used here' if order == 'RGB' else '   <- nav.py feeds BGR and converts with 256 px'))
    # the 128-px unit and crop convention, against the satellite-view training patches
    csv = os.path.join(args.calib_dset, 'metadata', 'metadata.csv')
    if os.path.exists(csv):
        import cv2
        df = pd.read_csv(csv).sample(20, random_state=0)
        root = os.path.dirname(os.path.dirname(os.path.abspath(args.calib_dset)))
        imgs, diff = {}, {128: [], 256: []}
        for _, r in df.iterrows():
            city = r.target_path.split('/')[3].split('_')[2]
            if city not in imgs:                              # BGR on both sides of the comparison
                imgs[city] = U.utils.uniform_rsi_image(cv2.imread(
                    os.path.join(args.maps or U.base.rsi_dir_city8_25pp_4096bc, U.base.id_image_map[city])))
            img = imgs[city]
            tgt = cv2.imread(os.path.join(root, r.target_path[2:])).astype(np.float32)
            for u in diff:
                c = U.visnav.crop_target_patch((r.block_x + 1) * TILE + r.x_norm * u, (r.block_y + 1) * TILE + r.y_norm * u,
                                               r.theta, img).astype(np.float32)
                if c.shape == tgt.shape:                      # crops cut by the map edge are skipped
                    diff[u].append(np.abs(c - tgt).mean())
        check('training target patches are reproduced with 1 unit = 128 px, not 256 px',
              len(diff[128]) >= 10 and np.mean(diff[128]) < 5 < np.mean(diff[256]),
              f'mean |diff| 128 px: {np.mean(diff[128]):.2f} (n={len(diff[128])}), '
              f'256 px: {np.mean(diff[256]):.2f} (n={len(diff[256])}) on a 0-255 scale')
    else:
        print(f'  [SKIP] unit check against training patches ({csv} not found)')
    print(f"\nself-check: {'all passed' if not fails else f'{len(fails)} FAILED: {fails}'}")
    if fails:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
