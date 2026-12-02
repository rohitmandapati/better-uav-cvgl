"""Test 4 analysis: destination reaching, false arrivals, terminal and localization error, reference-block
validity, observation counts and path length for every task x spacing x motion x mode; aggregates with
task-bootstrap intervals; paired differences to oracle-assisted localization and to the true-pose
reference; trajectory figures. CPU only; reads the saved CSVs, never the model.

Run from better-uav-cvgl/:
  python ood/analyze_goal_navigation.py                  # newest outputs/goal_navigation/*/steps.csv
  python ood/analyze_goal_navigation.py --csv outputs/goal_navigation/<run_id>/steps.csv
Outputs (default <run dir>/analysis/): summary.txt, task_metrics.csv, aggregate_metrics.csv, paired.csv,
  fig_goal_outcomes, fig_goal_terminal_distance, fig_goal_trajectories (.png + .pdf)

Definitions (map meters; r = arrival radius of the run):
  success            arrival declared from the estimate and the true position within r ('arrived')
  false arrival      arrival declared, true position farther than r
  true reach         some observed true position, or the final one, within r (declared or not)
  missed arrival     true reach without a declaration
  terminal distance  true distance to the destination where the episode ended
  terminal localization error  error of the last posterior estimate
  invalid block, severe error, persistent failure: as Tests 2-3 (analyze_navigation.seq_metrics)
Tasks, not observations, are the independent units: intervals resample whole tasks.
"""
import argparse, glob, json, math, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from analyze_shift import style, save, SERIES, INK, INK2, GRID
from analyze_navigation import seq_metrics, route_bootstrap_ci, ood_tables, log_axis, MODE_COLOR, CITY

POLICIES = ['true-pose', 'oracle', 'closed-loop', 'closed-loop-odom', 'closed-loop-heading', 'dead-reckoning']
KEY = ['task_id', 'spacing_m', 'motion', 'mode']
COND = ['spacing_m', 'motion']
TERM_ORDER = ['arrived', 'false-arrival', 'max-steps', 'out-of-map', 'other']
TERM_COLOR = dict(zip(TERM_ORDER, SERIES))        # test 1 palette, this order passes the adjacent-pair validator
TERM_LABEL = {'arrived': 'Arrived (declared, true distance <= r)', 'false-arrival': 'False arrival (declared, true > r)',
              'max-steps': 'Observation budget exhausted', 'out-of-map': 'Left the mapped area',
              'other': 'Other (smoke-test step limit, non-finite)'}
TRAJ_COLOR = dict(MODE_COLOR, **{'true-pose': INK, 'dead-reckoning': INK2})   # Tests 2-3 colours kept per mode
TRAJ_STYLE = {'true-pose': (1.0, '-'), 'dead-reckoning': (1.2, (0, (4, 2)))}
LABEL = {'true-pose': 'True pose (perfect localization; reference)', 'oracle': 'Oracle block (true position)',
         'closed-loop': 'Closed loop (previous prediction)',
         'closed-loop-odom': 'Closed loop + true displacement (exact-motion reference)',
         'closed-loop-heading': 'Closed loop + own commanded step',
         'dead-reckoning': 'Dead reckoning (commanded motion only)'}
END_MARK = {'arrived': 'o', 'false-arrival': 'X'}  # anything else: square


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='', help='steps.csv from eval_goal_navigation.py (default: newest run)')
    ap.add_argument('--out', default='', help='default: <run dir>/analysis')
    ap.add_argument('--severe', type=float, nargs='+', default=[32.0, 64.0], help='severe-error thresholds (m)')
    ap.add_argument('--persist', type=int, default=5, help='consecutive failure steps that count as persistent')
    ap.add_argument('--persist-error', type=float, default=64.0, help='error (m) that counts as a failure step')
    ap.add_argument('--min-class', type=int, default=5, help='fewest observations per class to report AUROC')
    ap.add_argument('--examples', type=int, default=1, help='example tasks per city in fig_goal_trajectories')
    return ap.parse_args()


def newest_csv():
    files = glob.glob('outputs/goal_navigation/*/steps.csv')
    if not files:
        raise SystemExit('no outputs/goal_navigation/*/steps.csv found; pass --csv')
    return max(files, key=os.path.getmtime)


def policy(m):
    return m.split('@')[0]


def mode_order(modes):
    return sorted(modes, key=lambda m: (POLICIES.index(m) if m in POLICIES else len(POLICIES),
                                        float(m.split('@')[1]) if '@' in m else 0.0))


def rate_ci(x):
    v = np.asarray(x, float)
    return (v.mean(), *route_bootstrap_ci(v)) if len(v) else (np.nan,) * 3


# ---------------------------------------------------------------- per-episode metrics
def episode_table(P, E, a, r):
    M = pd.DataFrame([dict(zip(KEY, k), **seq_metrics(g.sort_values('step'), a))
                      for k, g in P.groupby(KEY, sort=False)]).rename(columns={'n_obs': 'n_rows'})
    X = E.merge(M, on=KEY, how='left')
    X = X.merge(P.groupby(KEY).true_dist_to_goal_m.min().rename('min_obs_true_dist_m').reset_index(), on=KEY, how='left')
    X['success'] = X.termination == 'arrived'
    X['false_arrival'] = X.termination == 'false-arrival'
    X['declared'] = X.success | X.false_arrival
    X['term_group'] = X.termination.where(X.termination.isin(TERM_ORDER[:-1]), 'other')
    X['terminal_dist_m'] = np.hypot(X.final_x_m - X.goal_x_m, X.final_y_m - X.goal_y_m)
    X['min_true_dist_m'] = np.fmin(X.min_obs_true_dist_m, X.terminal_dist_m)
    X['reached_true'] = X.min_true_dist_m <= r
    X['missed_arrival'] = X.reached_true & ~X.declared
    X['path_ratio'] = X.path_length_m / X.straight_dist_m
    X['terminal_loc_err_m'] = X.final_err_m                   # error of the last posterior estimate
    X['any_invalid'] = X.n_invalid > 0
    return X


def aggregate_table(X, P, a):
    out = []
    for (sp, mo, mode), g in X.groupby(COND + ['mode'], sort=False):
        q = P[(P.spacing_m == sp) & (P.motion == mo) & (P['mode'] == mode)]
        s, slo, shi = rate_ci(g.success)
        f, flo, fhi = rate_ci(g.false_arrival)
        out.append(dict(
            spacing_m=sp, motion=mo, mode=mode, n_tasks=len(g), success_rate=s, success_ci_lo=slo, success_ci_hi=shi,
            false_arrival_rate=f, false_arrival_ci_lo=flo, false_arrival_ci_hi=fhi, declared_rate=g.declared.mean(),
            true_reach_rate=g.reached_true.mean(), missed_arrival_rate=g.missed_arrival.mean(),
            **{f'frac_{t}': (g.term_group == t).mean() for t in TERM_ORDER},
            median_terminal_dist_m=g.terminal_dist_m.median(), mean_terminal_dist_m=g.terminal_dist_m.mean(),
            p90_terminal_dist_m=g.terminal_dist_m.quantile(0.9),
            median_false_arrival_dist_m=g.terminal_dist_m[g.false_arrival].median(),
            median_terminal_loc_err_m=g.terminal_loc_err_m.median(), mean_terminal_loc_err_m=g.terminal_loc_err_m.mean(),
            mean_loc_err_pooled_m=q.position_error_m.mean(), median_loc_err_pooled_m=q.position_error_m.median(),
            mean_loc_err_task_mean_m=g.mean_err_m.mean(), mean_est_head_err_deg=q.estimate_heading_error_deg.mean(),
            **{f'frac_err_gt{t:g}m_pooled': (q.position_error_m > t).mean() for t in a.severe},
            frac_invalid_pooled=(q.block_case >= 3).mean(), frac_tasks_any_invalid=g.any_invalid.mean(),
            frac_tasks_persistent_failure=g.persistent_failure.astype(float).mean(),
            mean_n_obs=g.n_obs.mean(), median_n_obs=g.n_obs.median(), total_obs=len(q),
            mean_path_m=g.path_length_m.mean(), median_path_ratio=g.path_ratio.median(),
            median_path_ratio_success=g.path_ratio[g.success].median(),
            frac_accepted=q.accepted.astype(float).mean() if policy(mode) == 'gated-heading' else np.nan))
    return pd.DataFrame(out)


def paired_table(X):
    """Every mode against oracle-assisted localization and against the true-pose reference, on the same
    tasks. success_diff = mode - reference; intervals resample tasks."""
    out = []
    for (sp, mo), g in X.groupby(COND, sort=False):
        for ref in ('oracle', 'true-pose'):
            R = g[g['mode'] == ref].set_index('task_id')
            for mode, h in g[g['mode'] != ref].groupby('mode', sort=False):
                if R.empty:
                    continue
                H = h.set_index('task_id').join(R[['success', 'false_arrival', 'terminal_dist_m', 'n_obs', 'path_length_m']],
                                                rsuffix='_ref', how='inner')
                ds = H.success.astype(float) - H.success_ref.astype(float)
                df = H.false_arrival.astype(float) - H.false_arrival_ref.astype(float)
                both = H.success & H.success_ref
                lo, hi = route_bootstrap_ci(ds)
                flo, fhi = route_bootstrap_ci(df)
                out.append(dict(
                    spacing_m=sp, motion=mo, mode=mode, reference=ref, n_pairs=len(H), success_diff=ds.mean(),
                    success_diff_ci_lo=lo, success_diff_ci_hi=hi, n_only_mode_succeeds=int((H.success & ~H.success_ref).sum()),
                    n_only_reference_succeeds=int((~H.success & H.success_ref).sum()), false_arrival_diff=df.mean(),
                    false_arrival_diff_ci_lo=flo, false_arrival_diff_ci_hi=fhi,
                    median_terminal_dist_diff_m=(H.terminal_dist_m - H.terminal_dist_m_ref).median(),
                    n_both_succeed=int(both.sum()),
                    median_path_ratio_vs_reference_both_succeed=(H.path_length_m / H.path_length_m_ref)[both].median(),
                    median_obs_diff_both_succeed=(H.n_obs - H.n_obs_ref)[both].median()))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- consistency checks (simulator / estimator logs)
def checks(P, E, X, r):
    out = []
    add = lambda name, ok, d='': out.append((name, bool(ok), d))
    add('rows per episode match episodes.csv n_obs', (X.n_rows.fillna(0) == X.n_obs).all())
    s0 = P[P.step == 0]
    sp = s0.groupby(['task_id', 'spacing_m', 'motion']).agg(o=('obs_id', 'nunique'), b=('block_x', 'nunique'),
                                                            c=('block_y', 'nunique'), px=('pred_x_m', lambda v: v.max() - v.min()))
    add('identical step-0 observation, block and prediction across modes (known start pose)',
        ((sp.o == 1) & (sp.b == 1) & (sp.c == 1) & (sp.px < 1e-3)).all(), f'{len(sp)} task x condition groups')
    add('one step-0 observation per task across spacings and motions', (s0.groupby('task_id').obs_id.nunique() == 1).all())
    add('arrival declared iff estimated distance <= r', (P.declared_arrival == (P.est_dist_to_goal_m <= r)).all())
    last = P.sort_values('step').groupby(KEY).tail(1).set_index(KEY)
    nd =P.merge(last[['step']].rename(columns={'step': 'last'}).reset_index(), on=KEY)
    add('only the last observation of an episode can declare arrival', not (nd.declared_arrival & (nd.step < nd['last'])).any())
    L = X.set_index(KEY).join(last[['declared_arrival', 'true_dist_to_goal_m']], how='inner')
    add('termination arrived / false-arrival agree with the last observation (true distance vs r)',
        ((L.termination == 'arrived') == (L.declared_arrival & (L.true_dist_to_goal_m <= r))).all()
        and ((L.termination == 'false-arrival') == (L.declared_arrival & (L.true_dist_to_goal_m > r))).all())
    o = P[P.policy.isin(['oracle', 'true-pose'])]
    add('oracle / true-pose blocks selected from the true position',
        np.allclose(o.selection_x_m, o.gt_x_m) and np.allclose(o.selection_y_m, o.gt_y_m))
    G = P.merge(E[KEY + ['goal_x_m', 'goal_y_m']], on=KEY)
    c = G[G.cmd_bearing_deg.notna()]
    b = np.degrees(np.arctan2(c.goal_y_m - c.estimate_y_m, c.goal_x_m - c.estimate_x_m)) % 360
    add('commanded bearing = bearing from the posterior estimate to the destination',
        (np.abs((c.cmd_bearing_deg - b + 180) % 360 - 180) < 1e-6).all())
    Q = P.sort_values(KEY + ['step'])
    n = Q.groupby(KEY).shift(-1)
    m = n.gt_x_m.notna()
    hn = (Q.gt_heading_deg + Q.cmd_turn_deg + Q.act_turn_error_deg) % 360
    Ls = Q.cmd_step_m * Q.act_step_scale
    ok = (np.abs((hn - n.gt_heading_deg + 180) % 360 - 180)[m] < 1e-6).all() and \
         (np.hypot(Q.gt_x_m + Ls * np.cos(np.radians(hn)) - n.gt_x_m, Q.gt_y_m + Ls * np.sin(np.radians(hn)) - n.gt_y_m)[m] < 1e-6).all()
    add('true motion = commanded turn (relative to the true heading) and step x actuation error', ok)
    ex = P[P.motion == 'exact']
    add('exact motion: no actuation error', ((ex.act_turn_error_deg.fillna(0) == 0) & (ex.act_step_scale.fillna(1) == 1)).all())
    a, b = (P[(P.motion == 'exact') & (P['mode'] == mm)].set_index(['task_id', 'spacing_m', 'step'])
            for mm in ('dead-reckoning', 'true-pose'))
    if len(a) and len(b):
        j = a[['gt_x_m', 'gt_y_m']].join(b[['gt_x_m', 'gt_y_m']], rsuffix='_t', how='outer')
        add('exact motion: dead-reckoning flies the true-pose path (exact-motion reference)',
            j.notna().all().all() and (np.hypot(j.gt_x_m - j.gt_x_m_t, j.gt_y_m - j.gt_y_m_t) < 1e-6).all())
    return out


# ---------------------------------------------------------------- figures
def panel_grid(conds, h_per_panel, w=5.4):
    sps, mos = sorted({c[0] for c in conds}), [m for m in ('exact', 'noisy') if m in {c[1] for c in conds}]
    fig, axes = plt.subplots(len(mos), len(sps), figsize=(w * len(sps), h_per_panel * len(mos) + 1.0), squeeze=False)
    return fig, {(sp, mo): axes[i, j] for i, mo in enumerate(mos) for j, sp in enumerate(sps)}, axes


def fig_outcomes(A, modes, out):
    conds = list(A.groupby(COND, sort=False).groups)
    fig, ax_of, axes = panel_grid(conds, 0.34 * len(modes) + 0.9)
    for (sp, mo), ax in ax_of.items():
        g = A[(A.spacing_m == sp) & (A.motion == mo)].set_index('mode')
        for k, m in enumerate(modes):
            if m not in g.index:
                continue
            left = 0.0
            for t in TERM_ORDER:
                w = g.loc[m, f'frac_{t}']
                if w > 0:
                    ax.barh(k, w, left=left, height=0.6, color=TERM_COLOR[t], edgecolor='white', linewidth=1.5)
                    if t == 'arrived' and w >= 0.16:      # label the share only where it fits
                        ax.text(left + 0.015, k, f'{w:.0%}', color='white', va='center', ha='left', fontsize=7.5)
                left += w
            s, lo, hi = g.loc[m, ['success_rate', 'success_ci_lo', 'success_ci_hi']]
            if np.isfinite(lo):                               # just below the bar, clear of its label
                ax.errorbar(s, k + 0.4, xerr=[[s - lo], [hi - s]], color=INK, lw=1, capsize=2, capthick=1,
                            marker='|', ms=5, zorder=4)
        ax.set_yticks(range(len(modes)), modes, fontsize=8)
        ax.set_ylim(len(modes) - 0.4, -0.5); ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        n = int(g.n_tasks.max()) if len(g) else 0
        ax.set_title(f'{sp:g} m spacing, {mo} motion (n = {n} tasks)', fontsize=9, color=INK)
        ax.set_xlabel('Share of tasks'); style(ax); ax.grid(False, axis='y')
    h = [plt.Rectangle((0, 0), 1, 1, color=TERM_COLOR[t]) for t in TERM_ORDER] + \
        [plt.Line2D([], [], color=INK, lw=1, marker='|', ms=6)]
    fig.legend(h, [TERM_LABEL[t] for t in TERM_ORDER] + ['95% task-bootstrap interval of the success rate'],
               fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Episode outcome by localization mode (termination reason)', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_goal_outcomes')


def fig_terminal_distance(X, modes, r, out):
    conds = list(X.groupby(COND, sort=False).groups)
    fig, ax_of, axes = panel_grid(conds, 0.34 * len(modes) + 0.9)
    rng = np.random.default_rng(0)
    for (sp, mo), ax in ax_of.items():
        g = X[(X.spacing_m == sp) & (X.motion == mo)]
        for k, m in enumerate(modes):
            h = g[g['mode'] == m]
            if h.empty:
                continue
            y = k + rng.uniform(-0.22, 0.22, len(h))
            for t in TERM_ORDER:
                s = (h.term_group == t).to_numpy()
                if s.any():
                    ax.scatter(h.terminal_dist_m.clip(lower=0.1)[s], y[s], s=16, color=TERM_COLOR[t], alpha=0.85,
                               edgecolors='white', linewidths=0.6, zorder=3)
            ax.plot([max(h.terminal_dist_m.median(), 0.1)] * 2, [k - 0.34, k + 0.34], color=INK, lw=2, zorder=4)
        ax.axvline(r, color=INK2, lw=0.8, zorder=1)
        ax.text(r, -0.5, f' r = {r:g} m', color=INK2, fontsize=7, va='bottom', ha='left')
        ax.set_xscale('log'); log_axis(ax, 'x')
        ax.set_yticks(range(len(modes)), modes, fontsize=8); ax.set_ylim(len(modes) - 0.5, -0.8)
        ax.set_title(f'{sp:g} m spacing, {mo} motion', fontsize=9, color=INK)
        ax.set_xlabel('True distance to the destination at the end (m, log scale; < 0.1 m drawn at 0.1)', fontsize=9)
        style(ax); ax.grid(False, axis='y')
    h = [plt.Line2D([], [], ls='', marker='o', color=TERM_COLOR[t], mec='white', ms=6) for t in TERM_ORDER] + \
        [plt.Line2D([], [], color=INK, lw=2)]
    fig.legend(h, [TERM_LABEL[t] for t in TERM_ORDER] + ['Median over tasks'], fontsize=8, frameon=False,
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Terminal distance to the destination, one dot per task', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_goal_terminal_distance')


def fig_trajectories(P, X, r, map_m, n_per_city, out):
    ex = [t for _, g in X.groupby('city', sort=True) for t in sorted(g.task_id.unique())[:n_per_city]]
    conds = list(X.groupby(COND, sort=False).groups)
    conds = sorted(conds, key=lambda c: (c[1] != 'exact', c[0]))
    modes = [m for m in POLICIES if m in set(X['mode'])]
    fig, axes = plt.subplots(len(conds), len(ex), figsize=(3.2 * len(ex), 3.3 * len(conds) + 0.8), squeeze=False)
    for i, (sp, mo) in enumerate(conds):
        for j, task in enumerate(ex):
            ax = axes[i, j]
            e = X[(X.task_id == task) & (X.spacing_m == sp) & (X.motion == mo)].set_index('mode')
            if e.empty:
                ax.set_visible(False); continue
            t0 = e.iloc[0]
            px, py = [t0.start_x_m, t0.goal_x_m], [t0.start_y_m, t0.goal_y_m]
            for z, m in enumerate(modes):
                if m not in e.index:
                    continue
                g = P[(P.task_id == task) & (P.spacing_m == sp) & (P.motion == mo) & (P['mode'] == m)].sort_values('step')
                xs, ys = np.r_[g.gt_x_m, e.loc[m, 'final_x_m']], np.r_[g.gt_y_m, e.loc[m, 'final_y_m']]
                px += list(xs); py += list(ys)
                lw, ls = TRAJ_STYLE.get(m, (1.4, '-'))
                zz = 9 if m in TRAJ_STYLE else 2 + z             # thin references drawn over the coloured paths
                ax.plot(xs, ys, color=TRAJ_COLOR[m], lw=lw, ls=ls, zorder=zz, solid_capstyle='round')
                ax.plot(xs[-1], ys[-1], END_MARK.get(e.loc[m, 'termination'], 's'), color=TRAJ_COLOR[m], ms=6,
                        mec='white', mew=1, zorder=10 + z)
            c, half = ((min(px) + max(px)) / 2, (min(py) + max(py)) / 2), max(np.ptp(px), np.ptp(py)) / 2 + 40
            ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half)   # zoom to the paths
            w, hh = map_m.get(t0.city, (np.nan, np.nan))
            if np.isfinite(w):                                 # map edge, only where it falls in view
                ax.add_patch(plt.Rectangle((0, 0), w, hh, fill=False, ec=INK2, lw=0.8, ls=(0, (2, 2)), zorder=0))
            ax.add_patch(plt.Circle((t0.goal_x_m, t0.goal_y_m), r, fill=False, ec=INK2, lw=0.8, zorder=1))
            ax.plot(t0.start_x_m, t0.start_y_m, 'o', color=INK, ms=7, mec='white', mew=1.5, zorder=20)
            ax.plot(t0.goal_x_m, t0.goal_y_m, '*', color=INK, ms=10, mec='white', mew=1, zorder=20)
            ax.set_aspect('equal', adjustable='box')
            style(ax); ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f'{task} ({CITY.get(t0.city, t0.city)})', fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f'{sp:g} m, {mo}\nNorth (m)', fontsize=8)
            if i == len(conds) - 1:
                ax.set_xlabel('East (m)', fontsize=8)
    h = [plt.Line2D([], [], color=TRAJ_COLOR[m], lw=TRAJ_STYLE.get(m, (1.4, '-'))[0] + 0.4,
                    ls=TRAJ_STYLE.get(m, (1.4, '-'))[1]) for m in modes]
    l = [LABEL[m] for m in modes]
    h += [plt.Line2D([], [], ls='', marker='o', color=INK, mec='white', ms=7),
          plt.Line2D([], [], ls='', marker='*', color=INK, ms=10),
          plt.Line2D([], [], ls='', marker='o', color=INK2, mec='white', ms=6),
          plt.Line2D([], [], ls='', marker='X', color=INK2, mec='white', ms=6),
          plt.Line2D([], [], ls='', marker='s', color=INK2, mec='white', ms=6),
          plt.Line2D([], [], ls='', marker='o', mfc='none', mec=INK2, ms=9)]
    l += ['Start', 'Destination', 'End: arrived', 'End: false arrival', 'End: budget / left map / other',
          f'Arrival radius r = {r:g} m']
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('True trajectories that emerge from each localization mode (map meters, equal scale; '
                 'dotted frame = map edge)', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_goal_trajectories')


# ---------------------------------------------------------------- main
def main():
    a = parse_args()
    csv = a.csv or newest_csv()
    run_dir = os.path.dirname(os.path.abspath(csv))
    out = a.out or os.path.join(run_dir, 'analysis')
    os.makedirs(out, exist_ok=True)
    P = pd.read_csv(csv)
    ep, cp, kp = (os.path.join(run_dir, f) for f in ('episodes.csv', 'config.json', 'calibration.json'))
    if not os.path.exists(ep):
        raise SystemExit(f'missing {ep} (written by eval_goal_navigation.py next to steps.csv)')
    E = pd.read_csv(ep)
    cfg = json.load(open(cp)) if os.path.exists(cp) else {}
    cal = json.load(open(kp)) if os.path.exists(kp) else None
    r = float(E.arrive_radius_m.iloc[0])
    modes = mode_order(E['mode'].unique())

    def thr_source(m):
        t = float(m.split('@')[1])
        for k, v in (cal or {}).get('thresholds', {}).items():
            if abs(t - v) < 5e-4:
                return f'held-out {k.upper()} threshold ({cal["split"]} of the training set)'
        return 'exploratory: not from held-out calibration, so not a calibrated result'

    X = episode_table(P, E, a, r)
    A = aggregate_table(X, P, a)
    D = paired_table(X)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 80); pd.set_option('display.max_rows', 500)
    sim = cfg.get('simulator', {})
    lines = [f'source: {csv}   rows: {len(P)}   episodes: {len(E)}   run: {cfg.get("run_id", "?")}',
             f'model: {cfg.get("model_type", "?")}   checkpoint: {cfg.get("checkpoint", "?")}',
             f'observations: {cfg.get("observations", "?")}',
             f'tasks: {X.task_id.nunique()} evaluated on {sorted(X.city.unique())} '
             f'({cfg.get("tasks", {}).get("generation", "?")}; md5 {cfg.get("tasks", {}).get("md5", "?")})',
             f'arrival radius r = {r:g} m; observation budget = ceil({cfg.get("budget_factor", "?")} x straight '
             f'distance / spacing) + 1; spacings {sorted(E.spacing_m.unique())} m; motion {list(E.motion.unique())}',
             f'controller: {cfg.get("controller", "?")}',
             f'simulator turns: {sim.get("turns", "?")}; noisy motion: {sim.get("noisy", "?")}',
             f'failure step = invalid block (Cases 3-4) or error > {a.persist_error:g} m; persistent = >= {a.persist} '
             f'consecutive failure steps; severe thresholds {a.severe} m',
             'modes (what the estimator may read from the simulator):'] + \
            [f'  {m:<22} {cfg.get("information", {}).get(policy(m), {}).get("role", "?")}; simulator inputs: '
             f'{cfg.get("information", {}).get(policy(m), {}).get("simulator_inputs", "?")}' for m in modes] + \
            [f'gating threshold {m}: {thr_source(m)}' for m in modes if '@' in m] + ['']

    def section(title, obj):
        lines.extend([f'== {title} ==', obj if isinstance(obj, str) else obj.round(3).to_string(), ''])

    ck = checks(P, E, X, r)
    fr = pd.concat([A.filter(like='frac_'), A.filter(like='_rate')], axis=1)
    ck.append(('all rates / fractions within [0, 1]', bool(((fr >= 0) & (fr <= 1) | fr.isna()).all().all()), ''))
    section('Consistency checks', '\n'.join(f"[{'OK' if ok else 'FAILED'}] {n}" + (f'  ({d})' if d else '')
                                           for n, ok, d in ck))

    # ---------------- report-ready quantities
    rep = []
    for (sp, mo), g in A.groupby(COND, sort=False):
        rep.append(f'-- {sp:g} m spacing, {mo} motion --')
        for m in modes:
            x = g[g['mode'] == m]
            if x.empty:
                continue
            x = x.iloc[0]
            rep.append(f'{m:<22} success {x.success_rate:6.1%} [{x.success_ci_lo:.1%}, {x.success_ci_hi:.1%}]  '
                       f'false arrival {x.false_arrival_rate:6.1%}  median terminal distance {x.median_terminal_dist_m:7.1f} m  '
                       f'mean loc error {x.mean_loc_err_pooled_m:7.1f} m pooled / {x.mean_loc_err_task_mean_m:7.1f} m task-mean  '
                       f'invalid blocks {x.frac_invalid_pooled:5.1%}  obs/task {x.mean_n_obs:5.1f}  '
                       f'path/straight {x.median_path_ratio:5.2f}  (n = {x.n_tasks})')
        d = D[(D.spacing_m == sp) & (D.motion == mo) & (D.reference == 'oracle')]
        for _, x in d.set_index('mode').reindex([m for m in modes if m in set(d['mode'])]).reset_index().iterrows():
            rep.append(f'  {x["mode"]:<20} minus oracle: success {x.success_diff:+.1%} [{x.success_diff_ci_lo:+.1%}, '
                       f'{x.success_diff_ci_hi:+.1%}] ({x.n_only_mode_succeeds} tasks only this mode, '
                       f'{x.n_only_reference_succeeds} only oracle); false arrival {x.false_arrival_diff:+.1%}; '
                       f'median terminal-distance difference {x.median_terminal_dist_diff_m:+.1f} m')
        rep.append('')
    section('Report-ready quantities (success / false arrival with 95% task-bootstrap intervals; paired = same tasks)',
            '\n'.join(rep))
    acols = ['n_tasks', 'success_rate', 'success_ci_lo', 'success_ci_hi', 'false_arrival_rate', 'declared_rate',
             'true_reach_rate', 'missed_arrival_rate'] + [f'frac_{t}' for t in TERM_ORDER]
    section('Destination reaching and termination (share of tasks)', A.set_index(COND + ['mode'])[acols])
    ecols = ['median_terminal_dist_m', 'mean_terminal_dist_m', 'p90_terminal_dist_m', 'median_false_arrival_dist_m',
             'median_terminal_loc_err_m', 'mean_loc_err_pooled_m', 'median_loc_err_pooled_m', 'mean_loc_err_task_mean_m',
             'mean_est_head_err_deg'] + [f'frac_err_gt{t:g}m_pooled' for t in a.severe]
    section('Terminal distance and localization error (m; pooled = all observations, task-mean = tasks weighted '
            'equally)', A.set_index(COND + ['mode'])[ecols])
    vcols = ['frac_invalid_pooled', 'frac_tasks_any_invalid', 'frac_tasks_persistent_failure', 'mean_n_obs',
             'median_n_obs', 'total_obs', 'mean_path_m', 'median_path_ratio', 'median_path_ratio_success', 'frac_accepted']
    section('Reference-block validity, observation counts and path length (path_ratio = true path / straight-line '
            'distance; frac_accepted only for gated-heading)', A.set_index(COND + ['mode'])[vcols])
    tc = pd.crosstab([X.spacing_m, X.motion, X['mode']], X.termination).reindex(
        columns=[c for c in ['arrived', 'false-arrival', 'max-steps', 'out-of-map', 'non-finite', 'limit-steps']
                 if c in set(X.termination)])
    tc = tc.reindex(sorted(tc.index, key=lambda i: (i[0], i[1], modes.index(i[2]))))
    section('Termination reasons (task counts)', tc)
    section('Paired differences on the same tasks (mode - reference; intervals resample tasks; path ratio and '
            'observation difference over tasks both succeed)',
            D.set_index(COND + ['reference', 'mode']) if len(D) else 'needs oracle / true-pose in the same run')
    city = X.pivot_table(index=COND + ['mode'], columns='city', values='success', aggfunc='mean')
    section('Success rate per city (tasks on the same map share imagery)', city)
    inv = X.groupby(COND + ['mode', 'any_invalid']).success.agg(['size', 'mean']).unstack('any_invalid')
    section('Success rate by whether any invalid block occurred (size = tasks)', inv)
    det = []
    for (sp, mo, m), G in P[P.policy.isin(['closed-loop', 'closed-loop-odom', 'closed-loop-heading', 'gated-heading'])].groupby(
            COND + ['mode'], sort=False):
        res = list(ood_tables(G.reset_index(drop=True), a)[2].values())[0]   # valid (Cases 1-2) vs invalid (3-4)
        if isinstance(res, str):
            det.append(dict(spacing_m=sp, motion=mo, mode=m, score='-', note=res))
        else:
            det += [dict(spacing_m=sp, motion=mo, mode=m, score=k, **v) for k, v in res.to_dict('index').items()]
    if det:
        section('Block-validity detection on estimate-driven observations (valid Cases 1-2 vs invalid 3-4; AUROC '
                'with valid as positive, AUPR with invalid as positive; test 1 conventions)',
                pd.DataFrame(det).set_index(COND + ['mode', 'score']))
    lines.append('notes: tasks are the independent units (intervals resample tasks); tasks on one city map share '
                 'imagery, see the per-city table. Observations along an episode are serially correlated. The '
                 'maps are the satellite-view training maps, and observations are satellite crops.')

    X.to_csv(os.path.join(out, 'task_metrics.csv'), index=False)
    A.to_csv(os.path.join(out, 'aggregate_metrics.csv'), index=False)
    D.to_csv(os.path.join(out, 'paired.csv'), index=False)
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))

    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
    fig_outcomes(A, modes, out)
    fig_terminal_distance(X, modes, r, out)
    fig_trajectories(P, X, r, {k: tuple(v) for k, v in cfg.get('map_size_m', {}).items()}, a.examples, out)
    if any(not ok for _, ok, _ in ck):
        print('\nWARNING: consistency checks failed, see summary.txt')
    print(f'\nsaved summary, tables and figures to {out}/')


if __name__ == '__main__':
    main()
