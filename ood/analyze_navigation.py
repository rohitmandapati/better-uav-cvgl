"""Tests 2-3 analysis: per-route and aggregate localization metrics, reference-block validity and
failure dynamics, transfer of the test 1 confidence signals, and report figures.
CPU only; reads the saved per-step CSV, never the model.

Run from better-uav-cvgl/:
  python ood/analyze_navigation.py                       # newest outputs/navigation/*/steps.csv
  python ood/analyze_navigation.py --csv outputs/navigation/<run_id>/steps.csv
Outputs (default <run dir>/analysis/): summary.txt, route_metrics.csv, aggregate_metrics.csv,
  fig_*.png / .pdf

Definitions (all errors in meters, map frame):
  invalid block       Case 3 or 4: the true position is outside the selected block
  severe error        position error > 32 m or > 64 m (--severe)
  failure at a step   invalid block, or position error > --persist-error (64 m)
  persistent failure  >= --persist (5) consecutive failure steps
  failure-free        no failure step at all
  localization success  full planned sequence evaluated and no persistent failure. This is NOT
                        route completion: the UAV follows the fixed route whatever is predicted.
Observations along a route are correlated: routes, not observations, are the independent units.
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_auc_score, roc_curve
from analyze_shift import add_scores, detection, style, save, SERIES, INK, INK2, CASE_NAME
from severe_error import risk_coverage, n_at_risk, PLOT_SCORES

BASE = ['oracle', 'closed-loop', 'closed-loop-odom', 'closed-loop-heading']
LOOPS = ['closed-loop', 'closed-loop-odom', 'closed-loop-heading']   # modes whose blocks come from estimates
HEADING = ['closed-loop-heading', 'gated-heading', 'dead-reckoning']   # dead-reckoned prior pose
DR = 'dead-reckoning'                                        # baseline, reported in its own section only
MODE_COLOR = {'oracle': SERIES[0], 'closed-loop': SERIES[1], 'closed-loop-odom': SERIES[2],
              'closed-loop-heading': SERIES[3]}              # fixed order; passes the adjacent-pair palette check
MODE_LABEL = {'oracle': 'Oracle block (true position)', 'closed-loop': 'Closed loop (previous prediction)',
              'closed-loop-odom': 'Closed loop + true step (upstream-style)',
              'closed-loop-heading': 'Closed loop + predicted heading x 25 m step'}
GATED_FAMILY = {'gated': 'closed-loop', 'gated-heading': 'closed-loop-heading'}   # = this mode when all accepted
GATED_LABEL = {'gated': 'Gated, zero-motion fallback', 'gated-heading': 'Gated, heading-propagated fallback'}
POSE_COLS = {'mean_prior_err_m': 'prior_position_error_m', 'mean_prior_head_err_deg': 'prior_heading_error_deg',
             'mean_est_head_err_deg': 'estimate_heading_error_deg', 'mean_disp_err_m': 'est_displacement_error_m'}
CASE_COLOR = {c: SERIES[c - 1] for c in range(1, 5)}         # same as test 1
CITY = {'34bc': 'Tokyo', '36bc': 'Taipei', '37bc': 'Singapore', '38bc': 'San Francisco'}
TARGET_RISK = [0.05, 0.10, 0.20]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='', help='steps.csv from eval_navigation.py (default: newest run)')
    ap.add_argument('--out', default='', help='default: <run dir>/analysis')
    ap.add_argument('--severe', type=float, nargs='+', default=[32.0, 64.0], help='severe-error thresholds (m)')
    ap.add_argument('--persist', type=int, default=5, help='consecutive failure steps that count as persistent')
    ap.add_argument('--persist-error', type=float, default=64.0, help='error (m) that counts as a failure step')
    ap.add_argument('--stride', type=int, default=0, help='stride for the main tables and figures (default: smallest)')
    ap.add_argument('--min-class', type=int, default=5, help='fewest observations per class to report AUROC')
    return ap.parse_args()


def newest_csv():
    files = glob.glob('outputs/navigation/*/steps.csv')
    if not files:
        raise SystemExit('no outputs/navigation/*/steps.csv found; pass --csv')
    return max(files, key=os.path.getmtime)


def policy(m):
    """Mode label -> block-selection policy (drops @threshold and an ablation suffix such as [256px,BGR])."""
    return m.split('[')[0].split('@')[0]


def threshold(m):
    return float(m.split('[')[0].split('@')[1])


# ---------------------------------------------------------------- per-sequence metrics
def runs_of(mask):
    """Start indices and lengths of the runs of True in a boolean sequence."""
    m = np.diff(np.r_[0, np.asarray(mask, int), 0])
    s, e = np.flatnonzero(m == 1), np.flatnonzero(m == -1)
    return s, e - s


def first(mask, values):
    i = np.flatnonzero(mask)
    return values[i[0]] if len(i) else np.nan


def seq_metrics(g, a):
    """Metrics of one evaluated sequence (one route x stride x mode), rows sorted by step."""
    e, raw, h = g.position_error_m.to_numpy(), g.raw_position_error_m.to_numpy(), g.heading_error_deg.to_numpy()
    case, step, dist = g.block_case.to_numpy(), g.step.to_numpy(), g.distance_traveled_m.to_numpy()
    inv = case >= 3
    r = dict(n_obs=len(g), mean_spacing_m=g.step_displacement_m.iloc[1:].mean() if len(g) > 1 else np.nan,
             mean_err_m=e.mean(), median_err_m=np.median(e), rmse_m=np.sqrt(np.mean(e ** 2)),
             p90_err_m=np.percentile(e, 90), p95_err_m=np.percentile(e, 95), max_err_m=e.max(), final_err_m=e[-1],
             mean_head_err_deg=h.mean(), median_head_err_deg=np.median(h))
    for t in a.severe:
        r[f'frac_err_gt{t:g}m'] = (e > t).mean()
    for c in range(1, 5):
        r[f'frac_case{c}'] = (case == c).mean()
    r['frac_inside_block'] = g.inside_block.astype(bool).mean()
    _, ln = runs_of(inv)
    r.update(n_valid=int((~inv).sum()), n_invalid=int(inv.sum()), frac_invalid=inv.mean(),
             n_valid_to_invalid=int((~inv[:-1] & inv[1:]).sum()), n_invalid_to_valid=int((inv[:-1] & ~inv[1:]).sum()),
             first_invalid_step=first(inv, step), first_invalid_distance_m=first(inv, dist),
             n_invalid_episodes=len(ln), mean_invalid_episode_len=ln.mean() if len(ln) else np.nan,
             longest_invalid_run=int(ln.max()) if len(ln) else 0)
    k = np.argmax(inv) if inv.any() else None             # spontaneous recovery after the first invalid block
    r['recovered_after_invalid'] = (bool(np.any(~inv[k + 1:] & (e[k + 1:] <= min(a.severe))))
                                    if k is not None else np.nan)
    for t in a.severe:
        sev = e > t
        r[f'first_err_gt{t:g}m_step'] = first(sev, step)
        r[f'first_err_gt{t:g}m_distance_m'] = first(sev, dist)
        r[f'longest_err_gt{t:g}m_run'] = int(runs_of(sev)[1].max()) if sev.any() else 0
    fail = inv | (e > a.persist_error)
    r['longest_failure_run'] = int(runs_of(fail)[1].max()) if fail.any() else 0
    r['persistent_failure'] = r['longest_failure_run'] >= a.persist
    r['failure_free'] = not fail.any()
    r.update({c: g[s].mean() for c, s in POSE_COLS.items() if s in g})   # prior/posterior pose (NaN if n/a)
    if policy(str(g['mode'].iloc[0])) in GATED_FAMILY:
        acc = g.accepted.astype(bool).to_numpy()
        r.update(frac_accepted=acc.mean(), frac_rejected=1 - acc.mean(), n_inference_calls=len(g),
                 longest_rejection_run=int(runs_of(~acc)[1].max()) if (~acc).any() else 0,
                 raw_mean_err_m=raw.mean(), raw_final_err_m=raw[-1])
        for t in a.severe:                                 # no ratio when nothing was accepted
            r[f'accepted_raw_frac_err_gt{t:g}m'] = (raw[acc] > t).mean() if acc.any() else np.nan
    return r


def route_table(P, runs, a):
    rows = []
    for (stride, mode, route), g in P.groupby(['stride', 'mode', 'route_id'], sort=True):
        rows.append(dict(stride=stride, mode=mode, route_id=route, city=g.city.iloc[0],
                         **seq_metrics(g.sort_values('step'), a)))
    R = pd.DataFrame(rows)
    if runs is not None:
        R = R.merge(runs[['route_id', 'stride', 'mode', 'n_planned', 'n_evaluated', 'termination', 'gt_termination']],
                    on=['route_id', 'stride', 'mode'], how='left')
    else:
        R['n_planned'], R['termination'], R['gt_termination'] = R.n_obs, 'unknown', 'unknown'
    R['coverage'] = R.n_obs / R.n_planned
    R['sequence_complete'] = R.n_obs == R.n_planned
    R['localization_success'] = R.sequence_complete & ~R.persistent_failure.astype(bool)
    # paired difference to the oracle at matched (route, stride, step)
    if 'oracle' in set(P['mode']):
        O = P[P['mode'] == 'oracle'][['route_id', 'stride', 'step', 'position_error_m']]
        M = P.merge(O, on=['route_id', 'stride', 'step'], suffixes=('', '_oracle'))
        M['diff'] = M.position_error_m - M.position_error_m_oracle
        D = M.groupby(['stride', 'mode', 'route_id']).agg(n_paired=('diff', 'size'), mean_diff_vs_oracle_m=('diff', 'mean'),
                                                          median_diff_vs_oracle_m=('diff', 'median')).reset_index()
        R = R.merge(D, on=['stride', 'mode', 'route_id'], how='left')
    return R


def aggregate_table(P, R, a):
    """Micro = all evaluated observations pooled; macro = every route weighted equally."""
    out = []
    for (stride, mode), g in P.groupby(['stride', 'mode'], sort=True):
        rr = R[(R.stride == stride) & (R['mode'] == mode)]
        e, inv = g.position_error_m.to_numpy(), g.block_case.to_numpy() >= 3
        common = dict(stride=stride, mode=mode, n_routes=len(rr), n_obs=len(g), n_planned=int(rr.n_planned.sum()),
                      coverage=len(g) / rr.n_planned.sum(), n_routes_complete=int(rr.sequence_complete.sum()),
                      n_routes_with_invalid_block=int((rr.n_invalid > 0).sum()),
                      n_routes_persistent_failure=int(rr.persistent_failure.sum()),
                      n_routes_failure_free=int(rr.failure_free.sum()),
                      n_routes_localization_success=int(rr.localization_success.sum()))
        micro = dict(mean_err_m=e.mean(), median_err_m=np.median(e), rmse_m=np.sqrt(np.mean(e ** 2)),
                     p90_err_m=np.percentile(e, 90), p95_err_m=np.percentile(e, 95), max_err_m=e.max(),
                     final_err_m=np.nan, mean_head_err_deg=g.heading_error_deg.mean(),
                     median_head_err_deg=g.heading_error_deg.median(), frac_invalid=inv.mean(),
                     **{f'frac_err_gt{t:g}m': (e > t).mean() for t in a.severe},
                     **{f'frac_case{c}': (g.block_case == c).mean() for c in range(1, 5)},
                     **{c: g[s].mean() for c, s in POSE_COLS.items() if s in g})
        macro = {k: rr[k].mean() for k in micro if k in rr}
        if 'mean_diff_vs_oracle_m' in rr and mode != 'oracle':
            micro['mean_diff_vs_oracle_m'] = (rr.mean_diff_vs_oracle_m * rr.n_paired).sum() / rr.n_paired.sum()
            macro['mean_diff_vs_oracle_m'] = rr.mean_diff_vs_oracle_m.mean()
        out += [dict(common, aggregation='micro', **micro), dict(common, aggregation='macro', **macro)]
    return pd.DataFrame(out)


def route_bootstrap_ci(x, n=10000, seed=0):
    """95% interval of the mean over routes, resampling whole routes (routes are the independent units)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def ood_tables(G, a):
    """AUROC/AUPR of the confidence scores for valid vs invalid blocks (test 1 conventions:
    AUROC with valid as the positive class, AUPR with invalid as the positive class)."""
    sc = add_scores(G.rename(columns={'max_softmax_probability': 'max_prob'}))
    sc = {k: sc[k] for k in PLOT_SCORES}
    case = G.block_case.to_numpy()
    tasks = {'valid (Cases 1-2) vs invalid (Cases 3-4)': (case <= 2, case >= 3),
             'Case 2 vs Case 3': (case == 2, case == 3)}
    res = {}
    for t, (mp, mn) in tasks.items():
        n_pos, n_neg = int(mp.sum()), int(mn.sum())
        if min(n_pos, n_neg) < a.min_class:
            res[t] = f'unavailable: {n_pos} positive (valid) vs {n_neg} negative (invalid) observations, ' \
                     f'need >= {a.min_class} each'
        else:
            d = detection(sc, mp, mn)
            d['n_valid'], d['n_invalid'] = n_pos, n_neg
            res[t] = d
    return sc, tasks, res


# ---------------------------------------------------------------- figures
def grid(n, ncol=4):
    nc = min(ncol, n)
    return int(np.ceil(n / nc)), nc


def log_axis(ax, which='y'):
    fmt = FuncFormatter(lambda v, _: f'{v:g}')
    (ax.yaxis if which == 'y' else ax.xaxis).set_major_formatter(fmt)


def hide_unused(axes, n):
    for ax in axes.flat[n:]:
        ax.set_visible(False)


def fig_trajectories(S, modes, out):
    routes = sorted(S.route_id.unique())
    nr, nc = grid(len(routes))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 3.3 * nr), squeeze=False)
    for ax, route in zip(axes.flat, routes):
        G = S[S.route_id == route]
        gt = G[G['mode'] == modes[0]].sort_values('step')
        ax.plot(gt.gt_x_m, gt.gt_y_m, color=INK, lw=1.6, zorder=2, label='Ground truth')
        for z, m in enumerate(sorted(modes, key=lambda m: -BASE.index(m))):   # odom under oracle under closed loop
            g = G[G['mode'] == m].sort_values('step')
            ax.plot(g.estimate_x_m, g.estimate_y_m, color=MODE_COLOR[m], lw=0.9, marker='o', ms=3,
                    mec='white', mew=0.5, zorder=3 + z, label=MODE_LABEL[m])
        ax.plot(gt.gt_x_m.iloc[0], gt.gt_y_m.iloc[0], 'o', color=INK, ms=8, mec='white', mew=1.5, zorder=6, label='Start')
        ax.plot(gt.gt_x_m.iloc[-1], gt.gt_y_m.iloc[-1], 's', color=INK, ms=8, mec='white', mew=1.5, zorder=6, label='End')
        if 'closed-loop' in modes:
            g = G[G['mode'] == 'closed-loop'].sort_values('step')
            i = np.flatnonzero(g.block_case.to_numpy() >= 3)
            if len(i):
                r = g.iloc[i[0]]
                ax.plot(r.gt_x_m, r.gt_y_m, 'X', color=INK, ms=9, mec='white', mew=1, zorder=7,
                        label='First invalid block, closed loop (true position)')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_title(f'{route} ({CITY.get(route.split("_")[0], "")})', fontsize=9, color=INK)
        style(ax); ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('East (m)', fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel('North (m)', fontsize=8)
    hide_unused(axes, len(routes))
    h, l = [], []
    for ax in axes.flat[:len(routes)]:                     # union: the invalid-block marker is not on every panel
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    order = ['Ground truth'] + [MODE_LABEL[m] for m in BASE] + ['Start', 'End']
    h, l = zip(*sorted(zip(h, l), key=lambda p: order.index(p[1]) if p[1] in order else len(order)))
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Estimated vs true positions (map meters, equal axis scale)', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_trajectories')


def fig_error_vs_distance(S, modes, a, out):
    routes = sorted(S.route_id.unique())
    nr, nc = grid(len(routes))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.6 * nr), sharey=True, squeeze=False)
    for ax, route in zip(axes.flat, routes):
        G = S[S.route_id == route]
        for m in modes:
            g = G[G['mode'] == m].sort_values('step')
            ax.plot(g.distance_traveled_m, g.position_error_m.clip(lower=0.1), color=MODE_COLOR[m], lw=1.6,
                    label=MODE_LABEL[m])
            if m in LOOPS:
                i = np.flatnonzero(g.block_case.to_numpy() >= 3)
                if len(i):
                    ax.plot(g.distance_traveled_m.iloc[i[0]], max(g.position_error_m.iloc[i[0]], 0.1), 'X',
                            color=MODE_COLOR[m], ms=8, mec=INK, mew=0.8, zorder=5)
        for t in a.severe:
            ax.axhline(t, color=INK2, lw=0.8, ls='--', zorder=1)
        ax.set_yscale('log'); log_axis(ax)
        ax.set_title(f'{route} ({CITY.get(route.split("_")[0], "")})', fontsize=9, color=INK)
        style(ax); ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('Distance traveled (m)', fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel('Position error (m)', fontsize=8)
    ax0 = axes.flat[0]
    for t in a.severe:
        ax0.text(0.99, t, f'{t:g} m', transform=ax0.get_yaxis_transform(), fontsize=7, color=INK2, ha='right', va='bottom')
    hide_unused(axes, len(routes))
    h, l = ax0.get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls='', marker='X', color=INK2, mec=INK, ms=8)); l.append('First invalid block')
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(); save(fig, out, 'fig_error_vs_distance')


def fig_error_by_route(RS, modes, out):
    routes = sorted(RS.route_id.unique())
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.42 * len(routes) + 1.6), sharey=True)
    for ax, (col, lab) in zip(axes, [('mean_err_m', 'Mean position error (m)'), ('final_err_m', 'Final position error (m)')]):
        for y in range(len(routes)):
            ax.axhline(y, color='#e7e7e7', lw=0.8, zorder=0)
        for k, m in enumerate(modes):
            r = RS[RS['mode'] == m].set_index('route_id').reindex(routes)
            y = np.arange(len(routes)) + (k - (len(modes) - 1) / 2) * 0.2
            ax.plot(r[col].clip(lower=0.1), y, 'o', color=MODE_COLOR[m], ms=7, mec='white', mew=1, label=MODE_LABEL[m])
        ax.set_xscale('log'); log_axis(ax, 'x'); ax.set_xlabel(lab + ', log scale')
        ax.set_yticks(range(len(routes)), [f'{r} ({CITY.get(r.split("_")[0], "")})' for r in routes], fontsize=8)
        style(ax); ax.grid(False, axis='y')
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(); save(fig, out, 'fig_error_by_route')


def fig_block_validity(S, modes, out):
    routes = sorted(S.route_id.unique())
    fig, axes = plt.subplots(len(routes), 1, figsize=(8, 0.28 * len(modes) * len(routes) + 1.4), squeeze=False)
    for ax, route in zip(axes[:, 0], routes):
        for k, m in enumerate(modes):
            g = S[(S.route_id == route) & (S['mode'] == m)].sort_values('step')
            d, c = g.distance_traveled_m.to_numpy(), g.block_case.to_numpy()
            if not len(d):
                continue
            edges = np.r_[d[0], (d[1:] + d[:-1]) / 2, d[-1]]
            for case in range(1, 5):
                seg = [(edges[i], edges[i + 1] - edges[i]) for i in np.flatnonzero(c == case)]
                ax.broken_barh(seg, (k - 0.36, 0.72), facecolors=CASE_COLOR[case])
        ax.set_yticks(range(len(modes)), [m for m in modes], fontsize=7)
        ax.set_ylim(len(modes) - 0.5, -0.5)
        ax.set_ylabel(route, fontsize=8, rotation=0, ha='right', va='center')
        style(ax); ax.grid(False, axis='y'); ax.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel('Distance traveled (m)')
    h = [plt.Rectangle((0, 0), 1, 1, color=CASE_COLOR[c]) for c in range(1, 5)]
    fig.legend(h, [CASE_NAME[c] for c in range(1, 5)], fontsize=8, frameon=False, loc='upper center', ncol=2,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Reference-block case along each route', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_block_validity')


def case_groups(case):
    return [('Case 1', case == 1, SERIES[0]), ('Case 2', case == 2, SERIES[1]),
            ('Cases 3-4 (invalid block)', case >= 3, SERIES[2])]


def fig_confidence_vs_error(G, a, mode, out):
    case, err = G.block_case.to_numpy(), G.position_error_m.to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6))
    for j, (col, lab) in enumerate([('max_cosine_similarity', 'Max cosine similarity'),
                                     ('max_softmax_probability', 'Max softmax probability (model, T=1)')]):
        s = G[col].to_numpy()
        ax = axes[0, j]
        for name, m, c in case_groups(case):
            if m.any():
                ax.scatter(s[m], np.clip(err[m], 0.1, None), s=16, color=c, alpha=0.8, edgecolors='white',
                           linewidths=0.5, label=f'{name} (n={m.sum()})')
        for t in a.severe:
            ax.axhline(t, color=INK2, lw=0.8, ls='--', zorder=0)
        ax.set_yscale('log'); log_axis(ax); ax.set_xlabel(lab); ax.set_ylabel('Position error (m)'); style(ax)
        ax = axes[1, j]
        bins = np.linspace(np.nanpercentile(s, 0.5), np.nanpercentile(s, 99.5), 30)
        for name, m, c in case_groups(case):
            if m.sum() >= a.min_class:
                ax.hist(s[m], bins=bins, histtype='step', lw=1.8, density=True, color=c, label=name)
        ax.set_xlabel(lab); ax.set_ylabel('Density'); style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f'Confidence vs position error, {mode} observations (histograms need >= {a.min_class} per group)',
                 fontsize=10, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_confidence_vs_error')


def fig_roc(G, sc, tasks, res, mode, out):
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 4.4), squeeze=False)
    for ax, (t, (mp, mn)) in zip(axes[0], tasks.items()):
        if isinstance(res[t], str):
            ax.text(0.5, 0.5, res[t].replace(': ', ':\n').replace(', need', ',\nneed'), ha='center', va='center',
                    fontsize=8, color=INK2, transform=ax.transAxes)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        else:
            ax.plot([0, 1], [0, 1], ls='--', color=INK2, lw=1)
            y = np.r_[np.ones(mp.sum()), np.zeros(mn.sum())]
            for k, c in zip(PLOT_SCORES, SERIES):
                v = np.r_[sc[k][mp], sc[k][mn]]
                fpr, tpr, _ = roc_curve(y, v)
                ax.plot(fpr, tpr, color=c, lw=2, label=f'{k} (AUROC {roc_auc_score(y, v):.2f})')
            ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.16))
        ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate'); style(ax)
        ax.set_title(f'{t}\n{mode}, n = {mp.sum()} vs {mn.sum()}', fontsize=9, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_navigation_roc')


def fig_risk_coverage(curves, a, out):
    keys = list(curves)
    fig, axes = plt.subplots(len(a.severe), len(keys), figsize=(4.6 * len(keys), 3.8 * len(a.severe)), squeeze=False)
    for i, t in enumerate(a.severe):
        for j, mode in enumerate(keys):
            ax = axes[i, j]
            cv, bad = curves[mode][t]
            ax.set_xlim(0, 1); style(ax)
            ax.set_xlabel('Coverage (fraction accepted)'); ax.set_ylabel(f'Risk (error > {t:g} m)')
            ax.set_title(f'{mode}: {bad.sum()} of {len(bad)} severe', fontsize=9, color=INK)
            if bad.all() or not bad.any():                    # every ranking gives the same flat curve
                ax.text(0.5, 0.5, f'{"all" if bad.all() else "no"} predictions are severe:\nrisk-coverage undefined',
                        ha='center', va='center', fontsize=8, color=INK2, transform=ax.transAxes)
                continue
            for k, c in zip(PLOT_SCORES, SERIES):
                ax.plot(*cv[k], color=c, lw=2, label=k)
            ax.plot(*cv['ideal ranking (sorted by true error)'], color=INK, lw=1.2, ls='--',
                    label='ideal ranking (sorted by true error)')
            ax.axhline(bad.mean(), color=INK2, lw=1.2, ls=':', label='random gate')
            ax.set_ylim(0, None)
    h, l = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Risk-coverage of logged closed-loop predictions (retrospective ranking, not online gating; '
                 'AURC in summary.txt)', fontsize=9, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_risk_coverage')


def fig_stride(A, modes, out):
    A = A[(A.aggregation == 'micro') & A['mode'].isin(modes)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for m in modes:
        g = A[A['mode'] == m].sort_values('stride')
        axes[0].plot(g.stride, g.mean_err_m, color=MODE_COLOR[m], lw=2, marker='o', ms=6, label=MODE_LABEL[m])
        axes[1].plot(g.stride, g.frac_invalid, color=MODE_COLOR[m], lw=2, marker='o', ms=6)
    axes[0].set_yscale('log'); log_axis(axes[0]); axes[0].set_ylabel('Mean position error (m, pooled)')
    axes[1].set_ylabel('Invalid-block fraction'); axes[1].set_ylim(-0.02, 1.02)
    for ax in axes:
        ax.set_xlabel('Stride (every k-th observation)'); ax.set_xticks(sorted(A.stride.unique())); style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(); save(fig, out, 'fig_stride')


def fig_gated(S, out):
    """Pooled over routes at the main stride, one row per gated family: the threshold sweep (solid, markers)
    in the colour of the mode it equals when everything is accepted; that mode and the oracle dashed."""
    pool = S.assign(invalid=S.block_case >= 3, accepted=S.accepted.astype(bool)).groupby('mode').agg(
        err=('position_error_m', 'mean'), invalid=('invalid', 'mean'), accepted=('accepted', 'mean'))
    fams = [f for f in GATED_FAMILY if any(policy(m) == f and '[' not in m for m in pool.index)]
    fig, axes = plt.subplots(len(fams), 3, figsize=(12, 3.4 * len(fams)), squeeze=False)
    for row, fam in zip(axes, fams):
        g = pool[[policy(m) == fam and '[' not in m for m in pool.index]].copy()
        g['thr'] = [threshold(m) for m in g.index]
        g = g.sort_values('thr')
        ref = GATED_FAMILY[fam]
        for ax, col, lab in [(row[0], 'err', 'Mean position error of the estimate (m)'),
                             (row[1], 'accepted', 'Fraction of predictions accepted'),
                             (row[2], 'invalid', 'Invalid-block fraction')]:
            ax.plot(g.thr, g[col], color=MODE_COLOR[ref], lw=2, marker='o', ms=6, label=GATED_LABEL[fam])
            for m in ('oracle', ref):
                if m in pool.index and col != 'accepted':
                    ax.axhline(pool.loc[m, col], color=MODE_COLOR[m], lw=1.5, ls='--', label=MODE_LABEL[m])
            ax.set_xlabel('Max-cosine acceptance threshold'); ax.set_ylabel(lab); style(ax)
            if col == 'err':
                ax.set_yscale('log'); log_axis(ax)
            else:
                ax.set_ylim(-0.02, 1.02)
        row[1].set_title(GATED_LABEL[fam], fontsize=9, color=INK)
    h, l = [], []
    for ax in axes[:, 0]:                                  # union over the family rows
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Confidence-gated localization, pooled over routes (diagnostic)', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_gated')


# ---------------------------------------------------------------- main
def main():
    a = parse_args()
    csv = a.csv or newest_csv()
    run_dir = os.path.dirname(os.path.abspath(csv))
    out = a.out or os.path.join(run_dir, 'analysis')
    os.makedirs(out, exist_ok=True)
    P = pd.read_csv(csv)
    rp, cp, kp = (os.path.join(run_dir, f) for f in ('route_runs.csv', 'config.json', 'calibration.json'))
    runs = pd.read_csv(rp) if os.path.exists(rp) else None
    cfg = json.load(open(cp)) if os.path.exists(cp) else {}
    cal = json.load(open(kp)) if os.path.exists(kp) else None

    def thr_source(m):
        """Held-out (eval_navigation.py --calibrate, saved in the run dir) or exploratory."""
        t = threshold(m)
        for k, v in (cal or {}).get('thresholds', {}).items():
            if abs(t - v) < 5e-4:
                return f'held-out {k.upper()} threshold ({cal["split"]} of the training set)'
        return 'exploratory: not from held-out calibration, so not a calibrated result'
    stride = a.stride or int(P.stride.min())
    modes_all = list(P['mode'].unique())
    base = [m for m in BASE if m in modes_all]
    gated = sorted([m for m in modes_all if policy(m) in GATED_FAMILY and '[' not in m],
                   key=lambda m: (list(GATED_FAMILY).index(policy(m)), threshold(m)))
    variants = [m for m in modes_all if '[' in m]           # --unit-px / --channels ablation
    loops = [m for m in LOOPS if m in modes_all]
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 60)
    lines = [f'source: {csv}   rows: {len(P)}   run: {cfg.get("run_id", "?")}',
             f'model: {cfg.get("model_type", "?")}   checkpoint: {cfg.get("checkpoint", "?")}',
             f'observations: {cfg.get("observations", "?")}',
             f'route motion: {cfg.get("route_motion", "upstream (run predates --motion)" if cfg else "?")}',
             f'modes: {modes_all}   strides: {sorted(P.stride.unique())}   main tables/figures: stride {stride}',
             f'failure step = invalid block (Cases 3-4) or error > {a.persist_error:g} m; persistent = >= {a.persist} '
             f'consecutive failure steps; severe thresholds {a.severe} m'] + \
            [f'gating threshold {m}: {thr_source(m)}' for m in gated] + \
            ([f'implementation ablation: {variants} vs the 128 px / RGB default (same observations)']
             if variants else []) + ['']

    def section(title, obj):
        lines.extend([f'== {title} ==', obj if isinstance(obj, str) else obj.round(3).to_string(), ''])

    # ---------------- consistency checks
    checks = []
    key = ['route_id', 'stride', 'step']
    nun = P.groupby(key)[['obs_id', 'gt_x_m', 'gt_y_m', 'gt_heading_deg']].nunique()
    checks.append(('identical observation, true position and heading across modes at each (route, stride, step)',
                   bool((nun <= 1).all().all()), f'{len(nun)} matched steps'))
    s0 = P[(P.step == 0) & ~P['mode'].str.contains('[', regex=False)]   # ablation variants differ by design
    spread = s0.groupby(['route_id', 'stride']).agg(nb=('block_x', 'nunique'), nby=('block_y', 'nunique'),
                                                    px=('pred_x_m', lambda v: v.max() - v.min()),
                                                    py=('pred_y_m', lambda v: v.max() - v.min()))
    checks.append(('identical step-0 block and prediction across modes', bool(((spread.nb == 1) & (spread.nby == 1)).all()
                   and max(spread.px.max(), spread.py.max()) < 1e-3),
                   f'max prediction spread {max(spread.px.max(), spread.py.max()):.2e} m'))
    sel_ok = True
    for m in modes_all:                                      # oracle: block from the truth at every step
        g = P[P['mode'] == m]
        if policy(m) == 'oracle':
            sel_ok &= bool(np.allclose(g.selection_x_m, g.gt_x_m) and np.allclose(g.selection_y_m, g.gt_y_m))
    checks.append(('oracle selection position = true position at every step', sel_ok, ''))
    R = route_table(P, runs, a)
    if runs is not None:
        checks.append(('rows per (route, stride, mode) match route_runs.csv', bool((R.n_obs == R.n_evaluated).all()), ''))
    A = aggregate_table(P, R, a)
    fr = pd.concat([R.filter(like='frac_'), A.filter(like='frac_'), R[['coverage']]], axis=1)
    checks.append(('all fractions within [0, 1]', bool(((fr >= 0) & (fr <= 1) | fr.isna()).all().all()), ''))
    section('Consistency checks', '\n'.join(f"[{'OK' if ok else 'FAILED'}] {n}" + (f'  ({d})' if d else '')
                                           for n, ok, d in checks))

    # ---------------- coverage
    cov = R[['stride', 'mode', 'route_id', 'n_obs', 'n_planned', 'coverage', 'termination', 'gt_termination']]
    section('Evaluated trajectory coverage (n_obs of n_planned observations; termination reason)',
            cov.set_index(['stride', 'mode', 'route_id']))

    # ---------------- report-ready quantities
    RS, AS = R[R.stride == stride], A[A.stride == stride]

    def q(mode, col, agg='micro', fmt='{:.3f}'):
        v = AS[(AS['mode'] == mode) & (AS.aggregation == agg)][col]
        return 'n/a' if v.empty or pd.isna(v.iloc[0]) else fmt.format(v.iloc[0])

    rep = []

    def line(label, value):
        rep.append(f'{label + ":":<58}{value}')

    for mm in base + gated + variants:
        x = AS[(AS['mode'] == mm) & (AS.aggregation == 'micro')].iloc[0]
        n = x.n_routes
        rep.append(f'-- {mm} ({x.n_obs} observations on {n} routes) --')
        line(f'Mean {mm} position error', f'{q(mm, "mean_err_m")} m pooled, {q(mm, "mean_err_m", "macro")} m route-mean')
        if policy(mm) in HEADING:
            line('Mean prior (dead-reckoned) position error', f'{q(mm, "mean_prior_err_m")} m pooled')
            line('Mean posterior heading error', f'{q(mm, "mean_est_head_err_deg")} deg pooled')
        for t in a.severe:
            line(f'{mm} severe-error rate (>{t:g} m)', q(mm, f'frac_err_gt{t:g}m'))
        line(f'{mm} invalid-block rate', q(mm, 'frac_invalid'))
        line('Number of routes with invalid-block episodes', f'{x.n_routes_with_invalid_block} of {n}')
        line('Number of routes with persistent localization failure', f'{x.n_routes_persistent_failure} of {n}')
        line('Failure-free routes / localization success', f'{x.n_routes_failure_free} / '
             f'{x.n_routes_localization_success} of {n} (full sequence evaluated on {x.n_routes_complete} of {n})')
        rep.append('')
    others = [m for m in base + gated + variants if m != 'oracle']
    for m in others if 'oracle' in base else []:
        rr = RS[RS['mode'] == m]
        lo, hi = route_bootstrap_ci(rr.mean_diff_vs_oracle_m)
        M = P[(P.stride == stride) & (P['mode'] == m)].merge(
            P[(P.stride == stride) & (P['mode'] == 'oracle')][key + ['position_error_m']], on=key, suffixes=('', '_o'))
        d = M.position_error_m - M.position_error_m_o
        rep.append(f'-- {m} minus oracle, paired at matched (route, step): {len(d)} pairs on {rr.route_id.nunique()} routes --')
        line('Mean paired position-error difference', f'{d.mean():.3f} m pooled, {rr.mean_diff_vs_oracle_m.mean():.3f} m '
             f'route-mean (95% route-bootstrap interval {lo:.3f} to {hi:.3f} m)')
        line('Median paired position-error difference', f'{d.median():.3f} m pooled')
        rep.append('')
    if others and 'oracle' not in base:
        rep.append('paired differences need an oracle run in the same CSV')
    section(f'Report-ready quantities (stride {stride}; pooled = all observations, route-mean = each route weighted '
            f'equally)', '\n'.join(rep))
    if DR in modes_all:                                      # motion propagation only vs visual localization
        rep.clear()
        x = AS[(AS['mode'] == DR) & (AS.aggregation == 'micro')].iloc[0]
        rep.append(f'-- {DR} ({x.n_obs} observations on {x.n_routes} routes) --')
        line('Mean dead-reckoning position error', f'{q(DR, "mean_err_m")} m pooled, {q(DR, "mean_err_m", "macro")} m route-mean')
        line('Final position error', f'{q(DR, "final_err_m", "macro")} m route-mean')
        for t in a.severe:
            line(f'Severe-error rate (>{t:g} m)', q(DR, f'frac_err_gt{t:g}m'))
        line('Invalid-block rate', q(DR, 'frac_invalid'))
        line('Number of routes with persistent localization failure', f'{x.n_routes_persistent_failure} of {x.n_routes}')
        rep.append('')
        D = P[(P.stride == stride) & (P['mode'] == DR)][key + ['position_error_m']]
        for m in [m for m in base + gated if m != DR]:
            M = P[(P.stride == stride) & (P['mode'] == m)].merge(D, on=key, suffixes=('', '_dr'))
            d = M.position_error_m - M.position_error_m_dr
            per = d.groupby(M.route_id).mean()
            lo, hi = route_bootstrap_ci(per)
            rep.append(f'-- {m} minus {DR}, paired at matched (route, step): {len(d)} pairs on {len(per)} routes --')
            line('Mean paired position-error difference', f'{d.mean():.3f} m pooled, {per.mean():.3f} m route-mean '
                 f'(95% route-bootstrap interval {lo:.3f} to {hi:.3f} m)')
            line('Routes where it beats dead reckoning (route mean < 0)', f'{int((per < 0).sum())} of {len(per)}')
            rep.append('')
        section(f'Dead-reckoning-only baseline (stride {stride}; gated-heading with every prediction rejected). '
                f'Negative difference = visual localization more accurate than motion propagation alone', '\n'.join(rep))

    agg_cols = ['n_routes', 'n_obs', 'coverage', 'mean_err_m', 'median_err_m', 'rmse_m', 'p90_err_m', 'p95_err_m',
                'max_err_m', 'final_err_m', 'mean_head_err_deg', 'median_head_err_deg'] + \
               [f'frac_err_gt{t:g}m' for t in a.severe] + ['frac_invalid', 'frac_case1', 'frac_case2', 'frac_case3',
                                                          'frac_case4'] + [c for c in ['mean_diff_vs_oracle_m'] if c in A]
    section('Aggregate metrics (micro = observations pooled, macro = mean over routes)',
            A.set_index(['stride', 'mode', 'aggregation'])[agg_cols])
    rcols = ['n_obs', 'mean_err_m', 'median_err_m', 'rmse_m', 'p90_err_m', 'p95_err_m', 'max_err_m', 'final_err_m',
             'mean_head_err_deg', 'median_head_err_deg'] + [f'frac_err_gt{t:g}m' for t in a.severe] + \
            ['frac_case1', 'frac_case2', 'frac_case3', 'frac_case4', 'frac_inside_block']
    section(f'Per-route errors and block cases (stride {stride})', RS.set_index(['mode', 'route_id'])[rcols])
    dcols = ['n_obs', 'frac_invalid', 'n_valid', 'n_invalid', 'n_valid_to_invalid', 'n_invalid_to_valid',
             'first_invalid_step', 'first_invalid_distance_m', 'n_invalid_episodes', 'mean_invalid_episode_len',
             'longest_invalid_run', 'recovered_after_invalid'] + \
            [c for t in a.severe for c in (f'first_err_gt{t:g}m_step', f'longest_err_gt{t:g}m_run')] + \
            ['longest_failure_run', 'persistent_failure', 'failure_free'] + \
            [c for c in ['n_paired', 'mean_diff_vs_oracle_m', 'median_diff_vs_oracle_m'] if c in R]
    section(f'Failure dynamics per route (stride {stride}; first_* = NaN means it never happened)',
            RS.set_index(['mode', 'route_id'])[dcols])
    if 'mean_prior_err_m' in A:                              # CSVs written before the heading modes lack these
        pcols = ['n_obs', 'mean_prior_err_m', 'mean_err_m', 'mean_head_err_deg', 'mean_prior_head_err_deg',
                 'mean_est_head_err_deg', 'mean_disp_err_m']
        section(f'Prior vs posterior pose (stride {stride}). prior = position the block was selected from '
                f'(heading modes: dead-reckoned pose); posterior = mean_err / est_head_err; mean_head_err = raw '
                f'prediction; disp_err = |estimated - true displacement|; NaN = not applicable',
                AS.set_index(['mode', 'aggregation'])[pcols])
        hd = [m for m in RS['mode'].unique() if policy(m) in HEADING and '[' not in m]
        if hd:
            section(f'Heading propagation per route (stride {stride}; frac_accepted only for gated-heading)',
                    RS[RS['mode'].isin(hd)].set_index(['mode', 'route_id'])[
                        [c for c in pcols + ['final_err_m', 'frac_accepted', 'longest_rejection_run', 'frac_invalid',
                                            'persistent_failure'] if c in RS]])
    if variants:
        ab = [m for m in modes_all if policy(m) in {policy(v) for v in variants}]
        section(f'Implementation ablation (stride {stride}, pooled; diff = paired vs the 128 px / RGB oracle, '
                f'route-bootstrap interval in the report-ready block)',
                AS[(AS.aggregation == 'micro') & AS['mode'].isin(ab)].set_index('mode')[
                    [c for c in ['n_obs', 'mean_err_m', 'median_err_m', 'p95_err_m', 'mean_head_err_deg',
                                 'median_head_err_deg', 'frac_err_gt32m', 'frac_err_gt64m', 'frac_invalid',
                                 'mean_diff_vs_oracle_m'] if c in AS]])

    # ---------------- OOD detection and risk-coverage on closed-loop observations (never pooled with oracle)
    S = P[P.stride == stride]
    curves = {}
    for m in loops:
        G = S[S['mode'] == m].reset_index(drop=True)
        sc, tasks, res = ood_tables(G, a)
        for t, r in res.items():
            section(f'Block-validity detection on {m} observations: {t}', r)
        per = []
        for route, g in G.groupby('route_id'):
            v, i = g.block_case.to_numpy() <= 2, g.block_case.to_numpy() >= 3
            row = dict(route_id=route, n_valid=int(v.sum()), n_invalid=int(i.sum()))
            for k in ('max cosine similarity', 'max softmax prob (model, T=1)'):
                s = sc[k][g.index.to_numpy()]
                row[f'AUROC {k}'] = roc_auc_score(v.astype(int), s) if min(v.sum(), i.sum()) >= a.min_class else np.nan
            per.append(row)
        section(f'Per-route AUROC on {m} observations (NaN = unavailable: fewer than {a.min_class} of a class)',
                pd.DataFrame(per).set_index('route_id'))
        err = G.position_error_m.to_numpy()
        curves[m] = {}
        tab = []
        for t in a.severe:
            bad = err > t
            orders = {k: np.argsort(-sc[k], kind='stable') for k in PLOT_SCORES}
            orders['ideal ranking (sorted by true error)'] = np.argsort(err, kind='stable')
            cv = {k: risk_coverage(o, bad) for k, o in orders.items()}
            curves[m][t] = (cv, bad)
            for k, (c, r) in cv.items():
                tab.append(dict(severe_m=t, score=k, severe_rate=bad.mean(), AURC=r.mean(),
                                **{f'cov@risk<={x:g}': n_at_risk(r, x) / len(r) for x in TARGET_RISK}))
        section(f'Risk-coverage on {m} observations (retrospective ranking of logged predictions, '
                f'not online gating)', pd.DataFrame(tab).set_index(['severe_m', 'score']))

    # ---------------- gated diagnostic
    if gated:
        g_cols = ['n_obs', 'frac_accepted', 'frac_rejected', 'n_inference_calls', 'longest_rejection_run',
                  'raw_mean_err_m', 'raw_final_err_m', 'mean_err_m', 'final_err_m', 'n_invalid', 'frac_invalid'] + \
                 [f'accepted_raw_frac_err_gt{t:g}m' for t in a.severe] + ['persistent_failure']
        section('Confidence-gated diagnostic per route (raw_* = network prediction, mean/final_err = retained '
                'estimate; fallback: gated = zero motion, gated-heading = dead-reckoned prior; threshold '
                'provenance in the header)',
                RS[RS['mode'].isin(gated)].set_index(['mode', 'route_id'])[g_cols])
    if P.stride.nunique() > 1:
        st = A[A.aggregation == 'micro'].set_index(['mode', 'stride'])[
            ['n_obs', 'mean_err_m', 'median_err_m', 'frac_invalid', 'frac_err_gt64m' if 64.0 in a.severe else
             f'frac_err_gt{a.severe[-1]:g}m', 'n_routes_persistent_failure']]
        sp = R.groupby(['mode', 'stride']).mean_spacing_m.mean().rename('mean_spacing_m')
        section('Stride study (pooled; spacing = mean distance between evaluated observations)', st.join(sp))
    lines.append('notes: observations along a route are serially correlated, so routes (not observations) are the '
                 'independent units; intervals resample whole routes. Localization success is not route '
                 'completion: every mode follows the same fixed route.')

    R.to_csv(os.path.join(out, 'route_metrics.csv'), index=False)
    A.to_csv(os.path.join(out, 'aggregate_metrics.csv'), index=False)
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))

    # ---------------- figures
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
    if base:
        fig_trajectories(S, base, out)
        fig_error_vs_distance(S, base, a, out)
        fig_error_by_route(RS, base, out)
        fig_block_validity(S, base, out)
    if loops:
        m = loops[0]                                         # closed-loop if present: the primary distribution
        G = S[S['mode'] == m].reset_index(drop=True)
        sc, tasks, res = ood_tables(G, a)
        fig_confidence_vs_error(G, a, m, out)
        fig_roc(G, sc, tasks, res, m, out)
        fig_risk_coverage(curves, a, out)
    if P.stride.nunique() > 1 and base:
        fig_stride(A, base, out)
    if gated:
        fig_gated(S, out)
    if any(not ok for _, ok, _ in checks):
        print('\nWARNING: consistency checks failed, see summary.txt')
    print(f'\nsaved summary, tables and figures to {out}/')


if __name__ == '__main__':
    main()
