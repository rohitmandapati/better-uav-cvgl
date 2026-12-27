"""Metrics, thresholds and figures for the Boston-CVGL runs of eval_boston.py (CPU).

  python ood/analyze_boston.py --out outputs/boston_cvgl

Reads <out>/<SY|CY>/<val|test>/<model>/{grid,continuous}.csv; writes to <out>/analysis/:
  summary_test.csv        one row per benchmark and model, primary score only, next to the Bearing-UAV-90K values
  detection_test.csv      one row per benchmark, distribution, model and score
  localization_test.csv   position / heading errors: unshifted, Cases 1-4, Cases 1-2, all
  curves_test.csv.gz      risk-coverage curves of the primary scores
  thresholds.json         every acceptance threshold and where it was calibrated
  bearing90k_reference.csv   the same metrics from the saved Bearing-UAV-90K test CSVs (outputs/test1_models)
  summary.txt, fig_risk_coverage_<benchmark>_<distribution>, fig_tradeoff, fig_sy_vs_cy (.png / .pdf)

Metric definitions are those of coverage_metrics.py (severe = position error > 64 m, budget 10 %).
Thresholds:
  transfer_*  calibrated on Bearing-UAV-90K validation predictions (validation_metrics.json of each model),
              applied unchanged. The released model's softmax / cosine thresholds are taken from E2, whose
              pose path is the released network (identical weights; fp16 instead of fp32).
  recal_*     calibrated on the Boston validation split of the same benchmark and distribution.
Test data never set a threshold, except retro_coverage_at_risk, which is retrospective by definition.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from analyze_coverage import CHECKPOINT_POLICY, detection_rows, plot_risk_coverage, validation_thresholds
from analyze_shift import INK, INK2, SERIES, save, style
from coverage_metrics import (SEVERE_M, apply_threshold, aupr, calibrate_threshold, localization, tie_aware_curve,
                              validity_scores)
from eval_boston import CHECKPOINT, MODELS

DISTS = ('grid', 'continuous')
PRIMARY = {'original': 'max_cosine', 'E1': 'fifth_logit', 'E2': 'coverage_head', 'E3': 'fifth_logit',
           'E4': 'coverage_head', 'E5': 'max_cosine', 'E6': 'coverage_head', 'E7': 'adaptive_fifth_logit',
           'E8': 'adaptive_fifth_logit', 'E9': 'adaptive_fifth_logit', 'E9-C': 'adaptive_fifth_logit',
           'E10': 'adaptive_fifth_logit'}
FAMILY = {'original': 'pretrained', 'E1': 'frozen', 'E2': 'frozen', 'E7': 'frozen', 'E3': 'fine-tuned',
          'E4': 'fine-tuned', 'E5': 'fine-tuned', 'E6': 'fine-tuned', 'E8': 'fine-tuned', 'E9': 'selective pose',
          'E9-C': 'selective pose', 'E10': 'selective pose'}
FAMILY_STYLE = {'pretrained': (INK, 's'), 'frozen': (SERIES[0], 'o'), 'fine-tuned': (SERIES[1], '^'),
                'selective pose': (SERIES[2], 'D')}
GROUPS = ('unshifted', 'case1', 'case2', 'case3', 'case4', 'case12', 'all')
KEY = ['sample', 'row', 'origin_x', 'origin_y', 'case']


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='outputs/boston_cvgl', help='output directory of eval_boston.py')
    ap.add_argument('--released', default='models/released')
    ap.add_argument('--bearing-csvs', default='outputs/test1_models', help='saved Bearing-UAV-90K test predictions')
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------------- inputs
def load_runs(out):
    """{(benchmark, split, model, dist): table}, checked to hold identical pairs for all models."""
    runs, ref = {}, {}
    for f in sorted(Path(out).glob('*/*/*/run.json')):
        b, split, m = f.parts[-4:-1]
        if b not in ('SY', 'CY') or m not in MODELS:
            continue
        for dist in DISTS:
            P = pd.read_csv(f.parent / f'{dist}.csv', float_precision='round_trip')
            k = ref.setdefault((split, dist), P[KEY])
            if not k.equals(P[KEY]):
                raise ValueError(f'{f.parent}/{dist}.csv holds other pairs than the first model read')
            runs[b, split, m, dist] = P
    if not runs:
        raise SystemExit(f'no finished runs under {out}')
    return runs


def transfer_thresholds(model, released, dist):
    """Thresholds calibrated on Bearing-UAV-90K validation, for the evaluated checkpoint's policy."""
    src = 'E2' if model == 'original' else model
    path = Path(released) / src / 'validation_metrics.json'
    policy = CHECKPOINT_POLICY[CHECKPOINT.get(src, 'best_model.pth')]
    th = validation_thresholds(json.loads(path.read_text()), policy, dist)
    if model == 'original':
        th = {s: th[s] for s in ('max_softmax', 'max_cosine')}
    return {s: dict(t, source=f'{path} [{policy}, {dist}]') for s, t in th.items()}


# ---------------------------------------------------------------------------------- tables
def by_group(P):
    L = localization(P)
    for c in (3, 4):
        g = P[P.case == c]
        L[f'case{c}'] = dict(n=len(g), pos_err_mean_m=g.pos_err_m.mean(), pos_err_median_m=g.pos_err_m.median(),
                             head_err_mean_deg=g.head_err_deg.mean(), head_err_median_deg=g.head_err_deg.median(),
                             severe_rate=(g.pos_err_m > SEVERE_M).mean() if len(g) else math.nan)
    return L


def analyse(P, model, V=None, transfer=None):
    """(detection rows, localization by group, recalibrated thresholds) of one test table; V = Boston val."""
    bad, scores, recal = P.pos_err_m.to_numpy() > SEVERE_M, validity_scores(P), {}
    if V is not None:
        vb = V.pos_err_m.to_numpy() > SEVERE_M
        recal = {s: calibrate_threshold(v, vb) for s, v in validity_scores(V).items()}
    rows = detection_rows(model, P, scores, recal)
    for r in rows:
        s = r['score']
        r['primary'] = s == PRIMARY[model]
        r['invalid_fraction'] = float((P.case > 2).mean())
        r['AUPR_valid'] = aupr(scores[s], P.case.to_numpy() <= 2, 'valid')
        if transfer and s in transfer:
            t = transfer[s]
            a = apply_threshold(scores[s], bad, t['threshold'])
            r.update(transfer_threshold=t['threshold'], transfer_source_val_coverage=t['coverage'],
                     transfer_source_val_risk=t['risk'], transfer_test_coverage=a['coverage'],
                     transfer_test_risk=a['risk'])
    rows = [{k.replace('valcal_', 'recal_'): v for k, v in r.items()} for r in rows]
    return rows, by_group(P), recal


def bearing_reference(csv_dir, cache):
    """The same metrics on the saved Bearing-UAV-90K test predictions; the released model's row comes from E2's CSV
    (frozen released network, fp16), because its own CSV is not in the repository."""
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for m in MODELS:
        src = 'E2' if m == 'original' else m.split('-')[0]
        ck = Path(CHECKPOINT.get(m, 'best_model.pth')).stem
        dirs = [d for d in sorted(Path(csv_dir).glob(f'{src}_*_{ck}'))]
        for dist in DISTS:
            files = [f for d in dirs for f in sorted(d.glob('shift_*.csv')) if f.stem.endswith('_grid') == (dist == 'grid')]
            if not files:
                continue
            P = pd.read_csv(files[-1])
            P['kind'] = np.where((P.shift_x_m == 0) & (P.shift_y_m == 0), 'unshifted', 'shifted')
            if m == 'original':
                P = P.drop(columns=['containment_logit', 'p_contained', 'overlap_pred'])
            det, loc, _ = analyse(P, m)
            r = next(r for r in det if r['primary'])
            rows.append(dict(model=m, dist=dist, source=str(files[-1]),
                             **{k: r[k] for k in ('score', 'AUROC_C12_vs_C34', 'AUROC_C2_vs_C3', 'AUPR_invalid', 'AURC',
                                                  'retro_coverage_at_risk')},
                             pos_err_m=loc['unshifted']['pos_err_mean_m'], head_err_deg=loc['unshifted']['head_err_mean_deg']))
    R = pd.DataFrame(rows)
    if len(R):
        R.to_csv(cache, index=False)
    return R


def summary_table(D, L, ref):
    rows = []
    prim = D[D.primary].set_index(['benchmark', 'model', 'dist'])
    unsh = L[(L.group == 'unshifted') & (L.dist == 'grid')].set_index(['benchmark', 'model'])
    R = ref.set_index(['model', 'dist']) if len(ref) else None
    for b, m in unsh.index:
        r = dict(benchmark=b, model=m, score=PRIMARY[m], n_obs=int(unsh.loc[(b, m), 'n']),
                 unshifted_pos_err_m=unsh.loc[(b, m), 'pos_err_mean_m'],
                 unshifted_head_err_deg=unsh.loc[(b, m), 'head_err_mean_deg'])
        for dist in DISTS:
            d = prim.loc[(b, m, dist)]
            r.update({f'{dist}_{k}': d.get(c, math.nan) for k, c in dict(
                AUROC='AUROC_C12_vs_C34', C2_vs_C3='AUROC_C2_vs_C3', AUPR='AUPR_invalid', AURC='AURC',
                cov10='retro_coverage_at_risk', transfer_cov='transfer_test_coverage', transfer_risk='transfer_test_risk',
                recal_cov='recal_test_coverage', recal_risk='recal_test_risk').items()})
            if R is not None and (m, dist) in R.index:
                r[f'B90K_{dist}_AUROC'] = R.loc[(m, dist), 'AUROC_C12_vs_C34']
                r['B90K_pos_err_m'], r['B90K_head_err_deg'] = R.loc[(m, dist), 'pos_err_m'], R.loc[(m, dist), 'head_err_deg']
        rows.append(r)
    S = pd.DataFrame(rows)
    S['_o'] = S.model.map(MODELS.index)
    return S.sort_values(['benchmark', '_o'], ascending=[False, True]).drop(columns='_o').reset_index(drop=True)


# ---------------------------------------------------------------------------------- figures
def spread(y, gap):
    """Positions as close as possible to y (sorted), at least `gap` apart."""
    y = np.asarray(y, float)
    order, out = np.argsort(y), y.copy()
    for _ in range(200):
        z = out[order]
        push = np.maximum(gap - np.diff(z), 0) / 2
        if push.max(initial=0) < 1e-6:
            break
        z[:-1] -= push; z[1:] += push
        out[order] = z
    return out


def plot_tradeoff(S, out, n_obs):
    bs_ = [b for b in ('SY', 'CY') if (S.benchmark == b).any()]
    y = (S.grid_AUROC + S.continuous_AUROC) / 2
    pad = 0.08 * max(y.max() - y.min(), 0.05)
    fig, axes = plt.subplots(1, len(bs_), figsize=(4.9 * len(bs_), 4.2), sharex=True, sharey=True, squeeze=False)
    xr = max(S.unshifted_pos_err_m.max() - S.unshifted_pos_err_m.min(), 1)
    for ax, b in zip(axes[0], bs_):
        T = S[S.benchmark == b].assign(y=y)
        lab = spread(T.y.to_numpy(), (y.max() - y.min() + 2 * pad) * 0.05)
        for (_, r), ly in zip(T.iterrows(), lab):
            col, mk = FAMILY_STYLE[FAMILY[r.model]]
            ax.scatter(r.unshifted_pos_err_m, r.y, s=48, color=col, marker=mk, edgecolor='white', lw=0.8, zorder=3)
            ax.annotate(r.model, (r.unshifted_pos_err_m, r.y), xytext=(r.unshifted_pos_err_m + 0.05 * xr, ly),
                        fontsize=8, color=INK, va='center',
                        arrowprops=dict(arrowstyle='-', color=INK2, lw=0.5, shrinkA=0, shrinkB=4))
        ax.set_title(f'Boston-{b} test ({n_obs} observations)', fontsize=10, color=INK)
        ax.set_xlabel('Unshifted position error (m), lower is better')
        ax.set_xlim(S.unshifted_pos_err_m.min() - 0.08 * xr, S.unshifted_pos_err_m.max() + 0.25 * xr)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        style(ax)
    axes[0, 0].set_ylabel('AUROC valid vs invalid block\n(mean of grid and continuous)')
    used = [f for f in FAMILY_STYLE if f in set(S.model.map(FAMILY))]
    fig.legend(handles=[Line2D([], [], ls='', marker=FAMILY_STYLE[f][1], color=FAMILY_STYLE[f][0], label=f) for f in used],
               loc='lower center', ncol=len(used), frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, 'fig_tradeoff')


def plot_sy_cy(S, out, n_obs):
    """One row per model, one panel per metric: Bearing-UAV-90K reference, Boston-SY, Boston-CY."""
    panels = [('grid_AUROC', 'B90K_grid_AUROC', 'AUROC, grid'),
              ('continuous_AUROC', 'B90K_continuous_AUROC', 'AUROC, continuous'),
              ('unshifted_pos_err_m', 'B90K_pos_err_m', 'Unshifted position error (m)'),
              ('unshifted_head_err_deg', 'B90K_head_err_deg', 'Unshifted heading error (deg)')]
    models = [m for m in MODELS if m in set(S.model)]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 0.32 * len(models) + 1.6), sharey=True)
    ser = [('90K', 'Bearing-UAV-90K test (reference)', INK2, 's'), ('SY', 'Boston-SY', SERIES[0], 'o'),
           ('CY', 'Boston-CY', SERIES[1], '^')]
    for ax, (col, refcol, title) in zip(axes, panels):
        for i, m in enumerate(models):
            T = S[S.model == m].set_index('benchmark')
            v = {b: T.loc[b, col] for b in T.index}
            if refcol in T and np.isfinite(T[refcol].iloc[0]):
                v['90K'] = T[refcol].iloc[0]
            ax.plot([min(v.values()), max(v.values())], [i, i], color=INK2, lw=0.8, alpha=0.5, zorder=1)
            for b, _, c, mk in ser:
                if b in v:
                    ax.scatter(v[b], i, s=42, color=c, marker=mk, edgecolor='white', lw=0.8, zorder=3)
        ax.set_title(title, fontsize=9.5, color=INK)
        style(ax)
    axes[0].set_yticks(range(len(models)), models)
    axes[0].set_ylim(len(models) - 0.5, -0.5)
    fig.legend(handles=[Line2D([], [], ls='', marker=mk, color=c, label=l) for _, l, c, mk in ser],
               loc='lower center', ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(f'Boston test split: {n_obs} observations', fontsize=9, color=INK2, x=0.99, ha='right')
    fig.tight_layout(rect=(0, 0.25 / (0.32 * len(models) + 1.6) + 0.03, 1, 1))
    save(fig, out, 'fig_sy_vs_cy')


# ---------------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out) / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.out)
    det, loc, thresholds, curve_rows, missing = [], [], {}, [], []
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
    n_obs = 0
    for b in ('SY', 'CY'):
        models = [m for m in MODELS if (b, 'test', m, 'grid') in runs]
        for dist in DISTS if models else ():
            curves, oracles = {}, {}
            for m in models:
                P, V = runs[b, 'test', m, dist], runs.get((b, 'val', m, dist))
                if V is None:
                    missing.append(f'{m} Boston-{b}')
                elif set(P.obs_id) & set(V.obs_id) or set(P.region_id) & set(V.region_id):
                    raise ValueError('validation and test share observations or regions')
                tr = transfer_thresholds(m, args.released, dist)
                rows, groups, recal = analyse(P, m, V, tr)
                n_obs = P['sample'].nunique()
                det += [dict(benchmark=b, dist=dist, n_obs=n_obs, pairs=len(P), **r) for r in rows]
                loc += [dict(benchmark=b, dist=dist, model=m, group=g, **groups[g]) for g in GROUPS]
                thresholds[f'{b}/{dist}/{m}'] = dict(transfer=tr, recalibrated_on_boston_val=recal)
                bad = P.pos_err_m.to_numpy() > SEVERE_M
                for s, v in validity_scores(P).items():
                    curves[m, s] = tie_aware_curve(v, bad)[:2]
                oracles[m] = tie_aware_curve(-P.pos_err_m.to_numpy(), bad)[:2]
                c, r = curves[m, PRIMARY[m]]
                curve_rows.append(pd.DataFrame(dict(benchmark=b, dist=dist, model=m, score=PRIMARY[m], coverage=c, risk=r)))
            plot_risk_coverage(curves, oracles, str(out), f'{b}_{dist}', scores={s for _, s in curves})
    if not det:
        raise SystemExit('no finished test runs')
    D, L = pd.DataFrame(det), pd.DataFrame(loc)
    ref = bearing_reference(args.bearing_csvs, out / 'bearing90k_reference.csv')
    S = summary_table(D, L, ref)
    D.to_csv(out / 'detection_test.csv', index=False)
    L.to_csv(out / 'localization_test.csv', index=False)
    S.to_csv(out / 'summary_test.csv', index=False)
    pd.concat(curve_rows).to_csv(out / 'curves_test.csv.gz', index=False)
    (out / 'thresholds.json').write_text(json.dumps(thresholds, indent=2))
    plot_tradeoff(S, str(out), n_obs)
    plot_sy_cy(S, str(out), n_obs)

    pd.set_option('display.width', 250, 'display.max_columns', 50)
    lines = [f'Boston-CVGL zero-shot evaluation, test split: {n_obs} observations per benchmark.']
    if n_obs < 1000:
        lines.append('SMALL SAMPLE: pipeline check only. Do not compare models or draw conclusions from these numbers.')
    if missing:
        lines.append(f'No Boston validation runs (no recal_*): {sorted(set(missing))}')
    lines.append('transfer = thresholds from Bearing-UAV-90K validation; recal = from Boston validation; cov10 = retrospective '
                 'coverage at 10 % risk (picked on test); B90K = Bearing-UAV-90K test split.')
    cols = [c for c in S if c.startswith('B90K') or 'pos_err' in c or 'head_err' in c]
    lines += ['', '== localization (unshifted) ==', S.set_index(['benchmark', 'model'])[
        [c for c in cols if 'err' in c]].round(3).to_string()]
    for dist in DISTS:
        c = ['score'] + [c for c in S if c.startswith(dist)] + [c for c in S if c == f'B90K_{dist}_AUROC']
        lines += ['', f'== detection, {dist} shifts (primary score) ==', S.set_index(['benchmark', 'model'])[c].round(3).to_string()]
    T = L[L.group.isin(GROUPS[:5])].pivot_table(index=['benchmark', 'dist', 'model'], columns='group',
                                               values=['pos_err_mean_m', 'head_err_mean_deg'], sort=False)
    lines += ['', '== mean errors by case ==', T.round(2).to_string()]
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return S


if __name__ == '__main__':
    main()
