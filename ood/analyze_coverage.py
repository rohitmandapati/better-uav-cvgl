"""Compare invalid-block detectors and localization on Test 1 outputs (eval_shift.py CSVs, test split).

Models (--csv name=path ...):
  released model  an eval_shift.py CSV of the released checkpoint (fp32). Its validation thresholds are
                  calibrated on --a1-train (released-model validation CSVs from `eval_shift.py --split val
                  [--grid]`), restricted to the --calibration distribution: grid (CSVs with shift_tiles),
                  continuous (without) or pooled (both). The A1 similarity-only MLP (coverage_head.py
                  features and settings) is fitted on all --a1-train pairs, as in A1, and applied to the
                  --a1-apply CSV.
  trained model   an `eval_shift.py --extended <run>/<checkpoint>.pth` CSV. The args JSON written next to
                  it names the evaluated checkpoint: best_model.pth -> policy 'unconstrained',
                  best_pose_constrained.pth -> 'pose_constrained'. Thresholds come from that policy's entry
                  in <run>/validation_metrics.json (--val-metrics name=path, same run directory required),
                  at --calibration. --policy name=unconstrained|pose_constrained must agree if given; it is
                  required when the args JSON is missing. The evaluation precision must equal the run's
                  validation precision (eval_shift.py --precision run).

Reports (definitions in coverage_metrics.py; severe = position error > 64 m, each model's own predictions):
  <name>_models.csv     per model: policy, precision, pairs, severe rate, mean position / heading error for
                        unshifted pairs, Case 1, Case 2, Cases 1-2 and all pairs, overlap MAE (overall and
                        by case) for coverage-head models
  <name>_detection.csv  per model and score: AUROC Cases 1-2 vs 3-4 (containment), 2 vs 3, 1 vs 4,
                        AUPR (invalid = positive), AURC, retrospective coverage at risk <= 10% (threshold
                        picked on the test set) and validation-calibrated threshold with its validation and
                        test coverage / risk
  <name>_summary.txt, fig_risk_coverage_<name>.png/.pdf (one panel per model; filter with --plot-models,
                        --plot-scores)

  python ood/analyze_coverage.py --name grid --calibration grid \\
      --csv original=outputs/test1/shift_20261119_165201_grid.csv E4=outputs/test1_models/E4_<job>_best_model/shift_<ts>_grid.csv \\
      --val-metrics E4=outputs/training/E4_<job>/validation_metrics.json \\
      --a1-train outputs/a1/shift_20261206_113831_grid_val.csv outputs/a1/shift_20261206_114540_val.csv \\
      --out outputs/coverage_analysis
"""
import argparse, json, math, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyze_shift import INK, INK2, SERIES, save, style
from coverage_metrics import (CASE_GROUPS, RISK, SEVERE_M, apply_threshold, aupr, auroc, calibrate_threshold,
                              localization, risk_coverage_stats, tie_aware_curve, validity_scores)
from eval_shift import PRECISION

CALIBRATIONS = ('grid', 'continuous', 'pooled')
POLICIES = ('unconstrained', 'pose_constrained')
CHECKPOINT_POLICY = {'best_model.pth': 'unconstrained', 'best_pose_constrained.pth': 'pose_constrained'}
SCORE_ORDER = ('max_softmax', 'max_cosine', 'a1_similarity_mlp', 'fifth_logit', 'coverage_head',
               'adaptive_fifth_logit')                                                    # colour order
# SERIES (5 validated slots) + violet for the adaptive fifth logit; the 6-colour set passes
# validate_palette.js (light mode; contrast WARN on aqua / yellow / pink -> legend and tables)
SCORE_COLOUR = dict(zip(SCORE_ORDER, list(SERIES) + ['#6a4ce2']))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', nargs='+', required=True, help='name=path eval_shift.py test CSVs')
    ap.add_argument('--val-metrics', nargs='*', default=[], help='name=path validation_metrics.json of trained runs')
    ap.add_argument('--policy', nargs='*', default=[], help='name=unconstrained|pose_constrained (checked against '
                                                            'the evaluated checkpoint)')
    ap.add_argument('--a1-train', nargs='*', default=[], help='released-model validation CSVs (eval_shift --split val)')
    ap.add_argument('--a1-apply', default='original', help='CSV name whose similarities come from the released model')
    ap.add_argument('--calibration', choices=CALIBRATIONS, default='pooled', help='validation distribution of the thresholds')
    ap.add_argument('--plot-models', nargs='*', default=None, help='models to plot (default: all)')
    ap.add_argument('--plot-scores', nargs='*', default=None, help=f'scores to plot (default: all of {SCORE_ORDER})')
    ap.add_argument('--name', default='test')
    ap.add_argument('--out', default='outputs/coverage_analysis')
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------------- inputs
def eval_args(csv_path):
    """The args JSON eval_shift.py wrote next to a CSV ({} if absent)."""
    p = csv_path[:-4] + '_args.json' if csv_path.endswith('.csv') else ''
    return json.load(open(p)) if p and os.path.exists(p) else {}


def load_eval(csv_path):
    P = pd.read_csv(csv_path, float_precision='round_trip')
    P['kind'] = np.where((P.shift_x_m == 0) & (P.shift_y_m == 0), 'unshifted', 'shifted')
    return P


def resolve_policy(model, csv_path, val_metrics_path, explicit=None):
    """Checkpoint policy whose thresholds apply to the checkpoint evaluated in csv_path. Checks the explicit
    choice against the evaluated checkpoint, that the thresholds come from the same run, and that the
    evaluation used the run's validation precision."""
    A = eval_args(csv_path)
    ck = A.get('extended') or ''
    inferred = None
    if ck:
        inferred = CHECKPOINT_POLICY.get(os.path.basename(ck))
        if inferred is None:
            raise ValueError(f'{model}: {ck} has no validation thresholds (evaluate best_model.pth or '
                             'best_pose_constrained.pth)')
    if explicit is not None and explicit not in POLICIES:
        raise ValueError(f'{model}: unknown policy {explicit!r}')
    if explicit and inferred and explicit != inferred:
        raise ValueError(f'{model}: --policy {explicit} but {csv_path} evaluated {os.path.basename(ck)} ({inferred})')
    policy = explicit or inferred
    if policy is None:
        raise ValueError(f'{model}: cannot tell which checkpoint {csv_path} evaluated (no eval_shift args JSON); '
                         f'pass --policy {model}=unconstrained|pose_constrained')
    if ck:
        run, vm_run = (os.path.dirname(os.path.abspath(p)) for p in (ck, val_metrics_path))
        if run != vm_run:
            raise ValueError(f'{model}: checkpoint from {run} but validation metrics from {vm_run}')
        cfg = os.path.join(run, 'config.json')
        if os.path.exists(cfg):
            want, got = PRECISION[json.load(open(cfg))['amp_resolved']], A.get('precision_resolved')
            if got != want:
                raise ValueError(f'{model}: test inference in {got}, validation in {want}; '
                                 're-run eval_shift.py --extended with --precision run')
    return policy


def validation_thresholds(metrics, policy, calibration):
    """{score: threshold record} of one checkpoint policy in a validation_metrics.json dict; never falls back
    to the other policy."""
    if policy == 'unconstrained':
        th = metrics.get('thresholds')
    elif policy == 'pose_constrained':
        pc = (metrics.get('checkpoint_policies') or {}).get('pose_constrained')
        if not pc:
            raise ValueError('validation metrics have no pose_constrained policy (only E3/E4/E6 runs do)')
        if not pc.get('satisfied'):
            raise ValueError('no trained epoch satisfied the pose constraints: there is no pose-constrained '
                             'checkpoint and no thresholds')
        th = pc.get('thresholds')
    else:
        raise ValueError(f'unknown policy {policy!r}')
    if not th or calibration not in th:
        raise ValueError(f'no {policy} thresholds for calibration {calibration!r}')
    return th[calibration]


def fit_a1(V):
    from coverage_head import features
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    head = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True,
                                                         max_iter=500, random_state=0))
    head.fit(features(V), (V.case <= 2).astype(int))
    return head


def calibration_subset(V, calibration):
    """Released-model validation pairs of one distribution: grid plans have shift_tiles, continuous ones NaN."""
    grid = V.shift_tiles.notna()
    S = {'grid': V[grid], 'continuous': V[~grid], 'pooled': V}[calibration]
    if not len(S):
        raise ValueError(f'--a1-train has no {calibration} validation pairs')
    return S


def released_thresholds(V, calibration, a1_head=None):
    """Validation-calibrated thresholds of the released model's scores (and the A1 MLP) on --calibration."""
    from coverage_head import features
    S = calibration_subset(V, calibration)
    scores = validity_scores(S)
    if a1_head is not None:
        scores['a1_similarity_mlp'] = a1_head.predict_proba(features(S))[:, 1]
    bad = S.pos_err_m.to_numpy() > SEVERE_M
    return {s: calibrate_threshold(v, bad) for s, v in scores.items()}, len(S)


# ---------------------------------------------------------------------------------- tables
def model_row(model, P, policy, precision):
    L = localization(P)
    row = dict(model=model, policy=policy, precision=precision, pairs=len(P),
               severe_rate=float((P.pos_err_m > SEVERE_M).mean()))
    for g in ('unshifted', 'case1', 'case2', 'case12', 'all'):
        row[f'{g}_pos_err_m'] = L[g]['pos_err_mean_m']
        row[f'{g}_head_err_deg'] = L[g]['head_err_mean_deg']
    if 'overlap_pred' in P:
        err = (P.overlap_pred - P.overlap).abs()
        row['overlap_mae'] = float(err.mean())
        for c in (1, 2, 3, 4):
            row[f'overlap_mae_case{c}'] = float(err[P.case == c].mean()) if (P.case == c).any() else math.nan
    return row


def detection_rows(model, P, scores, thresholds):
    case, bad = P.case.to_numpy(), P.pos_err_m.to_numpy() > SEVERE_M
    rows = []
    for s, v in scores.items():
        row = dict(model=model, score=s, **{f'AUROC_{g}': auroc(v, case, *c) for g, c in CASE_GROUPS.items()},
                   AUPR_invalid=aupr(v, case <= 2, 'invalid'))
        rc = risk_coverage_stats(v, bad)
        row.update(AURC=rc['aurc'], retro_coverage_at_risk=rc['coverage_at_risk'], retro_attainable=rc['attainable'])
        if s in thresholds:
            t = thresholds[s]
            test = apply_threshold(v, bad, t['threshold'])
            row.update(valcal_threshold=t['threshold'], valcal_val_coverage=t['coverage'], valcal_val_risk=t['risk'],
                       valcal_test_coverage=test['coverage'], valcal_test_risk=test['risk'])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------- figure
def plot_risk_coverage(curves, oracles, out, name, models=None, scores=None):
    """One panel per model (all requested models; no truncation), one line per score in a fixed colour per
    score, the model's oracle (sorted by true error) and the risk budget. Returns the figure path stem."""
    models = [m for m in oracles if models is None or m in models]
    scores = [s for s in SCORE_ORDER if scores is None or s in scores]
    colour = SCORE_COLOUR
    ncol = min(4, len(models))
    nrow = math.ceil(len(models) / ncol)
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.9 * nrow + 0.6), sharex=True, sharey=True,
                             squeeze=False)
    for ax, m in zip(axes.flat, models):
        for s in scores:
            if (m, s) in curves:
                cov, risk = curves[(m, s)]
                ax.plot(cov, risk, color=colour[s], lw=1.8, label=s)
        cov, risk = oracles[m]
        ax.plot(cov, risk, color=INK, lw=1.0, ls='--')
        ax.axhline(RISK, color=INK2, lw=1, ls=':')
        ax.set_title(m, color=INK, fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, None)
        style(ax)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('Coverage')
    for ax in axes[:, 0]:
        ax.set_ylabel(f'Risk (error > {SEVERE_M:g} m)')
    handles = [Line2D([], [], color=colour[s], lw=1.8, label=s) for s in scores]
    handles += [Line2D([], [], color=INK, lw=1, ls='--', label='oracle (sorted by true error)'),
                Line2D([], [], color=INK2, lw=1, ls=':', label=f'risk budget {RISK:g}')]
    fig.legend(handles=handles, loc='lower center', ncol=min(len(handles), 4), frameon=False, fontsize=8,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0.6 / (2.9 * nrow + 0.6) + 0.04, 1, 1))
    save(fig, out, f'fig_risk_coverage_{name}')
    return fig


# ---------------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    csvs = dict(item.split('=', 1) for item in args.csv)
    vm_paths = dict(item.split('=', 1) for item in args.val_metrics)
    explicit = dict(item.split('=', 1) for item in args.policy)
    unknown = (set(vm_paths) | set(explicit)) - set(csvs)
    if unknown:
        raise SystemExit(f'--val-metrics / --policy name models without --csv: {sorted(unknown)}')
    a1_head = V = None
    if args.a1_train:
        V = pd.concat([pd.read_csv(p, float_precision='round_trip') for p in args.a1_train], ignore_index=True)
        a1_head = fit_a1(V)

    models, detection, curves, oracles = [], [], {}, {}
    notes = [f'calibration distribution: {args.calibration}; risk = accepted predictions with error > {SEVERE_M:g} m, '
             f'budget {RISK:g}. retro_* = threshold picked on the test set itself (retrospective); valcal_* = '
             'threshold calibrated on validation predictions only, applied to test.', '']
    for model, path in csvs.items():
        P = load_eval(path)
        A = eval_args(path)
        scores = validity_scores(P)
        thresholds, policy = {}, None
        if model in vm_paths:
            policy = resolve_policy(model, path, vm_paths[model], explicit.get(model))
            thresholds = validation_thresholds(json.load(open(vm_paths[model])), policy, args.calibration)
            source = f'{vm_paths[model]} [{policy}]'
        elif A.get('extended') or model in explicit:
            source = 'none (trained checkpoint without --val-metrics)'
        elif V is not None and model == args.a1_apply:
            from coverage_head import features
            scores['a1_similarity_mlp'] = a1_head.predict_proba(features(P))[:, 1]
            thresholds, n = released_thresholds(V, args.calibration, a1_head)
            source = f'--a1-train, {args.calibration} pairs ({n})'
        else:
            source = 'none'
        precision = A.get('precision_resolved', 'fp32' if not A.get('extended') else 'unknown')
        notes.append(f'{model}: {path}  checkpoint {A.get("extended") or A.get("weights", "?")}  precision {precision}'
                     f'  thresholds: {source}')
        models.append(model_row(model, P, policy, precision))
        detection += detection_rows(model, P, scores, thresholds)
        bad = P.pos_err_m.to_numpy() > SEVERE_M
        for s, v in scores.items():
            curves[(model, s)] = tie_aware_curve(v, bad)[:2]
        oracles[model] = tie_aware_curve(-P.pos_err_m.to_numpy(), bad)[:2]

    M, D = pd.DataFrame(models), pd.DataFrame(detection)
    M.to_csv(f'{args.out}/{args.name}_models.csv', index=False)
    D.to_csv(f'{args.out}/{args.name}_detection.csv', index=False)
    pd.set_option('display.width', 250)
    loc_cols = ['unshifted_pos_err_m', 'unshifted_head_err_deg', 'case1_pos_err_m', 'case1_head_err_deg',
                'case2_pos_err_m', 'case2_head_err_deg', 'case12_pos_err_m', 'severe_rate']
    loc_cols += [c for c in ('overlap_mae',) if c in M]
    lines = notes + ['', '== localization and overlap (test) ==', M.set_index('model')[loc_cols].round(3).to_string(),
                     '', '== detection (test) ==', D.set_index(['model', 'score']).round(3).to_string()]
    open(f'{args.out}/{args.name}_summary.txt', 'w').write('\n'.join(lines))
    print('\n'.join(lines))
    plot_risk_coverage(curves, oracles, args.out, args.name, args.plot_models, args.plot_scores)
    return M, D


if __name__ == '__main__':
    main()
