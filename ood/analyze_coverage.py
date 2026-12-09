"""Compare invalid-block detectors on Test 1 outputs (eval_shift.py CSVs, test split).

For each model CSV (the released model, or a train_coverage.py checkpoint run with
`eval_shift.py --extended`): the baseline scores max softmax probability and max cosine similarity
computed from that model's own similarities, plus its detector scores (fifth logit, coverage head);
optionally the A1 similarity-only MLP (ood/coverage_head.py features), fitted on the validation
CSVs given with --a1-train and applied to the CSV named by --a1-apply (its similarities must come
from the released model). Metrics (definitions in coverage_metrics.py): AUROC (Cases 1-2 vs 3-4,
2 vs 3, 1 vs 4), AUPR with the invalid block as positive class, AURC and coverage at risk <= 10%
picked on the test set itself (retrospective), and the test coverage / risk of a threshold
calibrated on validation predictions only:
  trained models  thresholds in <run>/validation_metrics.json (--val-metrics name=path)
  released model  thresholds calibrated on the --a1-train validation CSVs
Severe error = position error > 64 m, using each model's own predictions.

  python ood/analyze_coverage.py --name grid \
      --csv original=outputs/test1/shift_20261119_165201_grid.csv e2=outputs/test1_models/e2/shift_X_grid.csv \
      --val-metrics e2=outputs/training/e2/validation_metrics.json \
      --a1-train outputs/a1/shift_20261206_113831_grid_val.csv outputs/a1/shift_20261206_114540_val.csv \
      --calibration grid --out outputs/coverage_analysis
Outputs: <out>/<name>_summary.txt, <name>_metrics.csv, fig_risk_coverage_<name>.png/.pdf
"""
import argparse, json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_shift import INK, INK2, SERIES, save, style
from coverage_metrics import (CASE_GROUPS, RISK, SEVERE_M, apply_threshold, aupr, auroc, calibrate_threshold,
                              risk_coverage_stats, tie_aware_curve, validity_scores)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', nargs='+', required=True, help='name=path eval_shift.py test CSVs')
    ap.add_argument('--val-metrics', nargs='*', default=[], help='name=path validation_metrics.json of trained runs')
    ap.add_argument('--a1-train', nargs='*', default=[], help='released-model validation CSVs (eval_shift --split val)')
    ap.add_argument('--a1-apply', default='original', help='CSV name whose similarities come from the released model')
    ap.add_argument('--calibration', default='pooled', help="validation set of the thresholds: pooled, grid or continuous")
    ap.add_argument('--name', default='test')
    ap.add_argument('--out', default='outputs/coverage_analysis')
    return ap.parse_args()


def fit_a1(paths):
    from coverage_head import features
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    V = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    head = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True,
                                                         max_iter=500, random_state=0))
    head.fit(features(V), (V.case <= 2).astype(int))
    return head, V


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    csvs = dict(item.split('=', 1) for item in args.csv)
    vm = {k: json.load(open(v)) for k, v in (item.split('=', 1) for item in args.val_metrics)}
    a1 = fit_a1(args.a1_train) if args.a1_train else None
    rows, curves, lines = [], {}, [f'risk = accepted predictions with error > {SEVERE_M:g} m; budget {RISK:g}; '
                                   f'thresholds calibrated on validation ({args.calibration}) and applied to test', '']
    for model, path in csvs.items():
        P = pd.read_csv(path)
        case, bad = P.case.to_numpy(), P.pos_err_m.to_numpy() > SEVERE_M
        scores = validity_scores(P)
        thresholds = {}
        if model in vm:
            thresholds = vm[model]['thresholds'][args.calibration]
        if a1 is not None and model == args.a1_apply:
            from coverage_head import features
            head, V = a1
            scores['a1_similarity_mlp'] = head.predict_proba(features(P))[:, 1]
            Vs = dict(validity_scores(V), a1_similarity_mlp=head.predict_proba(features(V))[:, 1])
            Vbad = V.pos_err_m.to_numpy() > SEVERE_M
            thresholds = {s: calibrate_threshold(v, Vbad) for s, v in Vs.items()}
        for s, v in scores.items():
            row = dict(model=model, score=s, **{f'AUROC {g}': auroc(v, case, *c) for g, c in CASE_GROUPS.items()},
                       AUPR_invalid=aupr(v, case <= 2, 'invalid'))
            row.update({k: val for k, val in risk_coverage_stats(v, bad).items() if k != 'attainable'})
            if s in thresholds:
                t = thresholds[s]
                row.update(val_threshold=t['threshold'], val_coverage=t['coverage'], val_risk=t['risk'],
                           **{f'test_{k}': val for k, val in apply_threshold(v, bad, t['threshold']).items()})
            rows.append(row)
            curves[f'{model}: {s}'] = tie_aware_curve(v, bad)[:2]
        unshifted = P.d_m == 0
        lines.append(f'{model}: {path}  pairs {len(P)}  severe rate {bad.mean():.3f}  unshifted pos err '
                     f'{P.pos_err_m[unshifted].mean():.2f} m  Cases 1-2 pos err {P.pos_err_m[case <= 2].mean():.2f} m')
    T = pd.DataFrame(rows)
    T.to_csv(f'{args.out}/{args.name}_metrics.csv', index=False)
    pd.set_option('display.width', 250)
    lines += ['', T.set_index(['model', 'score']).round(3).to_string()]
    open(f'{args.out}/{args.name}_summary.txt', 'w').write('\n'.join(lines))
    print('\n'.join(lines))

    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    keep = [k for k in curves if not k.endswith('max_softmax')][:len(SERIES)]
    for k, col in zip(keep, SERIES):
        cov, risk = curves[k]
        ax.plot(cov, risk, color=col, lw=2, label=f'{k} (AURC {risk.mean():.3f})')
    ax.axhline(RISK, color=INK2, lw=1, ls=':', label=f'risk budget {RISK:g}')
    ax.set_xlim(0, 1); ax.set_ylim(0, None)
    ax.set_xlabel('Coverage (fraction of predictions accepted)')
    ax.set_ylabel(f'Risk (error > {SEVERE_M:g} m)', color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    save(fig, args.out, f'fig_risk_coverage_{args.name}')


if __name__ == '__main__':
    main()
