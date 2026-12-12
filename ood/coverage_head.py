"""A1: coverage head on raw tile similarities ("is the UAV in this block?").

Trains small classifiers on shifted pairs from the VALIDATION split and evaluates them on the
TEST split, against the Test 1 baselines (max cosine similarity, max softmax probability).
The model weights are frozen; the head only reads the four raw (pre-softmax) cosine
similarities that eval_shift.py logs, so no GPU is needed here.

Why the validation split: the model was trained on the training split, so its similarities
there are likely higher than on unseen images; a head fit on them could be miscalibrated.

  features : the four similarities sorted high->low, their mean and standard deviation
             (order-invariant, so the head cannot memorize which tile is which);
             --features both adds the same six for Bearing-UAV's similarities bsim1..bsim4
             (CSVs from dino_scores.py), and a 'max cosine similarity (Bearing-UAV)' row
  label    : valid block = Case 1-2 (UAV position inside the block), invalid = Case 3-4
  heads    : logistic regression, small MLP (scikit-learn), both on standardized features

Metrics on each test CSV (same definitions as analyze_shift.py / severe_error.py):
  AUROC for C1-2 vs C3-4, C2 vs C3, C1 vs C4 (positive = valid);
  AURC and coverage at risk <= r, risk = accepted predictions with error > --severe m;
  'val-calibrated': threshold chosen on the validation pairs for risk <= r, then applied
  to test (reports the test coverage and test risk that threshold actually gives).

Run from better-uav-cvgl/ (CPU, about a minute):
  python ood/coverage_head.py \
      --train outputs/a1/shift_XXXX_grid_val.csv outputs/a1/shift_XXXX_val.csv \
      --test grid=outputs/test1/shift_20261119_165201_grid.csv \
             continuous=outputs/test1/shift_20261119_151202.csv \
      --out outputs/a1/head
Outputs: <out>/summary.txt, <out>/scores_<name>.csv, <out>/fig_risk_coverage_<name>.png/.pdf
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from analyze_shift import style, save, SERIES, INK, INK2
from severe_error import risk_coverage, n_at_risk

BASE = ['max softmax prob (model, T=1)', 'max cosine similarity']
HEADS = ['coverage head: logistic', 'coverage head: MLP']


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', nargs='+', required=True, help='validation-split CSVs from eval_shift.py')
    ap.add_argument('--test', nargs='+', required=True, help='name=path pairs, test-split CSVs')
    ap.add_argument('--out', default='outputs/a1/head')
    ap.add_argument('--severe', type=float, default=64.0, help='severe error threshold (m)')
    ap.add_argument('--risk', type=float, default=0.10, help='risk budget for coverage')
    ap.add_argument('--features', choices=['sims', 'both'], default='sims',
                    help='sims: sim1..sim4 only; both: also bsim1..bsim4 (dino_scores.py CSVs)')
    return ap.parse_args()


def features(P, kind='sims'):
    groups = ['sim'] + (['bsim'] if kind == 'both' else [])
    out = []
    for g in groups:
        S = np.sort(P[[f'{g}{k}' for k in range(1, 5)]].to_numpy(), axis=1)[:, ::-1]
        out += [S, S.mean(1), S.std(1)]
    return np.column_stack(out)


def scores(P, heads, kind='sims'):
    S = P[['sim1', 'sim2', 'sim3', 'sim4']].to_numpy()
    out = {BASE[0]: P.max_prob.to_numpy(), BASE[1]: S.max(1)}
    if kind == 'both':
        out['max cosine similarity (Bearing-UAV)'] = P[['bsim1', 'bsim2', 'bsim3', 'bsim4']].to_numpy().max(1)
    X = features(P, kind)
    for name, h in heads.items():
        out[name] = h.predict_proba(X)[:, 1]
    return out


def auroc(s, case, pos, neg):
    m = np.isin(case, pos + neg)
    return roc_auc_score(np.isin(case[m], pos), s[m])


def calibrated_threshold(s, bad, r):
    """Lowest score threshold whose accepted set keeps risk <= r on these (validation) pairs."""
    order = np.argsort(-s, kind='stable')
    k = n_at_risk(risk_coverage(order, bad)[1], r)
    return np.inf if k == 0 else s[order[k - 1]]


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    tr = pd.concat([pd.read_csv(f) for f in args.train], ignore_index=True)
    X, y = features(tr, args.features), (tr.case.to_numpy() <= 2).astype(int)
    heads = {
        HEADS[0]: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        HEADS[1]: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16),
                                early_stopping=True, max_iter=500, random_state=0)),
    }
    for h in heads.values():
        h.fit(X, y)

    sc_tr = scores(tr, heads, args.features)
    bad_tr = tr.pos_err_m.to_numpy() > args.severe
    thr = {n: calibrated_threshold(s, bad_tr, args.risk) for n, s in sc_tr.items()}
    r = args.risk
    lines = [f'train (validation split): {", ".join(args.train)}   pairs: {len(tr)}   '
             f'valid fraction: {y.mean():.3f}',
             f'features: sorted raw similarities (4), mean, std'
             + (' for sim and for bsim (Bearing-UAV)' if args.features == 'both' else '')
             + '   label: valid = Case 1-2', '',
             f'risk = accepted predictions with error > {args.severe:g} m; '
             f'cov@risk<={r:g} uses thresholds picked on the test set (as in Table 1);',
             f'val-calibrated uses thresholds picked on the validation pairs, applied to test', '']

    for item in args.test:
        name, path = item.split('=', 1)
        P = pd.read_csv(path)
        case = P.case.to_numpy()
        err = P.pos_err_m.to_numpy()
        bad = err > args.severe
        sc = scores(P, heads, args.features)
        orders = {n: np.argsort(-s, kind='stable') for n, s in sc.items()}
        orders['oracle (sort by true error)'] = np.argsort(err, kind='stable')
        rows = []
        for n, o in orders.items():
            cov, risk = risk_coverage(o, bad)
            row = dict(score=n, AURC=risk.mean(), **{f'cov@risk<={r:g}': n_at_risk(risk, r) / len(risk)})
            if n in sc:
                s = sc[n]
                row.update({'AUROC C1-2 vs C3-4': auroc(s, case, [1, 2], [3, 4]),
                            'AUROC C2 vs C3': auroc(s, case, [2], [3]),
                            'AUROC C1 vs C4': auroc(s, case, [1], [4])})
                acc = s >= thr[n]
                row['val-cal coverage'] = acc.mean()
                row['val-cal risk'] = bad[acc].mean() if acc.any() else np.nan
            rows.append(row)
        tab = pd.DataFrame(rows).set_index('score')
        cols = ['AUROC C1-2 vs C3-4', 'AUROC C2 vs C3', 'AUROC C1 vs C4', f'cov@risk<={r:g}', 'AURC',
                'val-cal coverage', 'val-cal risk']
        pd.set_option('display.width', 220)
        good = 1 - bad.mean()
        lines += [f'== test: {name} ({path})   pairs: {len(P)}   severe rate {bad.mean():.3f}   '
                  f'max useful coverage {good:.3f} ==', tab[cols].round(3).to_string(), '']
        pd.DataFrame({k: v for k, v in sc.items()} | {'case': case, 'pos_err_m': err}).to_csv(
            f'{args.out}/scores_{name}.csv', index=False)

        plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        for n, col in zip(BASE + HEADS, SERIES):
            cov, risk = risk_coverage(orders[n], bad)
            ax.plot(cov, risk, color=col, lw=2, label=f'{n} (AURC {risk.mean():.3f})')
        cov, risk = risk_coverage(orders['oracle (sort by true error)'], bad)
        ax.plot(cov, risk, color=INK, lw=1.2, ls='--', label=f'oracle (AURC {risk.mean():.3f})')
        ax.axhline(bad.mean(), color=INK2, lw=1.2, ls=':', label=f'random gate ({bad.mean():.3f})')
        ax.set_xlim(0, 1); ax.set_ylim(0, None)
        ax.set_xlabel('Coverage (fraction of predictions accepted)')
        ax.set_ylabel(f'Risk (error > {args.severe:g} m)')
        style(ax)
        ax.legend(fontsize=7.5, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.16))
        fig.tight_layout(); save(fig, args.out, f'fig_risk_coverage_{name}')

    with open(f'{args.out}/summary.txt', 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))
    print(f'\nsaved summary, scores and figures to {args.out}/')


if __name__ == '__main__':
    main()
