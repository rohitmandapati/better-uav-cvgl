"""Validation metrics for invalid-block detectors and localization (shared by train_coverage.py
and analyze_coverage.py).

Conventions (same as Test 1, eval_shift.py / analyze_shift.py / severe_error.py):
  pos_err_m    = |pred - true| in normalized units x 32 m
  head_err_deg = angle between the predicted and true (cos, sin) vectors
  severe       = pos_err_m > 64 m (one tile)
  validity score: higher = more confident the block is valid (UAV inside, Cases 1-2)
    max_softmax   max of the 4-way softmax of the raw similarities (T = 1)
    max_cosine    max raw cosine similarity
    fifth_logit   validity log-odds logsumexp(s_1..s_4) - b = log((1 - p_invalid) / p_invalid);
                  same ranking as 1 - p_invalid, without float saturation ties
    adaptive_fifth_logit  same definition with the observation-dependent s_5(x) in place of b
                  (column adaptive_fifth_valid_logit)
    coverage_head containment logit; same ranking as sigmoid(logit) = P(contained)
  AUROC: positive class = valid (Cases 1-2 unless stated). aupr_invalid: positive class = invalid
  block (Cases 3-4), ranked by -score (as AUPR_invalid in analyze_shift.py); aupr_valid: positive =
  valid. Metrics on a subset lacking either class are NaN.
  Risk-coverage: accept the highest-scoring pairs first; tied scores are accepted together, so
  curves are only evaluated at tie-group ends.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from severe_error import risk_coverage
from shift_geometry import M_PER_UNIT

SEVERE_M = 64.0
RISK = 0.10
BASELINE_SCORES = ('max_softmax', 'max_cosine')
DETECTOR_SCORES = {'fifth_logit': ('fifth_logit',), 'coverage': ('coverage_head',),
                   'combined': ('fifth_logit', 'coverage_head'), 'baseline': (),
                   'adaptive_fifth_logit': ('adaptive_fifth_logit',)}
CASE_GROUPS = {'C12_vs_C34': ([1, 2], [3, 4]), 'C2_vs_C3': ([2], [3]), 'C1_vs_C4': ([1], [4])}


# ---------------------------------------------------------------------------------- errors
def position_error_m(pred_xy, true_xy):
    return np.hypot(*(np.asarray(pred_xy, float) - np.asarray(true_xy, float)).T) * M_PER_UNIT


def heading_error_deg(pred_cs, true_cs):
    """eval_shift.py's convention: angle between the two vectors, in degrees."""
    p, t = np.asarray(pred_cs, float), np.asarray(true_cs, float)
    cos = (p * t).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def smooth_l1(d):
    a = np.abs(d)
    return np.where(a < 1, 0.5 * d ** 2, a - 0.5)


# ---------------------------------------------------------------------------------- scores
def validity_scores(P, mode=None):
    """Scores present in prediction table P (columns of eval_shift.py / train_coverage.py)."""
    S = P[['sim1', 'sim2', 'sim3', 'sim4']].to_numpy(float)
    e = np.exp(S - S.max(1, keepdims=True))
    out = {'max_softmax': (e / e.sum(1, keepdims=True)).max(1), 'max_cosine': S.max(1)}
    if 'fifth_valid_logit' in P:
        out['fifth_logit'] = P.fifth_valid_logit.to_numpy(float)
    if 'adaptive_fifth_valid_logit' in P:
        out['adaptive_fifth_logit'] = P.adaptive_fifth_valid_logit.to_numpy(float)
    if 'containment_logit' in P:
        out['coverage_head'] = P.containment_logit.to_numpy(float)
    if mode is not None:
        out = {k: v for k, v in out.items() if k in BASELINE_SCORES + DETECTOR_SCORES[mode]}
    return out


def auroc(score, case, pos, neg):
    m = np.isin(case, pos + neg)
    y = np.isin(case[m], pos)
    return float(roc_auc_score(y, score[m])) if 0 < y.sum() < len(y) else float('nan')


def aupr(score, valid, positive='invalid'):
    y = ~valid if positive == 'invalid' else valid
    s = -score if positive == 'invalid' else score
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float('nan')


# ---------------------------------------------------------------------------------- risk-coverage
def tie_aware_curve(score, bad):
    """(coverage, risk, sorted scores): severe_error.risk_coverage on the score order, with each
    tie group taking the value at its end (tied pairs are accepted or rejected together)."""
    score = np.asarray(score, float)
    order = np.argsort(-score, kind='stable')
    cov, risk = risk_coverage(order, np.asarray(bad, bool))
    s = score[order]
    group_end = np.r_[np.nonzero(s[1:] != s[:-1])[0], len(s) - 1]
    idx = np.repeat(group_end, np.diff(np.r_[-1, group_end]))
    return cov[idx], risk[idx], s


def risk_coverage_stats(score, bad, r=RISK):
    """AURC (mean risk over coverages) and the highest coverage with risk <= r (0 if unattainable)."""
    if len(score) == 0:
        return dict(aurc=float('nan'), coverage_at_risk=float('nan'), attainable=False)
    cov, risk, _ = tie_aware_curve(score, bad)
    ok = risk <= r + 1e-12
    return dict(aurc=float(risk.mean()), coverage_at_risk=float(cov[ok].max()) if ok.any() else 0.0,
                attainable=bool(ok.any()))


def calibrate_threshold(score, bad, r=RISK):
    """Lowest threshold t such that accepting score >= t keeps risk <= r on these (validation) pairs.
    Unattainable -> t = +inf (accept nothing)."""
    if len(score) == 0:
        return dict(threshold=float('inf'), coverage=0.0, risk=float('nan'), attainable=False, risk_budget=r)
    cov, risk, s = tie_aware_curve(score, bad)
    ok = np.nonzero(risk <= r + 1e-12)[0]
    if len(ok) == 0:
        return dict(threshold=float('inf'), coverage=0.0, risk=float('nan'), attainable=False, risk_budget=r)
    k = ok[-1]
    return dict(threshold=float(s[k]), coverage=float(cov[k]), risk=float(risk[k]), attainable=True,
                risk_budget=r)


def apply_threshold(score, bad, threshold):
    acc = np.asarray(score) >= threshold
    return dict(coverage=float(acc.mean()) if len(acc) else float('nan'),
                risk=float(np.asarray(bad)[acc].mean()) if acc.any() else float('nan'))


# ---------------------------------------------------------------------------------- tables
def localization(P):
    """Position / heading errors for genuinely unshifted pairs, Case 1, Case 2, Cases 1-2, and
    all pairs (the last includes Cases 3-4, where the true position is outside the block)."""
    groups = {'unshifted': P.kind == 'unshifted', 'case1': P.case == 1, 'case2': P.case == 2,
              'case12': P.case <= 2, 'all': np.ones(len(P), bool)}
    out = {}
    for name, m in groups.items():
        g = P[np.asarray(m)]
        out[name] = dict(n=int(len(g)), pos_err_mean_m=float(g.pos_err_m.mean()) if len(g) else float('nan'),
                         pos_err_median_m=float(g.pos_err_m.median()) if len(g) else float('nan'),
                         head_err_mean_deg=float(g.head_err_deg.mean()) if len(g) else float('nan'),
                         head_err_median_deg=float(g.head_err_deg.median()) if len(g) else float('nan'),
                         severe_rate=float((g.pos_err_m > SEVERE_M).mean()) if len(g) else float('nan'))
    return out


def score_distribution(score, case):
    out = {}
    for c in (1, 2, 3, 4):
        s = score[case == c]
        out[f'case{c}'] = ({k: float(v) for k, v in zip(('mean', 'p05', 'median', 'p95'),
                                                         (s.mean(), *np.percentile(s, [5, 50, 95])))}
                           if len(s) else None)
    return out


def valid_pose_loss(P, w_pos=0.8, w_head=0.2):
    """Bearing-UAV's weighted SmoothL1 pose loss on the valid pairs (Cases 1-2) only."""
    v = P[P.case <= 2]
    if not len(v):
        return float('nan')
    pos = smooth_l1(v[['pred_x', 'pred_y']].to_numpy() - v[['x_new', 'y_new']].to_numpy()).mean()
    head = smooth_l1(v[['pred_cos', 'pred_sin']].to_numpy() - v[['cos_t', 'sin_t']].to_numpy()).mean()
    return float(w_pos * pos + w_head * head)


def evaluate(P, mode, r=RISK, severe_m=SEVERE_M):
    """All validation metrics for one prediction table (one validation manifest)."""
    case = P.case.to_numpy()
    valid = case <= 2
    bad = P.pos_err_m.to_numpy() > severe_m
    out = dict(n=int(len(P)), case_counts={int(c): int((case == c).sum()) for c in (1, 2, 3, 4)},
               localization=localization(P), valid_pose_loss=valid_pose_loss(P),
               severe_rate=float(bad.mean()) if len(P) else float('nan'), scores={})
    for name, s in validity_scores(P, mode).items():
        m = {f'auroc_{g}': auroc(s, case, *cases) for g, cases in CASE_GROUPS.items()}
        m.update(aupr_invalid=aupr(s, valid, 'invalid'), aupr_valid=aupr(s, valid, 'valid'),
                 **risk_coverage_stats(s, bad, r), distribution=score_distribution(s, case))
        if name in ('fifth_logit', 'adaptive_fifth_logit'):
            m['accuracy'] = float(((s > 0) == valid).mean())          # p_invalid < 0.5
        elif name == 'coverage_head':
            m['accuracy'] = float(((s > 0) == valid).mean())          # P(contained) > 0.5
        out['scores'][name] = m
    if 'overlap_pred' in P:
        err = (P.overlap_pred - P.overlap).abs()
        out['overlap_mae'] = float(err.mean())
        out['overlap_mae_by_case'] = {f'case{c}': float(err[P.case == c].mean()) if (P.case == c).any()
                                      else float('nan') for c in (1, 2, 3, 4)}
    return out


def selection_value(metrics_by_set, mode):
    """Validation-only checkpoint-selection criterion (higher is better).
    Detector modes: AUROC (Cases 1-2 vs 3-4) of each enabled detector, averaged over the
    validation sets (grid and continuous weighted equally) and over the detectors.
    baseline (regression-only control): minus the valid-pair pose loss, averaged over sets."""
    sets = list(metrics_by_set.values())
    if mode == 'baseline':
        return -float(np.mean([m['valid_pose_loss'] for m in sets]))
    return float(np.mean([m['scores'][d]['auroc_C12_vs_C34'] for d in DETECTOR_SCORES[mode] for m in sets]))


def calibrate_all(P_by_set, mode, r=RISK, severe_m=SEVERE_M):
    """Validation-calibrated acceptance thresholds for every score: per validation set and on the
    pooled validation pairs."""
    pools = dict(P_by_set)
    if len(P_by_set) > 1:
        pools['pooled'] = pd.concat(P_by_set.values(), ignore_index=True)
    return {name: {s: calibrate_threshold(v, P.pos_err_m.to_numpy() > severe_m, r)
                   for s, v in validity_scores(P, mode).items()} for name, P in pools.items()}
