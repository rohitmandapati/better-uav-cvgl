"""CPU tests for ood/coverage_metrics.py.   Run from better-uav-cvgl/:  python -m pytest ood/tests -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coverage_metrics as cm  # noqa: E402


def table(case, pos_err, **cols):
    n = len(case)
    P = pd.DataFrame({'case': case, 'pos_err_m': pos_err, 'head_err_deg': np.full(n, 5.0),
                      'kind': ['unshifted' if c == 1 else 'grid' for c in case],
                      'sim1': np.full(n, 0.5), 'sim2': np.full(n, 0.4), 'sim3': np.full(n, 0.3), 'sim4': np.full(n, 0.2),
                      'overlap': np.where(np.asarray(case) <= 2, 1.0, 0.0)})
    for k, v in cols.items():
        P[k] = v
    return P


def test_known_auroc_values_and_orientation():
    case = np.array([1, 2, 3, 4])
    assert cm.auroc(np.array([4., 3, 2, 1]), case, [1, 2], [3, 4]) == 1.0    # valid scored higher
    assert cm.auroc(np.array([1., 2, 3, 4]), case, [1, 2], [3, 4]) == 0.0
    assert cm.auroc(np.ones(4), case, [1, 2], [3, 4]) == 0.5                   # all tied
    assert cm.auroc(np.array([3., 1, 2, 0]), case, [1, 2], [3, 4]) == 0.75
    # detector columns are validity scores: fifth = log((1 - p_inv) / p_inv), coverage = containment logit
    P = table([1, 2, 3, 4], np.zeros(4), fifth_valid_logit=[2., 1, -1, -2], containment_logit=[3., 1, -1, -3])
    s = cm.validity_scores(P)
    assert cm.auroc(s['fifth_logit'], case, [1, 2], [3, 4]) == 1.0
    assert cm.auroc(s['coverage_head'], case, [1, 2], [3, 4]) == 1.0
    assert set(cm.validity_scores(P, 'fifth_logit')) == {'max_softmax', 'max_cosine', 'fifth_logit'}


def test_aupr_positive_class():
    s, valid = np.array([4., 3, 2, 1]), np.array([True, True, False, False])
    assert cm.aupr(s, valid, 'invalid') == 1.0 and cm.aupr(s, valid, 'valid') == 1.0
    assert cm.aupr(-s, valid, 'invalid') < 0.6


def test_single_class_and_empty_subsets_are_nan():
    assert math.isnan(cm.auroc(np.array([1., 2]), np.array([1, 2]), [1, 2], [3, 4]))
    assert math.isnan(cm.auroc(np.array([1., 2]), np.array([1, 2]), [2], [3]))
    assert math.isnan(cm.aupr(np.array([1., 2]), np.array([True, True])))
    r = cm.risk_coverage_stats(np.array([]), np.array([], bool))
    assert math.isnan(r['aurc']) and not r['attainable']
    loc = cm.localization(table([1, 1], [10., 30.]))
    assert loc['case2']['n'] == 0 and math.isnan(loc['case2']['pos_err_mean_m'])
    assert loc['case1']['pos_err_mean_m'] == 20.0 and loc['unshifted']['n'] == 2


def test_risk_coverage_known_example():
    s, bad = np.array([4., 3, 2, 1]), np.array([0, 0, 1, 1], bool)
    cov, risk, _ = cm.tie_aware_curve(s, bad)
    assert np.allclose(cov, [0.25, 0.5, 0.75, 1]) and np.allclose(risk, [0, 0, 1 / 3, 0.5])
    st = cm.risk_coverage_stats(s, bad, 0.1)
    assert st['coverage_at_risk'] == 0.5 and st['aurc'] == pytest.approx((1 / 3 + 0.5) / 4) and st['attainable']


def test_ties_are_accepted_together():
    s, bad = np.array([1., 1, 0, 0]), np.array([0, 1, 0, 0], bool)
    cov, risk, _ = cm.tie_aware_curve(s, bad)
    assert np.allclose(cov, [0.5, 0.5, 1, 1]) and np.allclose(risk, [0.5, 0.5, 0.25, 0.25])
    st = cm.risk_coverage_stats(s, bad, 0.1)
    assert st['coverage_at_risk'] == 0.0 and not st['attainable']           # unattainable budget


def test_threshold_calibration_uses_validation_only():
    val_s, val_bad = np.array([0.9, 0.8, 0.7, 0.6, 0.5]), np.array([0, 0, 0, 1, 1], bool)
    t = cm.calibrate_threshold(val_s, val_bad, 0.1)
    assert t['threshold'] == 0.7 and t['coverage'] == 0.6 and t['risk'] == 0.0 and t['attainable']
    test = cm.apply_threshold(np.array([0.95, 0.75, 0.65, 0.2]), np.array([1, 0, 0, 0], bool), t['threshold'])
    assert test == {'coverage': 0.5, 'risk': 0.5}                            # test risk differs; reported as is
    u = cm.calibrate_threshold(np.array([1., 0.]), np.array([1, 1], bool), 0.1)
    assert u['threshold'] == math.inf and not u['attainable']
    assert math.isnan(cm.apply_threshold(np.array([1., 0.]), np.array([1, 1], bool), math.inf)['risk'])


def test_normalized_units_to_metres_and_heading_convention():
    assert cm.position_error_m([[1.0, 0.0]], [[0.0, 0.0]])[0] == 32.0          # 1 unit = 32 m
    assert cm.position_error_m([[3.0, 4.0]], [[0.0, 0.0]])[0] == pytest.approx(160.0)
    assert cm.heading_error_deg([[1.0, 0.0]], [[0.0, 1.0]])[0] == pytest.approx(90.0)
    # eval_shift.py's +1e-8 in the denominator: identical directions read ~0.006 deg, as in Test 1
    assert cm.heading_error_deg([[2.0, 0.0]], [[1.0, 0.0]])[0] == pytest.approx(0.0, abs=0.01)


def test_evaluate_and_selection():
    case = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    P = table(case, np.array([5, 10, 20, 30, 70, 80, 150, 200.]), fifth_valid_logit=np.linspace(3, -3, 8),
              containment_logit=np.linspace(2, -2, 8), overlap_pred=np.full(8, 0.5),
              pred_x=0.0, pred_y=0.0, x_new=0.0, y_new=0.0, pred_cos=1.0, pred_sin=0.0, cos_t=1.0, sin_t=0.0)
    m = cm.evaluate(P, 'combined')
    assert m['scores']['fifth_logit']['auroc_C12_vs_C34'] == 1.0 and m['scores']['coverage_head']['accuracy'] == 1.0
    assert m['overlap_mae'] == 0.5 and m['severe_rate'] == 0.5 and m['valid_pose_loss'] == 0.0
    assert cm.selection_value({'grid': m, 'continuous': m}, 'combined') == 1.0
    assert cm.selection_value({'grid': m}, 'baseline') == -0.0
    th = cm.calibrate_all({'grid': P, 'continuous': P}, 'combined')
    assert set(th) == {'grid', 'continuous', 'pooled'} and th['grid']['coverage_head']['coverage'] == 0.5


def test_adaptive_fifth_logit_score_is_distinct_from_scalar():
    case = np.array([1, 2, 3, 4])
    P = table(case, np.zeros(4), adaptive_fifth_valid_logit=[2., 1, -1, -2])
    s = cm.validity_scores(P, 'adaptive_fifth_logit')
    assert set(s) == {'max_softmax', 'max_cosine', 'adaptive_fifth_logit'} and 'fifth_logit' not in s
    assert cm.auroc(s['adaptive_fifth_logit'], case, [1, 2], [3, 4]) == 1.0
    P = P.assign(pred_x=0.0, pred_y=0.0, x_new=0.0, y_new=0.0, pred_cos=1.0, pred_sin=0.0, cos_t=1.0, sin_t=0.0)
    m = cm.evaluate(P, 'adaptive_fifth_logit')
    assert m['scores']['adaptive_fifth_logit']['accuracy'] == 1.0
    assert cm.selection_value({'grid': m}, 'adaptive_fifth_logit') == 1.0
