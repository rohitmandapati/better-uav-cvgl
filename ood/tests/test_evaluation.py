"""CPU tests for the evaluation path: eval_shift.py inference precision and analyze_coverage.py
(threshold policy, calibration distribution, plotting, report contents).
Run from better-uav-cvgl/:   python -m pytest ood/tests -q
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_coverage as ac  # noqa: E402
import eval_shift  # noqa: E402
from coverage_metrics import calibrate_threshold, validity_scores  # noqa: E402


def run_dir(tmp_path, amp='fp16', name='E4_1'):
    d = tmp_path / 'training' / name
    d.mkdir(parents=True)
    json.dump({'amp_resolved': amp}, open(d / 'config.json', 'w'))
    return d


# ---------------------------------------------------------------------------------- eval_shift precision
def test_precision_defaults_to_the_runs_validation_precision(tmp_path):
    d = run_dir(tmp_path, 'fp16')
    args = SimpleNamespace(extended=str(d / 'best_model.pth'), precision='run')
    assert eval_shift.eval_precision(args, cuda=True) == 'fp16'
    with pytest.raises(SystemExit, match='needs CUDA'):
        eval_shift.eval_precision(args, cuda=False)
    assert eval_shift.eval_precision(SimpleNamespace(extended=str(run_dir(tmp_path, 'off', 'E5_1') / 'best_model.pth'),
                                                     precision='run'), cuda=False) == 'fp32'
    assert eval_shift.eval_precision(SimpleNamespace(extended=args.extended, precision='bf16')) == 'bf16'
    assert eval_shift.eval_precision(SimpleNamespace(extended=args.extended, precision='fp32'), cuda=False) == 'fp32'


def test_precision_without_run_config(tmp_path):
    args = SimpleNamespace(extended=str(tmp_path / 'loose.pth'), precision='run')
    assert eval_shift.eval_precision(args, {'amp': 'fp16'}) == 'fp16'
    with pytest.raises(SystemExit, match='pass --precision'):
        eval_shift.eval_precision(args, {'amp': 'auto'})


def test_released_model_stays_fp32():
    assert eval_shift.eval_precision(SimpleNamespace(extended='', precision='run'), cuda=False) == 'fp32'
    with pytest.raises(SystemExit, match='released model'):
        eval_shift.eval_precision(SimpleNamespace(extended='', precision='fp16'))


# ---------------------------------------------------------------------------------- threshold policy
def th(v):
    return {s: {'threshold': v, 'coverage': 0.5, 'risk': 0.05, 'attainable': True} for s in ('max_cosine', 'coverage_head')}


METRICS = {'thresholds': {'grid': th(1.0), 'continuous': th(2.0), 'pooled': th(3.0)},
           'checkpoint_policies': {'pose_constrained': {'satisfied': True,
                                                        'thresholds': {'grid': th(-1.0), 'continuous': th(-2.0),
                                                                       'pooled': th(-3.0)}}}}


def test_thresholds_follow_policy_and_calibration():
    for cal, (u, c) in zip(ac.CALIBRATIONS, ((1.0, -1.0), (2.0, -2.0), (3.0, -3.0))):
        assert ac.validation_thresholds(METRICS, 'unconstrained', cal)['coverage_head']['threshold'] == u
        assert ac.validation_thresholds(METRICS, 'pose_constrained', cal)['coverage_head']['threshold'] == c


def test_pose_constrained_never_falls_back_to_unconstrained():
    unsatisfied = dict(METRICS, checkpoint_policies={'pose_constrained': {'satisfied': False, 'epoch': None}})
    with pytest.raises(ValueError, match='no trained epoch satisfied'):
        ac.validation_thresholds(unsatisfied, 'pose_constrained', 'grid')
    with pytest.raises(ValueError, match='no pose_constrained policy'):
        ac.validation_thresholds({'thresholds': METRICS['thresholds']}, 'pose_constrained', 'grid')
    with pytest.raises(ValueError, match='calibration'):
        ac.validation_thresholds({'thresholds': {'pooled': th(1.0)}}, 'unconstrained', 'grid')


def eval_csv(path, extended='', precision=None, n=40, seed=0):
    """A small eval_shift-style CSV (+ args JSON): 10 pairs per case, half of Case 1 unshifted."""
    rng = np.random.default_rng(seed)
    case = np.repeat([1, 2, 3, 4], n // 4)
    valid = case <= 2
    P = pd.DataFrame({'case': case, 'overlap': np.where(valid, 0.9, np.where(case == 3, 0.2, 0.0)),
                      'pos_err_m': np.where(valid, 10.0, 100.0) + rng.uniform(0, 5, n),
                      'head_err_deg': rng.uniform(0, 20, n),
                      'shift_x_m': np.where(np.arange(n) < n // 8, 0.0, 64.0), 'shift_y_m': 0.0,
                      'shift_tiles': np.nan})
    for t in range(4):
        P[f'sim{t + 1}'] = np.where(valid, 0.6, 0.4) - 0.05 * t + rng.normal(0, 0.05, n)
    if extended:
        P['fifth_valid_logit'] = np.where(valid, 1.0, -1.0) + rng.normal(0, 0.5, n)
        P['containment_logit'] = np.where(valid, 2.0, -2.0) + rng.normal(0, 1.0, n)
        P['overlap_pred'] = P.overlap + 0.1
    P.to_csv(path, index=False)
    A = {'extended': extended, 'weights': 'released.pth'}
    if precision:
        A['precision_resolved'] = precision
    json.dump(A, open(str(path)[:-4] + '_args.json', 'w'))
    return str(path)


def test_policy_comes_from_the_evaluated_checkpoint(tmp_path):
    d = run_dir(tmp_path, 'fp16')
    vm = str(d / 'validation_metrics.json')
    pc = eval_csv(tmp_path / 'shift_pc.csv', str(d / 'best_pose_constrained.pth'), 'fp16')
    un = eval_csv(tmp_path / 'shift_un.csv', str(d / 'best_model.pth'), 'fp16')
    assert ac.resolve_policy('E4c', pc, vm) == 'pose_constrained'
    assert ac.resolve_policy('E4', un, vm) == 'unconstrained'
    assert ac.resolve_policy('E4c', pc, vm, 'pose_constrained') == 'pose_constrained'
    with pytest.raises(ValueError, match='evaluated best_pose_constrained.pth'):
        ac.resolve_policy('E4c', pc, vm, 'unconstrained')                            # explicit mismatch
    with pytest.raises(ValueError, match='validation metrics from'):
        ac.resolve_policy('E4c', pc, str(run_dir(tmp_path, 'fp16', 'E6_1') / 'validation_metrics.json'))
    with pytest.raises(ValueError, match='validation in fp16'):
        ac.resolve_policy('E4c', eval_csv(tmp_path / 'shift_fp32.csv', str(d / 'best_pose_constrained.pth'), 'fp32'), vm)
    with pytest.raises(ValueError, match='no validation thresholds'):
        ac.resolve_policy('E4', eval_csv(tmp_path / 'shift_last.csv', str(d / 'last_model.pth'), 'fp16'), vm)
    loose = tmp_path / 'loose.csv'
    pd.read_csv(pc).to_csv(loose, index=False)                                         # no args JSON
    with pytest.raises(ValueError, match='pass --policy'):
        ac.resolve_policy('X', str(loose), vm)
    assert ac.resolve_policy('X', str(loose), vm, 'pose_constrained') == 'pose_constrained'


# ---------------------------------------------------------------------------------- released-model calibration
def test_released_thresholds_use_requested_distribution(tmp_path):
    g = pd.read_csv(eval_csv(tmp_path / 'g.csv', seed=1)).assign(shift_tiles=1.0)
    c = pd.read_csv(eval_csv(tmp_path / 'c.csv', seed=2))
    c['pos_err_m'] = np.where(c.case <= 2, 200.0, 10.0)         # continuous: every 'valid' pair is severe
    V = pd.concat([g, c], ignore_index=True)
    for cal, S in (('grid', g), ('continuous', c), ('pooled', V)):
        got, n = ac.released_thresholds(V, cal)
        want = calibrate_threshold(validity_scores(S)['max_cosine'], S.pos_err_m.to_numpy() > 64)
        same = json.dumps(got['max_cosine'], sort_keys=True) == json.dumps(want, sort_keys=True)   # NaN-safe
        assert n == len(S) and same
    assert ac.released_thresholds(V, 'grid')[0]['max_cosine'] != ac.released_thresholds(V, 'continuous')[0]['max_cosine']
    with pytest.raises(ValueError, match='no grid'):
        ac.calibration_subset(c, 'grid')


# ---------------------------------------------------------------------------------- plot and report
def test_plot_has_every_requested_curve(tmp_path):
    models = [f'M{i}' for i in range(9)]                      # more models than SERIES colours
    cov = np.linspace(0.1, 1, 10)
    curves = {(m, s): (cov, cov / 2) for m in models for s in ac.SCORE_ORDER}
    oracles = {m: (cov, cov / 4) for m in models}
    fig = ac.plot_risk_coverage(curves, oracles, str(tmp_path), 'all')
    panels = [a for a in fig.axes if a.get_visible()]
    assert [a.get_title() for a in panels] == models
    assert all({ln.get_label() for ln in a.get_lines()} >= set(ac.SCORE_ORDER) for a in panels)
    fig = ac.plot_risk_coverage(curves, oracles, str(tmp_path), 'some', models=['M3', 'M8'], scores=['coverage_head'])
    panels = [a for a in fig.axes if a.get_visible()]
    assert [a.get_title() for a in panels] == ['M3', 'M8']
    assert all([ln.get_label() for ln in a.get_lines()][0] == 'coverage_head' for a in panels)
    assert (tmp_path / 'fig_risk_coverage_all.png').exists()


def test_report_contents_and_threshold_source(tmp_path):
    d = run_dir(tmp_path, 'fp16')
    json.dump(METRICS, open(d / 'validation_metrics.json', 'w'))
    orig = eval_csv(tmp_path / 'shift_orig.csv')
    pc = eval_csv(tmp_path / 'shift_pc.csv', str(d / 'best_pose_constrained.pth'), 'fp16', seed=3)
    out = tmp_path / 'report'
    M, D = ac.main(['--name', 'grid', '--calibration', 'grid', '--csv', f'original={orig}', f'E4c={pc}',
                    '--val-metrics', f'E4c={d / "validation_metrics.json"}', '--out', str(out)])
    for c in ('unshifted_pos_err_m', 'unshifted_head_err_deg', 'case1_pos_err_m', 'case1_head_err_deg',
              'case2_pos_err_m', 'case2_head_err_deg', 'overlap_mae'):
        assert c in M, c
    assert M.set_index('model').loc['E4c', 'policy'] == 'pose_constrained'
    assert math.isnan(M.set_index('model').loc['original', 'overlap_mae'])
    for c in ('AUROC_C12_vs_C34', 'AUROC_C2_vs_C3', 'AURC', 'retro_coverage_at_risk', 'valcal_test_coverage',
              'valcal_test_risk'):
        assert c in D, c
    row = D.set_index(['model', 'score']).loc[('E4c', 'coverage_head')]
    assert row.valcal_threshold == -1.0                         # pose-constrained, grid thresholds
    assert M.set_index('model').loc['E4c', 'unshifted_pos_err_m'] == pytest.approx(
        pd.read_csv(pc).pipe(lambda P: P.pos_err_m[(P.shift_x_m == 0) & (P.shift_y_m == 0)].mean()))
    assert (out / 'grid_summary.txt').exists() and (out / 'fig_risk_coverage_grid.png').exists()
