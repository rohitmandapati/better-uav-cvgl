"""CPU tests of the Boston runner and analysis (no checkpoints, no Boston data).
   python -m pytest ood/tests/test_eval_boston.py -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_boston as ab  # noqa: E402
import eval_boston as eb  # noqa: E402


class FakeModel(torch.nn.Module):
    """Deterministic outputs with the interface predict() uses."""
    def __init__(self):
        super().__init__()
        self.sim_pos_prior = torch.nn.Module()
        self.sim_pos_prior.cos = torch.nn.CosineSimilarity(dim=2)
        self.w, self.seen = torch.nn.Parameter(torch.ones(1)), 0

    def forward_aux(self, x):
        return self(x, return_aux=True)

    def forward(self, x, return_aux=False):
        self.seen += len(x)
        f = x.flatten(2) * self.w
        s = self.sim_pos_prior.cos(f[:, 4:].expand(-1, 4, -1), f[:, :4])
        return dict(pos_pred=f[:, 0, :2], dir_pred=f[:, 1, :2], logits5=torch.cat([s, s[:, :1]], 1))


class FakeGroups(torch.utils.data.Dataset):
    n = 3

    def __len__(self):
        return 11

    def __getitem__(self, k):
        return torch.randn(3, 5, 3, 4, 4, generator=torch.Generator().manual_seed(k))


def run(model, parts, sig='a'):
    return eb.predict(model, 'fp32', FakeGroups(), 2, 0, parts, 2, {'s': sig}, lambda *a, **k: None)


def test_interrupted_run_resumes_to_identical_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    full, _ = run(FakeModel(), tmp_path / 'a')
    assert len(full['pos_pred']) == 33
    run(FakeModel(), tmp_path / 'b')
    for i in (1, 2):                                       # as if killed after the first part
        (tmp_path / 'b' / f'{i:05d}.npz').unlink()
    m = FakeModel()
    again, stats = run(m, tmp_path / 'b')
    assert stats['resumed_from_observation'] == 4 and m.seen == 21
    assert all(np.array_equal(full[k], again[k]) for k in full)
    m = FakeModel()                                        # another configuration must not reuse parts
    run(m, tmp_path / 'b', sig='other')
    assert m.seen == 33


def test_finished_run_is_skipped_never_silently_replaced(tmp_path):
    assert eb.run_state(tmp_path, {'x': 1}, False) == 'run'
    (tmp_path / 'run.json').write_text(json.dumps(dict(signature={'x': 1})))
    for f in ('grid.csv', 'continuous.csv'):
        (tmp_path / f).write_text('')
    assert eb.run_state(tmp_path, {'x': 1}, False) == 'done'
    with pytest.raises(SystemExit):
        eb.run_state(tmp_path, {'x': 2}, False)
    assert eb.run_state(tmp_path, {'x': 2}, True) == 'run'


def table(rng, n=400):
    case = rng.integers(1, 5, n)
    P = pd.DataFrame(dict(case=case, kind='shifted', pos_err_m=np.where(case > 2, 90.0, 10.0), head_err_deg=5.0))
    for k in range(1, 5):
        P[f'sim{k}'] = (case <= 2) * 0.3 + rng.normal(0, 0.1, n)
    return P


def test_thresholds_come_from_validation_and_source_only():
    rng = np.random.default_rng(0)
    P, V = table(rng), table(rng)
    tr = {'max_cosine': dict(threshold=0.2, coverage=0.5, risk=0.1)}
    r = next(r for r in ab.analyse(P, 'original', V, tr)[0] if r['score'] == 'max_cosine')
    # changing the test table must not move either threshold
    r2 = next(r for r in ab.analyse(P.assign(pos_err_m=0.0), 'original', V, tr)[0] if r['score'] == 'max_cosine')
    assert r['recal_threshold'] == r2['recal_threshold'] and r['transfer_threshold'] == r2['transfer_threshold'] == 0.2
    s = P[['sim1', 'sim2', 'sim3', 'sim4']].max(axis=1)
    assert r['transfer_test_coverage'] == pytest.approx((s >= 0.2).mean())
    assert r['transfer_test_risk'] == pytest.approx((P.pos_err_m[s >= 0.2] > 64).mean())
    assert r['recal_val_risk'] <= 0.1 and r['primary']


def test_every_model_has_a_primary_score_and_family():
    assert set(ab.PRIMARY) == set(ab.FAMILY) == set(eb.MODELS)
