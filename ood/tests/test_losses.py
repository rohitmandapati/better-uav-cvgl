"""CPU tests for ood/losses.py.   Run from better-uav-cvgl/:  python -m pytest ood/tests -q"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from losses import (LossWeights, compute_losses, coverage_losses, fifth_logit_log_odds,  # noqa: E402
                    fifth_logit_loss, masked_pose_losses)
from models.heads import CoverageHead, FifthLogit  # noqa: E402

G = torch.Generator().manual_seed(0)


def rand(*shape, scale=1.0):
    return torch.randn(*shape, generator=G) * scale


def pose_batch(inside):
    inside = torch.tensor(inside, dtype=torch.float32)
    B = len(inside)
    return (rand(B, 2, scale=2).requires_grad_(), rand(B, 2).requires_grad_(), rand(B, 2, scale=2), rand(B, 2), inside)


# ---------------------------------------------------------------------------------- pose
def test_masked_pose_matches_upstream_smoothl1_on_valid_pairs():
    pos, head, tpos, thead, inside = pose_batch([1, 0, 1, 1, 0, 0, 1, 0])
    lp, lh, n = masked_pose_losses(pos, head, tpos, thead, inside)
    v = inside.bool()
    assert n.item() == 4
    assert torch.allclose(lp, nn.SmoothL1Loss()(pos[v], tpos[v]))       # upstream criterion, valid rows
    assert torch.allclose(lh, nn.SmoothL1Loss()(head[v], thead[v]))


def test_all_valid_equals_upstream_loss():
    pos, head, tpos, thead, inside = pose_batch([1] * 6)
    lp, lh, _ = masked_pose_losses(pos, head, tpos, thead, inside)
    assert torch.allclose(lp, nn.SmoothL1Loss()(pos, tpos)) and torch.allclose(lh, nn.SmoothL1Loss()(head, thead))


def test_normalization_over_valid_pairs_only():
    pos, head, tpos, thead, inside = pose_batch([1, 1, 0])
    lp, lh, _ = masked_pose_losses(pos, head, tpos, thead, inside)
    # append more invalid rows with wild predictions: the loss must not change
    pos2 = torch.cat([pos, torch.full((5, 2), 1e4)])
    head2 = torch.cat([head, torch.full((5, 2), -1e4)])
    lp2, lh2, n = masked_pose_losses(pos2, head2, torch.cat([tpos, rand(5, 2)]), torch.cat([thead, rand(5, 2)]),
                                     torch.cat([inside, torch.zeros(5)]))
    assert n.item() == 2 and torch.equal(lp, lp2) and torch.equal(lh, lh2)


def test_all_invalid_batch_gives_differentiable_zeros():
    pos, head, tpos, thead, inside = pose_batch([0, 0, 0, 0])
    lp, lh, n = masked_pose_losses(pos, head, tpos, thead, inside)
    assert n.item() == 0 and lp.item() == 0 and lh.item() == 0 and lp.requires_grad
    (lp + lh).backward()
    assert torch.equal(pos.grad, torch.zeros_like(pos)) and torch.equal(head.grad, torch.zeros_like(head))


def test_invalid_pairs_get_zero_pose_gradient():
    pos, head, tpos, thead, inside = pose_batch([1, 0, 1, 0, 1])
    with torch.no_grad():
        pos[1] = float('inf')                                  # even non-finite invalid predictions
        head[3] = float('nan')
    lp, lh, _ = masked_pose_losses(pos, head, tpos, thead, inside)
    (0.8 * lp + 0.2 * lh).backward()
    inv, val = ~inside.bool(), inside.bool()
    assert torch.isfinite(lp) and torch.isfinite(lh)
    assert torch.equal(pos.grad[inv], torch.zeros_like(pos.grad[inv]))
    assert torch.equal(head.grad[inv], torch.zeros_like(head.grad[inv]))
    assert (pos.grad[val].abs().sum(1) > 0).all() and torch.isfinite(pos.grad).all()


def test_shifted_targets_are_not_clamped():
    pos = torch.zeros(1, 2, requires_grad=True)
    lp, _, _ = masked_pose_losses(pos, torch.zeros(1, 2), torch.tensor([[1.9, -1.8]]), torch.zeros(1, 2),
                                  torch.ones(1))
    assert lp.item() == pytest.approx(((1.9 - 0.5) + (1.8 - 0.5)) / 2)


# ---------------------------------------------------------------------------------- fifth logit
def test_fifth_logit_loss_equals_five_way_softmax_binary_nll():
    logits5 = rand(64, 5, scale=3)
    inside = (torch.rand(64, generator=G) > 0.5).float()
    p5 = torch.softmax(logits5.double(), 1)[:, 4]
    ref = -((1 - inside.double()) * torch.log(p5) + inside.double() * torch.log1p(-p5)).mean()
    assert fifth_logit_loss(logits5, inside).double().item() == pytest.approx(ref.item(), rel=1e-6)
    assert torch.allclose(fifth_logit_log_odds(logits5).double(), torch.log(p5 / (1 - p5)), atol=1e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_fifth_logit_loss_stable_for_extreme_logits(dtype):
    big = 6e4 if dtype == torch.float16 else 1e4
    logits5 = torch.tensor([[0.3, 0.2, 0.1, 0.0, big], [0.3, 0.2, 0.1, 0.0, -big],
                            [big, -big, 0.0, 0.0, 0.0], [0.5] * 5], dtype=dtype, requires_grad=True)
    inside = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss = fifth_logit_loss(logits5, inside)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits5.grad).all() and loss.dtype == torch.float32
    assert fifth_logit_loss(torch.tensor([[0.0] * 4 + [big]]), torch.zeros(1)).item() == pytest.approx(0, abs=1e-6)


def test_fifth_logit_gradient_reaches_scalar():
    head = FifthLogit(0.0)
    sims = rand(32, 4).clamp(-1, 1)
    inside = (torch.rand(32, generator=G) > 0.5).float()
    fifth_logit_loss(head(sims), inside).backward()
    assert head.logit.grad is not None and torch.isfinite(head.logit.grad) and head.logit.grad != 0


# ---------------------------------------------------------------------------------- coverage
def test_containment_bce_and_overlap_l1():
    logit, ratio = rand(16, scale=4), torch.rand(16, generator=G)
    inside, overlap = (torch.rand(16, generator=G) > 0.5).float(), torch.rand(16, generator=G)
    lc, lo = coverage_losses(logit, ratio, inside, overlap)
    p = torch.sigmoid(logit.double())
    assert lc.item() == pytest.approx(-(inside * torch.log(p) + (1 - inside) * torch.log1p(-p)).mean().item(), rel=1e-6)
    assert lo.item() == pytest.approx((ratio - overlap).abs().mean().item(), rel=1e-6)
    lc_big, _ = coverage_losses(torch.tensor([6e4, -6e4], dtype=torch.float16), torch.zeros(2), torch.tensor([1., 0.]),
                                torch.zeros(2))
    assert lc_big.item() == pytest.approx(0, abs=1e-6)


def test_coverage_head_gradients_finite():
    head = CoverageHead(2052)
    raw = head(rand(8, 1024), rand(8, 1024), rand(8, 4))
    lc, lo = coverage_losses(raw[:, 0], torch.sigmoid(raw[:, 1]), torch.tensor([1., 0.] * 4), torch.rand(8, generator=G))
    (lc + lo).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


# ---------------------------------------------------------------------------------- composition
def model_out(B, mode):
    out = {'pos_pred': rand(B, 2), 'dir_pred': rand(B, 2)}
    if mode in ('fifth_logit', 'combined', 'adaptive_fifth_logit'):
        out['logits5'] = rand(B, 5)
    if mode in ('coverage', 'combined'):
        out['containment_logit'], out['overlap_ratio'] = rand(B), torch.rand(B, generator=G)
    return out


@pytest.mark.parametrize('mode,terms', [('baseline', {'position', 'heading'}),
                                        ('fifth_logit', {'position', 'heading', 'none'}),
                                        ('coverage', {'position', 'heading', 'containment', 'overlap'}),
                                        ('combined', {'position', 'heading', 'none', 'containment', 'overlap'}),
                                        ('adaptive_fifth_logit', {'position', 'heading', 'none'})])
@pytest.mark.parametrize('pose', [True, False])
def test_loss_composition(mode, terms, pose):
    B = 10
    batch = {'position': rand(B, 2), 'heading': rand(B, 2), 'inside': torch.tensor([1., 0.] * 5),
             'overlap': torch.rand(B, generator=G)}
    w = LossWeights(position=0.8, heading=0.2, none=0.7, containment=1.3, overlap=2.0)
    L = compute_losses(model_out(B, mode), batch, mode, w, pose_in_objective=pose)
    assert set(L) == terms | {'total', 'n_valid'} and L['n_valid'].item() == 5
    expect = (0.8 * L['position'] + 0.2 * L['heading']) if pose else 0.0
    for k, wk in (('none', 0.7), ('containment', 1.3), ('overlap', 2.0)):
        if k in L:
            expect = expect + wk * L[k]
    assert torch.allclose(L['total'], torch.as_tensor(expect, dtype=torch.float32))
    assert all(torch.isfinite(L[k]) for k in terms | {'total'})
    assert LossWeights() == LossWeights(0.8, 0.2, 1.0, 1.0, 1.0)


def test_all_invalid_batch_composed_losses_finite():
    batch = {'position': rand(4, 2), 'heading': rand(4, 2), 'inside': torch.zeros(4), 'overlap': torch.zeros(4)}
    out = {k: v.requires_grad_() if v.is_floating_point() else v for k, v in model_out(4, 'combined').items()}
    L = compute_losses(out, batch, 'combined')
    L['total'].backward()
    assert torch.isfinite(L['total']) and L['position'].item() == 0
    assert all(torch.isfinite(v.grad).all() for v in out.values())


# ---------------------------------------------------------------------------------- pose-supervision policy (E9/E10)
MODE = 'adaptive_fifth_logit'


def policy_batch(cases=(1, 2, 3, 1, 2, 4)):
    case = torch.tensor(cases)
    n = len(cases)
    return {'position': rand(n, 2, scale=2), 'heading': rand(n, 2), 'inside': (case <= 2).float(),
            'overlap': torch.rand(n, generator=G), 'case': case}


def live_out(n):
    return {k: v.requires_grad_() for k, v in model_out(n, MODE).items()}


def test_default_pose_policy_is_unchanged():
    b, out = policy_batch(), model_out(6, MODE)
    old, new = compute_losses(out, b, MODE), compute_losses(out, b, MODE, pose_supervision='inside')
    assert old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)
    pos, head, n = masked_pose_losses(out['pos_pred'], out['dir_pred'], b['position'], b['heading'], b['inside'])
    assert torch.equal(old['position'], pos) and torch.equal(old['heading'], head) and old['n_valid'] == n == 4


def test_case1_policy_gives_case2_zero_pose_loss_and_gradient():
    b, out = policy_batch(), live_out(6)
    L = compute_losses(out, b, MODE, pose_supervision='case1')
    c1 = b['case'] == 1
    assert L['n_valid'] == 2                                                  # counts pose-supervised rows
    assert torch.allclose(L['position'], nn.SmoothL1Loss()(out['pos_pred'][c1], b['position'][c1]))
    assert torch.allclose(L['heading'], nn.SmoothL1Loss()(out['dir_pred'][c1], b['heading'][c1]))
    (0.8 * L['position'] + 0.2 * L['heading']).backward()
    for k in ('pos_pred', 'dir_pred'):
        assert torch.equal(out[k].grad[~c1], torch.zeros_like(out[k].grad[~c1]))   # incl. Case 2 rows
        assert (out[k].grad[c1].abs().sum(1) > 0).all()


def test_case2_remains_a_valid_rejection_target():
    b, out = policy_batch(), model_out(6, MODE)
    default, case1 = (compute_losses(out, b, MODE, pose_supervision=p) for p in ('inside', 'case1'))
    assert torch.equal(default['none'], case1['none'])
    assert torch.equal(case1['none'], fifth_logit_loss(out['logits5'], b['inside']))
    assert (b['inside'][b['case'] == 2] == 1).all()


def test_case1_policy_without_case1_rows_is_finite():
    b, out = policy_batch((2, 3, 4, 2)), live_out(4)
    L = compute_losses(out, b, MODE, pose_supervision='case1')
    L['total'].backward()
    assert L['n_valid'] == 0 and L['position'].item() == 0 and L['heading'].item() == 0
    assert all(torch.isfinite(L[k]) for k in ('position', 'heading', 'none', 'total'))
    assert torch.equal(out['pos_pred'].grad, torch.zeros_like(out['pos_pred'])) and out['logits5'].grad.abs().sum() > 0
    with pytest.raises(ValueError):
        compute_losses(out, b, MODE, pose_supervision='case12')
