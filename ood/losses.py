"""Training objectives for CoverageBearingUAV (ood/models/).

  L = w_pos * L_position + w_head * L_heading                  (Cases 1-2 only)
    + lambda_none * L_none                (fifth_logit, combined, adaptive_fifth_logit)
    + lambda_containment * L_containment + lambda_overlap * L_overlap   (coverage, combined)

L_position, L_heading  Bearing-UAV's SmoothL1 (nn.SmoothL1Loss(), beta = 1), averaged over the
                       coordinates of the *valid* pairs (inside = 1) only; Cases 3-4 contribute
                       nothing. Targets are used as given (shifted positions are not clamped).
                       Zero valid pairs -> exact, differentiable zeros.
L_none                 BCE on the fifth logit's invalid log-odds
                       log p_5 - log(1 - p_5) = b - logsumexp(s_1..s_4), target 1 - inside
                       (b = scalar b, or s_5(x) of the adaptive fifth logit).
                       Equals the binary NLL of the five-way softmax; no tile-class targets.
L_containment          BCE-with-logits(containment_logit, inside), all cases.
L_overlap              L1(overlap_ratio, overlap), all cases (Case 3 has overlap > 0, inside = 0).
All terms are computed in float32 from the (possibly float16) model outputs.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

POS_WEIGHT, HEAD_WEIGHT = 0.8, 0.2        # Bearing-UAV PH_LOSS_WEIGHT


@dataclass(frozen=True)
class LossWeights:
    position: float = POS_WEIGHT
    heading: float = HEAD_WEIGHT
    none: float = 1.0
    containment: float = 1.0
    overlap: float = 1.0


def masked_pose_losses(pos_pred, dir_pred, position, heading, inside):
    """(L_position, L_heading, n_valid): SmoothL1 means over the valid pairs only."""
    valid = inside > 0.5
    n_valid = valid.sum()
    denom = n_valid.clamp_min(1).float()

    def masked_mean(pred, target):
        # invalid rows see pred := target, so they add exactly 0 and pass back exactly-zero
        # gradients even if their (unsupervised) predictions are huge, inf or NaN
        target = target.float()
        pred = torch.where(valid[:, None], pred.float(), target)
        return F.smooth_l1_loss(pred, target, reduction='none').mean(dim=1).sum() / denom

    return masked_mean(pos_pred, position), masked_mean(dir_pred, heading), n_valid


def fifth_logit_log_odds(logits5):
    """Invalid-block log-odds log(p_5 / (1 - p_5)) of the five-way softmax, computed stably."""
    return logits5[:, 4].float() - torch.logsumexp(logits5[:, :4].float(), dim=1)


def fifth_logit_loss(logits5, inside):
    return F.binary_cross_entropy_with_logits(fifth_logit_log_odds(logits5), 1.0 - inside.float())


def coverage_losses(containment_logit, overlap_ratio, inside, overlap):
    """(L_containment, L_overlap) over all pairs."""
    return (F.binary_cross_entropy_with_logits(containment_logit.float(), inside.float()),
            F.l1_loss(overlap_ratio.float(), overlap.float()))


POSE_SUPERVISION = ('inside', 'case1')


def pose_mask(batch, policy='inside'):
    """Rows that receive pose supervision: 'inside' = Cases 1-2 (default, E1-E8), 'case1' = Case 1
    only (E9/E10). Detector labels are never changed by this policy."""
    if policy == 'inside':
        return batch['inside']
    if policy == 'case1':
        return (batch['case'] == 1).float()
    raise ValueError(f'pose supervision must be one of {POSE_SUPERVISION}, got {policy!r}')


def compute_losses(out, batch, mode, weights=LossWeights(), pose_in_objective=True, pose_supervision='inside'):
    """All loss terms for one batch.

    out: model outputs (forward(..., return_aux=True) or detector outputs on cached features);
    batch: dataset batch with position, heading, inside, overlap (and case for 'case1');
    mode: architecture mode. pose_in_objective=False leaves the pose terms out of 'total'
    (frozen-head training, where no trainable parameter affects them); they are still returned for
    logging. pose_supervision selects the pose-supervised rows (pose_mask); the detector terms always
    use the geometric labels (inside = Cases 1-2 valid, Cases 3-4 invalid).
    Returns a dict of float32 scalars: position, heading, [none], [containment, overlap],
    total, and n_valid = number of pose-supervised rows (Case 1-2 pairs under the default policy,
    Case 1 pairs under 'case1').
    """
    inside = batch['inside']
    pos, head, n_valid = masked_pose_losses(out['pos_pred'], out['dir_pred'], batch['position'],
                                            batch['heading'], pose_mask(batch, pose_supervision))
    terms = {'position': pos, 'heading': head}
    total = weights.position * pos + weights.heading * head if pose_in_objective else pos.new_zeros(())
    if mode in ('fifth_logit', 'combined', 'adaptive_fifth_logit'):
        terms['none'] = fifth_logit_loss(out['logits5'], inside)
        total = total + weights.none * terms['none']
    if mode in ('coverage', 'combined'):
        terms['containment'], terms['overlap'] = coverage_losses(
            out['containment_logit'], out['overlap_ratio'], inside, batch['overlap'])
        total = total + weights.containment * terms['containment'] + weights.overlap * terms['overlap']
    terms['total'] = total
    terms['n_valid'] = n_valid
    return terms
