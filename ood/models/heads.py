"""Invalid-reference-block detector heads attached to Bearing-UAV (PARCASGM_v5a)."""
import torch
import torch.nn as nn


class FifthLogit(nn.Module):
    """Trainable scalar 'none of the above' logit appended to the K raw tile similarities.

    logits = [s_1, ..., s_K, b] and softmax over the K + 1 entries gives P(tile k) and
    P(invalid block) = p_{K+1}. Conditioned on a valid block,
    P(tile k | valid) = p_k / (1 - p_{K+1}) = softmax(s)_k, which is exactly the tile weighting of
    Bearing-UAV's SimilarityPositionPrior, so the spatial prior needs no coordinate for b.
    """

    def __init__(self, init=0.0):
        super().__init__()
        self.logit = nn.Parameter(torch.tensor(float(init)))

    def forward(self, sims):
        """sims: [B, K] raw cosine similarities -> [B, K + 1] logits."""
        b = self.logit.to(sims.dtype).expand(sims.size(0), 1)
        return torch.cat([sims, b], dim=1)


class CoverageHead(nn.Module):
    """MLP on [UAV GLUF descriptor, cross-attention context descriptor, raw tile similarities].

    Returns [B, 2] raw outputs: column 0 is the containment logit (UAV position inside the
    reference block), column 1 the overlap logit, whose sigmoid is the predicted fraction of the
    UAV footprint that lies inside the block.
    """

    def __init__(self, in_dim, hidden_dims=(256, 64)):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 2))
        self.in_dim = in_dim
        self.mlp = nn.Sequential(*layers)

    def forward(self, uav_desc, ctx_desc, sims):
        return self.mlp(torch.cat([uav_desc, ctx_desc, sims], dim=1))


class AdaptiveFifthLogit(nn.Module):
    """Observation-dependent 'none of the above' logit s_5(x) appended to the K raw tile similarities.

    s_5(x) = MLP([UAV GLUF descriptor, cross-attention context descriptor, raw tile similarities])
    (same input as CoverageHead; in_dim -> 256 -> ReLU -> 64 -> ReLU -> 1), and
    logits = [s_1, ..., s_K, s_5(x)]. As for FifthLogit, the five-way softmax gives P(tile k) and
    P(invalid block) = p_{K+1}, and P(tile k | valid) = softmax(s)_k is unchanged, so the spatial prior
    and the pose path are untouched. Unlike the scalar FifthLogit, s_5 varies across observations, so
    the invalid log-odds s_5(x) - logsumexp(s) can re-rank pairs even with a frozen encoder.
    """

    def __init__(self, in_dim, hidden_dims=(256, 64)):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.in_dim = in_dim
        self.mlp = nn.Sequential(*layers)

    def rejection_logit(self, uav_desc, ctx_desc, sims):
        """s_5(x): [B, 1]."""
        return self.mlp(torch.cat([uav_desc, ctx_desc, sims], dim=1))

    def forward(self, uav_desc, ctx_desc, sims):
        """-> [B, K + 1] logits [sims, s_5(x)]."""
        s5 = self.rejection_logit(uav_desc, ctx_desc, sims)
        return torch.cat([sims, s5.to(sims.dtype)], dim=1)
