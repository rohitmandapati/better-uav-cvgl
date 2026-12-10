"""CoverageBearingUAV: Bearing-UAV (PARCASGM_v5a) with invalid-reference-block detectors.

Architecture modes (constructor argument `mode`):
  baseline     no new parameters; state dict and predictions identical to PARCASGM_v5a
  fifth_logit  + FifthLogit: scalar none-of-the-above logit b appended to the four raw cosine
               similarities; 5-way softmax, p_invalid = 5th probability
  coverage     + CoverageHead: MLP on [UAV GLUF descriptor, context descriptor, 4 raw similarities]
               -> containment logit, sigmoid footprint-overlap ratio
  combined     both heads
  adaptive_fifth_logit
               + AdaptiveFifthLogit: observation-dependent rejection logit s_5(x) = MLP([UAV GLUF descriptor,
               context descriptor, 4 raw similarities]) appended to the four raw similarities; same
               5-way softmax, p_invalid and conditional 4-tile prior as fifth_logit

Pose path (all modes): the inherited backbone, scene-graph encoder (sgm/csmg), coordinate
encoder, cross-attention and position/heading regressors run exactly as in
PARCASGM_v5.forward. forward() is overridden only to keep the intermediates that the upstream
forward discards (raw similarities, UAV descriptor, context descriptor); each patch is still
encoded once. The position regressor still receives the 4-tile SimilarityPositionPrior, i.e.
the 4-way softmax of the similarities = P(tile | valid block) under the 5-way model; the fifth
logit has no spatial coordinate and never enters the pose path. Detector parameters therefore
cannot change pos_pred or dir_pred.

Interface:
  model(patches)                   -> (pos_pred, dir_pred), as PARCASGM_v5a
  model(patches, return_aux=True)  -> dict (see forward); model.forward_aux(patches) is the same
"""
import os

import torch

from .bearing import PARCASGM_v5a
from .heads import AdaptiveFifthLogit, CoverageHead, FifthLogit

MODES = ('baseline', 'fifth_logit', 'coverage', 'combined', 'adaptive_fifth_logit')
DETECTOR_MODULES = ('fifth_logit', 'coverage_head', 'adaptive_fifth_logit')   # attribute names of the new submodules


class CoverageBearingUAV(PARCASGM_v5a):

    def __init__(self, mode='baseline', none_logit_init=0.0, coverage_hidden_dims=(256, 64),
                 adaptive_hidden_dims=(256, 64), **bearing_kwargs):
        """mode: one of MODES. none_logit_init: initial value of the scalar fifth logit.
        coverage_hidden_dims / adaptive_hidden_dims: hidden widths of the coverage / adaptive fifth-logit MLP.
        bearing_kwargs: PARCASGM_v5a arguments; the defaults match the released checkpoint."""
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
        super().__init__(**bearing_kwargs)
        self.mode = mode
        self.model_name = f'phr5_{mode}'

        # Coverage-head input size from the configuration (2052 for the released model).
        desc_dim = self.num_clusters * self.feature_dim   # GLUF descriptor (CSMG d_flatten)
        ctx_dim = desc_dim // self.reduction_ratio        # NeighborsCrossAttention output
        n_tiles = self.sim_pos_prior.rel_coords.size(0)   # 4 reference tiles
        self.coverage_in_dim = desc_dim + ctx_dim + n_tiles

        if self.has_fifth_logit:
            self.fifth_logit = FifthLogit(none_logit_init)
        if self.has_coverage_head:
            self.coverage_head = CoverageHead(self.coverage_in_dim, coverage_hidden_dims)
        if self.has_adaptive_fifth_logit:
            self.adaptive_fifth_logit = AdaptiveFifthLogit(self.coverage_in_dim, adaptive_hidden_dims)

    @property
    def has_fifth_logit(self):
        """Scalar fifth logit (FifthLogit)."""
        return self.mode in ('fifth_logit', 'combined')

    @property
    def has_adaptive_fifth_logit(self):
        return self.mode == 'adaptive_fifth_logit'

    @property
    def has_coverage_head(self):
        return self.mode in ('coverage', 'combined')

    def extra_repr(self):
        return f'mode={self.mode!r}'

    # ------------------------------------------------------------------ pieces of the pose path
    def tile_similarities(self, uav_desc, tile_descs):
        """Raw (pre-softmax) cosine similarities [B, 4] between the UAV descriptor and the four
        tile descriptors (before coordinate embedding), as computed in SimilarityPositionPrior."""
        return self.sim_pos_prior.cos(uav_desc.unsqueeze(1).expand(-1, 4, -1), tile_descs)

    def similarity_prior(self, tile_probs):
        """SimilarityPositionPrior's weighted tile-centre position [B, 2] from probabilities [B, 4]."""
        return (tile_probs.unsqueeze(2) * self.sim_pos_prior.rel_coords.unsqueeze(0)).sum(dim=1)

    # ------------------------------------------------------------------ forward
    def forward(self, patches, debug_dir='', *, return_aux=False):
        """patches: [B, 5, C, H, W], reference tiles p1..p4 then the UAV image.

        Returns (pos_pred, dir_pred) by default. With return_aux=True returns a dict:
          pos_pred [B, 2], dir_pred [B, 2]   identical to the default outputs
          similarities [B, 4]                raw cosine similarities (pre-softmax), p1..p4
          tile_probs [B, 4]                  original 4-way softmax (T = 1)
          pos_prior [B, 2]                   SimilarityPositionPrior fed to the position regressor
          uav_descriptor [B, K*D]            GLUF descriptor of the UAV image
          context_descriptor [B, K*D/r]      cross-attention context over the tiles
        fifth_logit / combined / adaptive_fifth_logit add:
          logits5 [B, 5], probs5 [B, 5]      [similarities, b] (scalar) or [similarities, s_5(x)]
                                             (adaptive) and their softmax
          p_invalid [B]                      probs5[:, 4]
        coverage / combined add:
          containment_logit [B]              raw logit, UAV inside the reference block
          overlap_logit [B], overlap_ratio [B]   footprint overlap ratio = sigmoid(overlap_logit)
        debug_dir is accepted for signature compatibility with PARCASGM_v5 and unused, as upstream.
        """
        B = patches.size(0)
        feats = [self.encode_patch(patches[:, i]) for i in range(5)]   # one sgm pass per patch
        uav_desc = feats[4]
        tile_descs = torch.stack(feats[:4], dim=1)                     # [B, 4, K*D]

        u = 1.0
        known_coords = torch.tensor([[-u, -u], [-u, u], [u, -u], [u, u]],
                                    dtype=torch.float32, device=patches.device)
        coord_embs = self.coord_encoder(known_coords).unsqueeze(0).repeat(B, 1, 1)

        sims = self.tile_similarities(uav_desc, tile_descs)
        tile_probs = torch.softmax(sims, dim=1)
        pos_prior = self.similarity_prior(tile_probs)

        neighbor_feats = tile_descs + coord_embs if self.add_patch_coord else tile_descs
        ctx_desc = self.neighbors_cross_attn(uav_desc, neighbor_feats)

        combined = torch.cat([uav_desc, ctx_desc], dim=1)
        pos_pred = self.pos_regressor(torch.cat([combined, pos_prior], dim=1))
        dir_pred = self.dir_regressor(combined)
        if not return_aux:
            return pos_pred, dir_pred

        out = dict(pos_pred=pos_pred, dir_pred=dir_pred, similarities=sims, tile_probs=tile_probs,
                   pos_prior=pos_prior, uav_descriptor=uav_desc, context_descriptor=ctx_desc)
        out.update(self.detector_outputs(sims, uav_desc, ctx_desc))
        return out

    def detector_outputs(self, sims, uav_desc, ctx_desc):
        """Outputs of the enabled detector heads from the shared features (the detector part of
        forward(..., return_aux=True)); also used on frozen or cached features."""
        out = {}
        if self.has_fifth_logit or self.has_adaptive_fifth_logit:
            logits5 = (self.fifth_logit(sims) if self.has_fifth_logit
                       else self.adaptive_fifth_logit(uav_desc, ctx_desc, sims))
            probs5 = torch.softmax(logits5, dim=1)
            out.update(logits5=logits5, probs5=probs5, p_invalid=probs5[:, -1])
        if self.has_coverage_head:
            raw = self.coverage_head(uav_desc, ctx_desc, sims)
            out.update(containment_logit=raw[:, 0], overlap_logit=raw[:, 1],
                       overlap_ratio=torch.sigmoid(raw[:, 1]))
        return out

    def forward_aux(self, patches):
        """Auxiliary-output interface: same as model(patches, return_aux=True)."""
        return self(patches, return_aux=True)

    # ------------------------------------------------------------------ detector parameters
    def named_detector_parameters(self):
        return [(n, p) for n, p in self.named_parameters() if n.split('.', 1)[0] in DETECTOR_MODULES]

    def detector_parameters(self):
        return [p for _, p in self.named_detector_parameters()]

    def detector_state_keys(self):
        return [k for k in self.state_dict() if k.split('.', 1)[0] in DETECTOR_MODULES]

    # ------------------------------------------------------------------ checkpoints
    def load_bearing_checkpoint(self, checkpoint, map_location='cpu'):
        """Load an original Bearing-UAV checkpoint (or one saved from this class).

        checkpoint: path, a {'model_state_dict': ...} dict as saved by Bearing-UAV, or a bare
        state dict; a DataParallel/DDP 'module.' prefix is removed. Only detector parameters may
        be absent from the checkpoint; any other missing key, any unexpected key (e.g. detector
        weights the current mode does not have) or a shape mismatch raises before anything is
        loaded. Returns the sorted detector keys left at their initial values.
        """
        if isinstance(checkpoint, (str, os.PathLike)):
            checkpoint = torch.load(checkpoint, map_location=map_location, weights_only=True)
        state = checkpoint.get('model_state_dict', checkpoint)
        if state and all(k.startswith('module.') for k in state):
            state = {k[len('module.'):]: v for k, v in state.items()}

        own = self.state_dict()
        missing = sorted(set(own) - set(state))
        unexpected = sorted(set(state) - set(own))
        bad_missing = sorted(set(missing) - set(self.detector_state_keys()))
        shape = [f'{k}: {tuple(state[k].shape)} vs {tuple(own[k].shape)}'
                 for k in set(state) & set(own) if state[k].shape != own[k].shape]
        if bad_missing or unexpected or shape:
            raise RuntimeError(f'checkpoint incompatible with CoverageBearingUAV(mode={self.mode!r}): '
                               f'missing non-detector keys {bad_missing}, unexpected keys '
                               f'{unexpected}, shape mismatches {sorted(shape)}')
        self.load_state_dict(state, strict=False)
        return missing

    @classmethod
    def from_bearing_checkpoint(cls, checkpoint, mode='baseline', map_location='cpu', **kwargs):
        """Build a model and load `checkpoint` (see load_bearing_checkpoint). Detector heads
        absent from the checkpoint keep their initialization."""
        model = cls(mode=mode, **kwargs)
        model.load_bearing_checkpoint(checkpoint, map_location=map_location)
        return model
