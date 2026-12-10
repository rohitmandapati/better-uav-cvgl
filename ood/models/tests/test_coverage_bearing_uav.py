"""CPU tests for ood/models (CoverageBearingUAV).

Run from better-uav-cvgl/:   python -m pytest ood/models/tests -q

Synthetic tests use random weights (no ImageNet download; the upstream constructor's
vgg16(pretrained=True) is redirected to a random init) and 64x64 inputs. The zero-initialised
BatchNorm in the non-local blocks is randomised so the whole encoder path is exercised.
Tests on the released checkpoint, the Bearing-UAV-90K images and the stored GPU predictions of
the original model (outputs/baselines/original_90k/) are skipped when those files are absent.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from ood.models import MODES, CoverageBearingUAV  # noqa: E402
from ood.models.bearing import BEARING_DIR, BEARING_V5A_KWARGS, PARCASGM_v5a  # noqa: E402

CKPT = BEARING_DIR / 'Bearing_UAV' / 'cross_view' / 'best_model.pth'
BASELINE_CSV = REPO / 'outputs' / 'baselines' / 'original_90k' / 'test_results96bc.csv'
B, HW = 2, 64

COVERAGE_KEYS = {f'coverage_head.mlp.{i}.{p}' for i in (0, 2, 4) for p in ('weight', 'bias')}
ADAPTIVE_KEYS = {f'adaptive_fifth_logit.mlp.{i}.{p}' for i in (0, 2, 4) for p in ('weight', 'bias')}
NEW_KEYS = {'baseline': set(), 'fifth_logit': {'fifth_logit.logit'}, 'coverage': COVERAGE_KEYS,
            'combined': COVERAGE_KEYS | {'fifth_logit.logit'}, 'adaptive_fifth_logit': ADAPTIVE_KEYS}
FIFTH = {'logits5': (B, 5), 'probs5': (B, 5), 'p_invalid': (B,)}
COVER = {'containment_logit': (B,), 'overlap_logit': (B,), 'overlap_ratio': (B,)}
COMMON = {'pos_pred': (B, 2), 'dir_pred': (B, 2), 'similarities': (B, 4), 'tile_probs': (B, 4),
          'pos_prior': (B, 2), 'uav_descriptor': (B, 1024), 'context_descriptor': (B, 1024)}
AUX_SHAPES = {'baseline': COMMON, 'fifth_logit': COMMON | FIFTH, 'coverage': COMMON | COVER,
              'combined': COMMON | FIFTH | COVER, 'adaptive_fifth_logit': COMMON | FIFTH}


# ---------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope='module', autouse=True)
def offline_vgg():
    """Upstream hard-codes vgg16(pretrained=True). Every comparison here shares one state dict or
    loads a checkpoint, so ImageNet initialisation is irrelevant; use random init, stay offline."""
    vgg16 = torchvision.models.vgg16
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torchvision.models, 'vgg16', lambda *a, **k: vgg16(weights=None))
        yield


@pytest.fixture(scope='module')
def ref_state():
    """State dict of a randomly initialised upstream PARCASGM_v5a (the 'original checkpoint')."""
    torch.manual_seed(0)
    ref = PARCASGM_v5a(**BEARING_V5A_KWARGS)
    with torch.no_grad():
        for m in ref.modules():
            if isinstance(m, nn.BatchNorm2d):   # zero-init BN would make the non-local blocks identity
                m.weight.uniform_(0.5, 1.5); m.bias.uniform_(-0.1, 0.1)
                m.running_mean.uniform_(-0.1, 0.1); m.running_var.uniform_(0.5, 1.5)
    return {k: v.clone() for k, v in ref.state_dict().items()}


@pytest.fixture(scope='module')
def make_ref(ref_state):
    def make():
        ref = PARCASGM_v5a(**BEARING_V5A_KWARGS)
        ref.load_state_dict(ref_state)
        return ref.eval()
    return make


@pytest.fixture(scope='module')
def make_model(ref_state):
    def make(mode, **kwargs):
        torch.manual_seed(1)   # deterministic detector-head init
        model = CoverageBearingUAV(mode=mode, **kwargs)
        model.load_bearing_checkpoint({'model_state_dict': ref_state})
        return model.eval()
    return make


@pytest.fixture(scope='module')
def models(make_model):
    """One eval-mode model per mode, for tests that do not change parameters or buffers."""
    return {mode: make_model(mode) for mode in MODES}


@pytest.fixture(scope='module')
def x():
    return torch.randn(B, 5, 3, HW, HW, generator=torch.Generator().manual_seed(2))


# ---------------------------------------------------------------------------------- interface
@pytest.mark.parametrize('mode', MODES)
def test_legacy_forward_interface(models, x, mode):
    model = models[mode]
    captured = []   # Test 1-style hook on the similarity module must keep working
    handle = model.sim_pos_prior.cos.register_forward_hook(lambda m, i, o: captured.append(o))
    try:
        with torch.no_grad():
            out = model(x)
            out_debug = model(x, '')              # upstream signature forward(patches, debug_dir)
            aux = model.forward_aux(x)
    finally:
        handle.remove()
    assert isinstance(out, tuple) and len(out) == 2
    pos, dir_ = out
    assert pos.shape == (B, 2) and dir_.shape == (B, 2)
    assert torch.equal(out_debug[0], pos) and torch.equal(out_debug[1], dir_)
    assert len(captured) == 3 and torch.equal(captured[0], aux['similarities'])


@pytest.mark.parametrize('mode', MODES)
def test_aux_output_dimensions(models, x, mode):
    model = models[mode]
    with torch.no_grad():
        aux = model.forward_aux(x)
        aux_kw = model(x, return_aux=True)
    assert {k: tuple(v.shape) for k, v in aux.items()} == AUX_SHAPES[mode]
    assert aux_kw.keys() == aux.keys() and all(torch.equal(aux[k], aux_kw[k]) for k in aux)
    if model.has_coverage_head:
        assert torch.equal(aux['overlap_ratio'], torch.sigmoid(aux['overlap_logit']))
        assert ((aux['overlap_ratio'] > 0) & (aux['overlap_ratio'] < 1)).all()
    assert {n for n, _ in model.named_detector_parameters()} == NEW_KEYS[mode]


def test_coverage_head_architecture(models):
    head = models['coverage'].coverage_head.mlp
    assert [type(l) for l in head] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    dims = [(l.in_features, l.out_features) for l in head if isinstance(l, nn.Linear)]
    assert dims == [(2052, 256), (256, 64), (64, 2)]
    assert models['combined'].coverage_head.mlp[0].in_features == 2052


def test_coverage_input_dim_follows_config():
    torch.manual_seed(0)
    # upstream requires coord_enc_dims[-1] == feature_dim (coordinate embedding added to descriptors)
    model = CoverageBearingUAV(mode='combined', feature_dim=64, num_clusters=2, reduction_ratio=2,
                               coord_enc_dims=[16, 32, 64]).eval()
    assert model.coverage_in_dim == 2 * 64 + (2 * 64) // 2 + 4 == 196
    assert model.coverage_head.mlp[0].in_features == 196
    with torch.no_grad():
        aux = model.forward_aux(torch.randn(B, 5, 3, HW, HW))
    assert aux['uav_descriptor'].shape == (B, 128) and aux['context_descriptor'].shape == (B, 64)
    assert aux['containment_logit'].shape == (B,)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        CoverageBearingUAV(mode='energy')


# ---------------------------------------------------------------------------------- fifth logit
@pytest.mark.parametrize('mode', ['fifth_logit', 'combined'])
def test_five_way_softmax_normalization(make_model, x, mode):
    model = make_model(mode)
    for b in (0.0, 2.0, -3.0, 40.0, -40.0):
        with torch.no_grad():
            model.fifth_logit.logit.fill_(b)
            aux = model.forward_aux(x)
        l5, p5 = aux['logits5'], aux['probs5']
        assert torch.equal(l5[:, :4], aux['similarities'])
        assert torch.equal(l5[:, 4], torch.full((B,), b))
        assert torch.allclose(p5.sum(dim=1), torch.ones(B), atol=1e-6)
        assert (p5 >= 0).all() and (p5 <= 1).all()
        assert torch.allclose(p5, torch.softmax(l5.double(), dim=1).float(), atol=1e-7)
        assert torch.equal(aux['p_invalid'], p5[:, 4])
    assert torch.allclose(aux['p_invalid'], torch.zeros(B), atol=1e-12)   # b = -40
    assert CoverageBearingUAV(mode=mode, none_logit_init=1.5).fifth_logit.logit.item() == 1.5


@pytest.mark.parametrize('mode', ['fifth_logit', 'combined'])
def test_conditional_position_prior_equivalence(make_model, x, mode):
    model = make_model(mode)
    with torch.no_grad():
        uav = model.encode_patch(x[:, 4])
        tiles = torch.stack([model.encode_patch(x[:, i]) for i in range(4)], dim=1)
        upstream_prior = model.sim_pos_prior(uav, tiles)   # unmodified upstream module
        aux = model.forward_aux(x)
    assert torch.equal(aux['pos_prior'], upstream_prior)

    # P(tile k | valid block) from the 5-way softmax = original 4-way softmax -> same prior
    cond = aux['probs5'][:, :4] / (1 - aux['p_invalid']).unsqueeze(1)
    assert torch.allclose(cond, aux['tile_probs'], atol=1e-6)
    assert torch.allclose(model.similarity_prior(cond), upstream_prior, atol=1e-6)

    # no spatial coordinate for the fifth logit; position regressor input unchanged (2048 + 2)
    assert model.sim_pos_prior.rel_coords.shape == (4, 2)
    assert model.pos_regressor[0].in_features == model.reg_in_dim + 2 == 2050

    # the fifth logit moves p_invalid but never the prior or the pose
    for b in (-5.0, 5.0):
        with torch.no_grad():
            model.fifth_logit.logit.fill_(b)
            aux_b = model.forward_aux(x)
        assert not torch.allclose(aux_b['p_invalid'], aux['p_invalid'])
        for k in ('pos_prior', 'pos_pred', 'dir_pred'):
            assert torch.equal(aux_b[k], aux[k])


# ---------------------------------------------------------------------------------- pose parity
@pytest.mark.parametrize('mode', MODES)
def test_pose_matches_bearing_uav_eval(make_ref, models, x, mode):
    ref = make_ref()
    with torch.no_grad():
        ref_pos, ref_dir = ref(x)
        pos, dir_ = models[mode](x)
        aux = models[mode].forward_aux(x)
    for got_pos, got_dir in ((pos, dir_), (aux['pos_pred'], aux['dir_pred'])):
        assert torch.equal(got_pos, ref_pos) and torch.equal(got_dir, ref_dir)


def test_pose_matches_bearing_uav_train(make_ref, make_model, x):
    """Train mode: BatchNorm uses batch statistics and updates running stats identically."""
    ref, model = make_ref().train(), make_model('combined').train()
    ref_pos, ref_dir = ref(x)
    aux = model.forward_aux(x)
    assert torch.equal(aux['pos_pred'], ref_pos) and torch.equal(aux['dir_pred'], ref_dir)
    own = model.state_dict()
    assert all(torch.equal(v, own[k]) for k, v in ref.state_dict().items())


# ---------------------------------------------------------------------------------- gradients
@pytest.mark.parametrize('mode', ['fifth_logit', 'coverage', 'combined', 'adaptive_fifth_logit'])
def test_gradients_reach_new_heads(make_model, x, mode):
    model = make_model(mode).train()
    aux = model.forward_aux(x)
    loss = 0.0
    if 'probs5' in aux:         # sample 0 invalid (class 4), sample 1 on tile p1 (class 0)
        loss = loss + F.nll_loss(torch.log(aux['probs5']), torch.tensor([4, 0]))
    if model.has_coverage_head:
        loss = loss + F.binary_cross_entropy_with_logits(aux['containment_logit'], torch.tensor([0., 1.]))
        loss = loss + F.binary_cross_entropy(aux['overlap_ratio'], torch.tensor([0.2, 0.9]))
    loss.backward()
    for name, p in model.named_detector_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name

    # pose losses do not depend on, and so never update, detector parameters
    model.zero_grad(set_to_none=True)
    aux = model.forward_aux(x)
    (aux['pos_pred'].square().sum() + aux['dir_pred'].square().sum()).backward()
    assert all(p.grad is None for p in model.detector_parameters())
    assert model.pos_regressor[0].weight.grad is not None


# ---------------------------------------------------------------------------------- checkpoints
@pytest.mark.parametrize('mode', MODES)
def test_checkpoint_compatibility(ref_state, make_ref, tmp_path, x, mode):
    path = tmp_path / 'best_model.pth'
    torch.save({'model_state_dict': ref_state}, path)   # Bearing-UAV checkpoint format

    model = CoverageBearingUAV(mode=mode)
    assert set(model.state_dict()) == set(ref_state) | NEW_KEYS[mode]   # new keys = detectors only
    assert set(model.load_bearing_checkpoint(path)) == NEW_KEYS[mode]
    own = model.state_dict()
    assert all(torch.equal(v, own[k]) for k, v in ref_state.items())
    model = CoverageBearingUAV.from_bearing_checkpoint(path, mode=mode).eval()
    with torch.no_grad():
        assert torch.equal(model(x)[0], make_ref()(x)[0])

    # DataParallel / DDP prefix
    prefixed = {'module.' + k: v for k, v in ref_state.items()}
    assert set(CoverageBearingUAV(mode=mode).load_bearing_checkpoint(prefixed)) == NEW_KEYS[mode]

    # a missing non-detector key or an unknown key is an error, not a silent partial load
    broken = dict(ref_state)
    broken.pop('pos_regressor.0.weight')
    with pytest.raises(RuntimeError, match='pos_regressor.0.weight'):
        CoverageBearingUAV(mode=mode).load_bearing_checkpoint(broken)
    with pytest.raises(RuntimeError, match='not_a_param'):
        CoverageBearingUAV(mode=mode).load_bearing_checkpoint(ref_state | {'not_a_param': torch.zeros(1)})


def test_extended_checkpoint_round_trip(make_model):
    src = make_model('combined')
    with torch.no_grad():
        src.fifth_logit.logit.fill_(0.7)
    dst = CoverageBearingUAV(mode='combined')
    assert dst.load_bearing_checkpoint(src.state_dict()) == []
    assert dst.fifth_logit.logit.item() == pytest.approx(0.7)
    assert all(torch.equal(a, b) for a, b in zip(src.coverage_head.parameters(), dst.coverage_head.parameters()))
    with pytest.raises(RuntimeError, match='coverage_head'):   # combined weights into fifth_logit mode
        CoverageBearingUAV(mode='fifth_logit').load_bearing_checkpoint(src.state_dict())


# ---------------------------------------------------------------------------------- released model
needs_ckpt = pytest.mark.skipif(not CKPT.exists(), reason=f'pretrained checkpoint not found: {CKPT}')


@needs_ckpt
@pytest.mark.parametrize('mode', MODES)
def test_pretrained_checkpoint_loads(mode):
    model = CoverageBearingUAV(mode=mode)
    assert set(model.load_bearing_checkpoint(CKPT)) == NEW_KEYS[mode]


@needs_ckpt
@pytest.mark.skipif(not BASELINE_CSV.exists(), reason=f'baseline predictions not found: {BASELINE_CSV}')
def test_pretrained_baseline_reproduces_original_predictions():
    """First test-split rows of the original 9,000-sample evaluation (run on GPU)."""
    import pandas as pd
    from cvphr.models.posaglreg.models import RSBlockDatasetPA_v3q
    from cvphr.utils.utils_transform import transform_pipeline3

    rows = pd.read_csv(BASELINE_CSV, nrows=4)
    cols = ['p1_path', 'p2_path', 'p3_path', 'p4_path', 'target_path']
    paths = [[BEARING_DIR / r[c][2:] for c in cols] for _, r in rows.iterrows()]
    if not all(p.exists() for ps in paths for p in ps):
        pytest.skip('Bearing-UAV-90K images not found')
    tf = transform_pipeline3()   # the upstream test-time transform (ToTensor + Normalize)
    x = torch.stack([torch.stack([tf(RSBlockDatasetPA_v3q.load_cvimg_to_rgb_pil(str(p))) for p in ps])
                     for ps in paths])

    ref = PARCASGM_v5a(**BEARING_V5A_KWARGS)
    ref.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True)['model_state_dict'])
    model = CoverageBearingUAV.from_bearing_checkpoint(CKPT, mode='baseline').eval()
    with torch.no_grad():
        ref_pos, ref_dir = ref.eval()(x)
        pos, dir_ = model(x)
    assert torch.equal(pos, ref_pos) and torch.equal(dir_, ref_dir)   # same weights, same device

    # vs. the stored GPU predictions: CPU/GPU arithmetic differs (measured max ~6e-4 normalised
    # units = 0.02 m on 8 samples); 5e-3 units = 0.16 m
    stored_pos = torch.tensor(rows[['x_pred', 'y_pred']].to_numpy(), dtype=torch.float32)
    stored_dir = torch.tensor(rows[['x_cosa_pred', 'y_sina_pred']].to_numpy(), dtype=torch.float32)
    assert torch.allclose(pos, stored_pos, atol=5e-3, rtol=0)
    assert torch.allclose(dir_, stored_dir, atol=5e-3, rtol=0)


# ---------------------------------------------------------------------------------- adaptive fifth logit
def test_adaptive_head_architecture_and_size(models):
    head = models['adaptive_fifth_logit'].adaptive_fifth_logit.mlp
    assert [type(l) for l in head] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    assert [(l.in_features, l.out_features) for l in head if isinstance(l, nn.Linear)] == [(2052, 256), (256, 64), (64, 1)]
    assert sum(p.numel() for p in head.parameters()) == 542081


def test_adaptive_logit_varies_with_observation_and_context(models, x):
    model = models['adaptive_fifth_logit']
    same_uav = x.clone()
    same_uav[1, 4] = same_uav[0, 4]                              # same UAV image, different reference tiles
    with torch.no_grad():
        s5_obs = model.forward_aux(x)['logits5'][:, 4]           # distinct observations
        s5_ctx = model.forward_aux(same_uav)['logits5'][:, 4]
    assert s5_obs[0] != s5_obs[1]                                # observation-dependent (scalar b is constant)
    assert s5_ctx[0] != s5_ctx[1]                                # same UAV image, different satellite context


def test_adaptive_five_way_softmax_and_conditional_prior(make_model, x):
    model = make_model('adaptive_fifth_logit')
    with torch.no_grad():
        uav = model.encode_patch(x[:, 4])
        tiles = torch.stack([model.encode_patch(x[:, i]) for i in range(4)], dim=1)
        upstream_prior = model.sim_pos_prior(uav, tiles)
        aux = model.forward_aux(x)
    l5, p5 = aux['logits5'], aux['probs5']
    assert torch.equal(l5[:, :4], aux['similarities'])
    assert torch.allclose(p5.sum(1), torch.ones(B), atol=1e-6) and torch.equal(aux['p_invalid'], p5[:, 4])
    s5 = model.adaptive_fifth_logit.rejection_logit(aux['uav_descriptor'], aux['context_descriptor'], aux['similarities'])
    assert torch.equal(l5[:, 4:], s5)
    cond = p5[:, :4] / (1 - aux['p_invalid']).unsqueeze(1)                       # P(tile | valid)
    assert torch.allclose(cond, aux['tile_probs'], atol=1e-6)
    assert torch.equal(aux['pos_prior'], upstream_prior)
    assert model.pos_regressor[0].in_features == model.reg_in_dim + 2 == 2050     # no coordinate for s_5
    with torch.no_grad():                                                         # head weights never move the pose
        for p in model.adaptive_fifth_logit.parameters():
            p.add_(torch.randn_like(p))
        aux2 = model.forward_aux(x)
    assert not torch.allclose(aux2['p_invalid'], aux['p_invalid'])
    for k in ('pos_prior', 'pos_pred', 'dir_pred', 'tile_probs'):
        assert torch.equal(aux2[k], aux[k])
