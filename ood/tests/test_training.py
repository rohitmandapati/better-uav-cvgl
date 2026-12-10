"""CPU tests for ood/train_coverage.py and ood/feature_cache.py.
Run from better-uav-cvgl/:   python -m pytest ood/tests -q

Unit tests use a randomly initialised model (no ImageNet download) on 64x64 inputs; the
end-to-end test runs the training CLI on the synthetic data root of test_shift_dataset.py.
"""
import contextlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader

OOD = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(OOD), str(Path(__file__).resolve().parent)]
import feature_cache as fc  # noqa: E402
import shift_dataset as sd  # noqa: E402
import train_coverage as tc  # noqa: E402
from losses import LossWeights  # noqa: E402
from models import DETECTOR_MODULES, CoverageBearingUAV  # noqa: E402
from models.bearing import BEARING_V5A_KWARGS, PARCASGM_v5a  # noqa: E402
from shift_geometry import RSI  # noqa: E402
from test_shift_dataset import CITY_DIR, city_pattern, synth_metadata, uav_color  # noqa: E402

B, HW = 4, 64
NULL = contextlib.nullcontext


@pytest.fixture(scope='module', autouse=True)
def offline_vgg():
    vgg16 = torchvision.models.vgg16
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torchvision.models, 'vgg16', lambda *a, **k: vgg16(weights=None))
        yield


@pytest.fixture(scope='module')
def released(tmp_path_factory):
    """A 'released' Bearing-UAV checkpoint: random PARCASGM_v5a with active BatchNorm."""
    torch.manual_seed(0)
    ref = PARCASGM_v5a(**BEARING_V5A_KWARGS)
    with torch.no_grad():
        for m in ref.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.uniform_(0.5, 1.5); m.bias.uniform_(-0.1, 0.1)
                m.running_mean.uniform_(-0.1, 0.1); m.running_var.uniform_(0.5, 1.5)
    path = tmp_path_factory.mktemp('ckpt') / 'best_model.pth'
    torch.save({'model_state_dict': ref.state_dict()}, path)
    return str(path)


def make_model(mode, released):
    torch.manual_seed(1)
    model = CoverageBearingUAV(mode=mode)
    model.load_bearing_checkpoint(released)
    return model


def args_for(mode, strategy, *extra):
    return tc.parse_args(['--mode', mode, '--strategy', strategy, '--out', 'unused', *extra])


def make_batch(seed=0, inside=(1, 0, 1, 0)):
    g = torch.Generator().manual_seed(seed)
    inside = torch.tensor(inside, dtype=torch.float32)
    return {'patches': torch.randn(len(inside), 5, 3, HW, HW, generator=g), 'position': torch.randn(len(inside), 2, generator=g),
            'heading': torch.randn(len(inside), 2, generator=g), 'inside': inside,
            'overlap': torch.rand(len(inside), generator=g), 'case': torch.where(inside > 0, 1, 4),
            'row': torch.arange(len(inside)), 'index': torch.arange(len(inside))}


def scaler():
    return torch.amp.GradScaler('cpu', enabled=False)


def inherited_keys(model):
    return [k for k in model.state_dict() if k.split('.', 1)[0] not in DETECTOR_MODULES]


def snapshot(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------------------------- frozen
@pytest.mark.parametrize('mode', ['fifth_logit', 'coverage', 'combined', 'adaptive_fifth_logit'])
def test_frozen_training_keeps_inherited_state(released, mode):
    model, args = make_model(mode, released), args_for(mode, 'frozen')
    shared, det = tc.configure_trainable(model, 'frozen')
    assert shared == [] and len(det) == len(model.detector_parameters())
    opt = tc.build_optimizer(shared, det, args)
    x = make_batch(9)['patches']
    model.eval()
    with torch.no_grad():
        pose0 = model(x)
    before = snapshot(model)
    tc.set_train_mode(model, 'frozen', training=True)
    assert all(not m.training for n, m in model.named_modules() if n and n.split('.')[0] not in DETECTOR_MODULES)
    assert all(getattr(model, d).training for d in DETECTOR_MODULES if hasattr(model, d))
    for s in range(4):
        terms, stepped = tc.train_step(model, opt, scaler(), make_batch(s), args, NULL, LossWeights())
        assert stepped and torch.isfinite(terms['total'])
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in inherited_keys(model))     # params + BN buffers
    for k in model.detector_state_keys():
        assert not torch.equal(before[k], after[k]), k                             # every head tensor moved
    model.eval()
    with torch.no_grad():
        pose1 = model(x)
    assert torch.equal(pose0[0], pose1[0]) and torch.equal(pose0[1], pose1[1])


@pytest.mark.parametrize('mode', ['fifth_logit', 'coverage', 'combined', 'adaptive_fifth_logit'])
def test_detector_outputs_match_forward(released, mode):
    model = make_model(mode, released).eval()
    with torch.no_grad():
        aux = model(make_batch()['patches'], return_aux=True)
        det = model.detector_outputs(aux['similarities'], aux['uav_descriptor'], aux['context_descriptor'])
    assert det and all(torch.equal(det[k], aux[k]) for k in det)


# ---------------------------------------------------------------------------------- fine-tuning
def test_finetune_updates_shared_and_detector_but_not_vgg(released):
    model = make_model('coverage', released)
    args = args_for('coverage', 'finetune', '--shared-lr', '1e-3')
    shared, det = tc.configure_trainable(model, 'finetune')
    opt = tc.build_optimizer(shared, det, args)
    assert [(g['name'], g['lr']) for g in opt.param_groups] == [('shared', 1e-3), ('detector', 1e-3)]
    before = snapshot(model)
    tc.set_train_mode(model, 'finetune', training=True)
    for s in range(2):
        tc.train_step(model, opt, scaler(), make_batch(s), args, NULL, LossWeights())
    after = model.state_dict()
    changed = lambda prefix: any(not torch.equal(before[k], after[k]) for k in after if k.startswith(prefix))  # noqa: E731
    for prefix in ('csmg.', 'coord_encoder.', 'neighbors_cross_attn.', 'pos_regressor.', 'dir_regressor.',
                   'coverage_head.'):
        assert changed(prefix), prefix
    assert not changed('backbone.') and not changed('sgm.backbone.')                 # VGG-16 frozen
    bn = [k for k in after if 'running_mean' in k]
    assert any(not torch.equal(before[k], after[k]) for k in bn)                    # BN trains here


def test_unfreeze_backbone_option(released):
    model = make_model('baseline', released)
    shared, _ = tc.configure_trainable(model, 'finetune', unfreeze_backbone=True)
    assert all(p.requires_grad for p in model.backbone.parameters())
    assert len(shared) == len(list(model.parameters()))


@pytest.mark.parametrize('mode,strategy', [('fifth_logit', 'frozen'), ('coverage', 'frozen'), ('combined', 'frozen'),
                                           ('baseline', 'finetune'), ('fifth_logit', 'finetune'),
                                           ('coverage', 'finetune'), ('combined', 'finetune'),
                                           ('adaptive_fifth_logit', 'frozen'), ('adaptive_fifth_logit', 'finetune')])
def test_optimizer_holds_each_parameter_once(released, mode, strategy):
    model = make_model(mode, released)
    assert model.sgm.module is model.csmg and model.sgm.backbone is model.backbone        # upstream aliases
    assert len(list(model.named_parameters(remove_duplicate=False))) > len(list(model.parameters()))
    shared, det = tc.configure_trainable(model, strategy)
    opt = tc.build_optimizer(shared, det, args_for(mode, strategy))
    ids = [id(p) for g in opt.param_groups for p in g['params']]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
    lrs = {g['name']: g['lr'] for g in opt.param_groups}
    assert lrs == ({'detector': 1e-3} if strategy == 'frozen' else
                   {'shared': 1e-5} if mode == 'baseline' else {'shared': 1e-5, 'detector': 1e-3})


def test_regression_only_skips_all_invalid_batches(released):
    model, args = make_model('baseline', released), args_for('baseline', 'finetune')
    shared, det = tc.configure_trainable(model, 'finetune')
    opt = tc.build_optimizer(shared, det, args)
    tc.set_train_mode(model, 'finetune', training=True)
    before = snapshot(model)
    terms, stepped = tc.train_step(model, opt, scaler(), make_batch(inside=(0, 0, 0, 0)), args, NULL, LossWeights())
    assert terms is None and not stepped and opt.state == {}
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())        # incl. BN buffers
    terms, stepped = tc.train_step(model, opt, scaler(), make_batch(), args, NULL, LossWeights())
    assert stepped and set(terms) == {'position', 'heading', 'total', 'n_valid'}


def test_invalid_cli_combinations():
    with pytest.raises(SystemExit):
        tc.parse_args(['--mode', 'baseline', '--strategy', 'frozen', '--out', 'x'])
    with pytest.raises(SystemExit):
        tc.parse_args(['--mode', 'coverage', '--strategy', 'finetune', '--feature-cache', 'c', '--out', 'x'])


# ---------------------------------------------------------------------------------- feature cache
class ListDataset(torch.utils.data.Dataset):
    def __init__(self, n):
        self.items = []
        for i in range(n):
            b = make_batch(100 + i, inside=(i % 2,))
            self.items.append({k: v[0] for k, v in b.items()} | {'index': torch.tensor(i), 'row': torch.tensor(i)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


@pytest.mark.parametrize('mode', ['fifth_logit', 'combined', 'adaptive_fifth_logit'])
def test_cached_and_image_training_are_equivalent(released, mode):
    data = ListDataset(12)
    loader = DataLoader(data, batch_size=B, shuffle=False)
    base = make_model('baseline', released)
    tensors = fc.extract(base, loader, torch.device('cpu'), NULL)
    cache = fc.CachedFeatures(tensors, len(data))
    assert set(tensors) == set(fc.FEATURES + fc.LABELS) and tensors['uav_descriptor'].shape == (12, 1024)
    args = args_for(mode, 'frozen')
    runs = []
    for cached in (False, True):
        model = make_model(mode, released)
        shared, det = tc.configure_trainable(model, 'frozen')
        opt = tc.build_optimizer(shared, det, args)
        tc.set_train_mode(model, 'frozen', training=True)
        losses = []
        for _ in range(2):                              # two passes over the same batches
            for batch in DataLoader(cache if cached else data, batch_size=B, shuffle=False):
                terms, _ = tc.train_step(model, opt, scaler(), batch, args, NULL, LossWeights(), cached=cached)
                losses.append(terms['total'].item())
        runs.append(({k: v.clone() for k, v in model.state_dict().items() if k.split('.')[0] in DETECTOR_MODULES}, losses))
    (s0, l0), (s1, l1) = runs
    assert l0 == l1 and all(torch.equal(s0[k], s1[k]) for k in s0)


def test_stale_cache_is_rejected(tmp_path, released):
    data = ListDataset(4)
    tensors = fc.extract(make_model('baseline', released), DataLoader(data, batch_size=2), torch.device('cpu'), NULL)
    meta = dict(fc.expected_meta('ck-sha', 'off'), manifest_sha256='m-sha')
    tc.atomic_save(dict(meta=meta, tensors=tensors), fc.cache_path(str(tmp_path), 'x/train.csv.gz'))
    manifest = pd.DataFrame({'row': np.arange(4), 'case': tensors['case'].numpy()})
    info = {'path': 'x/train.csv.gz', 'content_sha256': 'm-sha'}
    assert len(fc.CachedFeatures.open(str(tmp_path), info, 'ck-sha', manifest, 'off')) == 4
    for bad in (dict(info, content_sha256='other'),):
        with pytest.raises(ValueError, match='stale'):
            fc.CachedFeatures.open(str(tmp_path), bad, 'ck-sha', manifest, 'off')
    with pytest.raises(ValueError, match='stale'):
        fc.CachedFeatures.open(str(tmp_path), info, 'other-checkpoint', manifest, 'off')
    with pytest.raises(ValueError, match='stale'):
        fc.CachedFeatures.open(str(tmp_path), info, 'ck-sha', manifest, 'fp16')
    with pytest.raises(ValueError, match='rows'):
        fc.CachedFeatures.open(str(tmp_path), info, 'ck-sha', manifest.assign(row=manifest.row + 1), 'off')


# ---------------------------------------------------------------------------------- end to end
@pytest.fixture(scope='module')
def synth_run_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp('e2e') / 'Bearing_UAV_90K'
    (root / 'city_rsi').mkdir(parents=True)
    for city in CITY_DIR:
        Image.fromarray(city_pattern(city)).save(root / 'city_rsi' / f'{RSI[city]}.jpg', format='PNG', compress_level=1)
    df = synth_metadata()
    for i, p in enumerate(df.target_path):
        path = root.parent / p[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.tile(uav_color(i), (256, 256, 1))).save(path, format='PNG')
    meta = root / 'dset' / 'metadata' / 'metadata.csv'
    meta.parent.mkdir(parents=True)
    df.to_csv(meta, index=False)
    man = root.parent / 'manifests'
    P, info = sd.training_manifest(df, sd.SamplingConfig(seed=0, pairs=8))
    sd.save_manifest(P, str(man / 'train.csv.gz'), info, str(meta))
    for grid in (True, False):
        V = sd.evaluation_manifest(df, 'val', grid=grid)
        sd.save_manifest(V, str(man / f'val_{"grid" if grid else "continuous"}.csv.gz'), {'split': 'val'}, str(meta))
    return root, man


def cli(released, root, man, out, *extra):
    return ['--mode', 'coverage', '--strategy', 'frozen', '--checkpoint', released, '--data', str(root),
            '--dset', 'dset', '--train-manifest', str(man / 'train.csv.gz'),
            '--val-manifest', f'grid={man}/val_grid.csv.gz', f'continuous={man}/val_continuous.csv.gz',
            '--out', str(out), '--batch-size', '4', '--workers', '0', '--val-limit', '1', '--device', 'cpu',
            '--log-every', '1', *extra]


def test_training_cli_end_to_end_with_resume(released, synth_run_inputs, tmp_path):
    root, man = synth_run_inputs
    out = tmp_path / 'run'
    tc.main(cli(released, root, man, out, '--epochs', '1'))
    for f in ('config.json', 'history.csv', 'validation_metrics.json', 'last_model.pth', 'best_model.pth',
              'fig_training.png', 'predictions/grid_initial.csv.gz', 'predictions/continuous_best.csv.gz'):
        assert (out / f).exists(), f
    H = pd.read_csv(out / 'history.csv')
    assert H.epoch.tolist() == [0, 1] and H.global_step.iloc[-1] == 2
    ck = torch.load(out / 'last_model.pth', weights_only=True)
    assert ck['arch']['mode'] == 'coverage' and ck['epoch'] == 1 and ck['global_step'] == 2
    model = CoverageBearingUAV(**ck['arch'])
    model.load_state_dict(ck['model_state_dict'], strict=True)                       # strict extended load
    src = torch.load(released, weights_only=True)['model_state_dict']
    assert all(torch.equal(src[k], ck['model_state_dict'][k]) for k in src)          # frozen: inherited intact
    broken = dict(ck['model_state_dict'])
    broken.pop('coverage_head.mlp.0.weight')
    with pytest.raises(RuntimeError):
        CoverageBearingUAV(**ck['arch']).load_state_dict(broken, strict=True)
    M = json.load(open(out / 'validation_metrics.json'))
    assert M['selection']['best_epoch'] == 1 and set(M['thresholds']) == {'grid', 'continuous', 'pooled'}
    assert 'coverage_head' in M['thresholds']['pooled'] and 'localization_vs_initial' in M
    cfg = json.load(open(out / 'config.json'))
    assert cfg['manifests']['train'][0]['split'] == 'train' and set(cfg['manifests']['val']) == {'grid', 'continuous'}
    assert cfg['checkpoint_sha256'] and cfg['metadata_sha256'] and cfg['parameters']['trainable'] == 542146
    assert not (out / 'best_pose_constrained.pth').exists()                          # frozen: not applicable
    assert set(json.load(open(out / 'validation_metrics.json'))['checkpoint_policies']) == {'unconstrained'}

    with pytest.raises(ValueError, match='detector_lr'):
        tc.main(cli(released, root, man, out, '--epochs', '2', '--resume', str(out / 'last_model.pth'),
                    '--detector-lr', '0.5'))
    tc.main(cli(released, root, man, out, '--epochs', '2', '--resume', str(out / 'last_model.pth')))
    H = pd.read_csv(out / 'history.csv')
    ck2 = torch.load(out / 'last_model.pth', weights_only=True)
    assert H.epoch.tolist() == [0, 1, 2] and ck2['global_step'] == 4 and ck2['epoch'] == 2
    assert ck2['optimizer']['state'][0]['step'].item() == 4                         # optimizer state resumed


def test_manifest_checks_reject_wrong_split_and_dataset(synth_run_inputs, tmp_path):
    root, man = synth_run_inputs
    df = pd.read_csv(root / 'dset' / 'metadata' / 'metadata.csv')
    sha = tc.sha256_file(root / 'dset' / 'metadata' / 'metadata.csv')
    tc.verify_manifest(str(man / 'train.csv.gz'), 'train', df, sha)
    with pytest.raises(ValueError, match='not in the val split'):
        tc.verify_manifest(str(man / 'train.csv.gz'), 'val', df, sha)
    with pytest.raises(ValueError, match='different metadata'):
        tc.verify_manifest(str(man / 'val_grid.csv.gz'), 'val', df, 'another-dataset')


# ---------------------------------------------------------------------------------- pose-constrained selection
def test_unshifted_errors_count_each_observation_once():
    grid = pd.DataFrame({'row': [7, 7, 9, 9], 'kind': ['unshifted', 'grid', 'unshifted', 'grid'],
                         'pos_err_m': [10.0, 99, 20.0, 99], 'head_err_deg': [2.0, 50, 4.0, 50]})
    cont = pd.DataFrame({'row': [7, 9, 11], 'kind': ['unshifted', 'unshifted', 'unshifted'],
                         'pos_err_m': [12.0, 20.0, 30.0], 'head_err_deg': [2.0, 4.0, 6.0]})
    pos, head, n = tc.unshifted_errors([grid, cont])
    assert n == 3 and pos == pytest.approx((11 + 20 + 30) / 3) and head == pytest.approx(4.0)   # row 7 averaged once
    assert tc.unshifted_errors([grid.assign(kind='grid')])[2] == 0


def test_pose_constraint_boundary():
    lim = tc.pose_limits({'pose_unshifted_pos_err_m': 10.0, 'pose_unshifted_head_err_deg': 5.0}, 1.10, 1.10)
    assert lim == pytest.approx({'pos_err_m': 11.0, 'head_err_deg': 5.5})
    row = lambda p, h: {'pose_unshifted_pos_err_m': p, 'pose_unshifted_head_err_deg': h}   # noqa: E731
    assert tc.satisfies_pose_constraint(row(11.0, 5.5), lim)                           # exactly 110% passes
    assert not tc.satisfies_pose_constraint(row(11.01, 5.0), lim)
    assert not tc.satisfies_pose_constraint(row(10.0, 5.51), lim)                      # heading alone fails
    assert not tc.satisfies_pose_constraint(row(float('nan'), 5.0), lim)


@pytest.mark.parametrize('pos_errors,expect_constrained', [([12.0, 10.5, 10.9, 20.0], 3), ([12.0, 13.0, 11.5, 20.0], None)])
def test_constrained_and_unconstrained_selection(pos_errors, expect_constrained):
    lim = tc.pose_limits({'pose_unshifted_pos_err_m': 10.0, 'pose_unshifted_head_err_deg': 5.0}, 1.10, 1.10)
    auroc = [0.80, 0.75, 0.78, 0.90]
    best = dict(epoch=None, value=-np.inf, tiebreak=np.inf)
    best_pc = dict(best)
    for ep, (a, p) in enumerate(zip(auroc, pos_errors), 1):                            # same logic as main()
        row = {'selection': a, 'selection_tiebreak': 0.5, 'pose_unshifted_pos_err_m': p, 'pose_unshifted_head_err_deg': 5.0}
        if tc.is_better(row, best):
            best = dict(epoch=ep, value=a, tiebreak=0.5)
        if tc.satisfies_pose_constraint(row, lim) and tc.is_better(row, best_pc):
            best_pc = dict(epoch=ep, value=a, tiebreak=0.5)
    assert best['epoch'] == 4 and best_pc['epoch'] == expect_constrained


@pytest.mark.parametrize('ratio,saved', [('1000', True), ('0', False)])
def test_finetune_cli_records_both_policies(released, synth_run_inputs, tmp_path, ratio, saved):
    root, man = synth_run_inputs
    out = tmp_path / 'ft'
    args = cli(released, root, man, out, '--epochs', '1', '--pose-max-position-ratio', ratio,
               '--pose-max-heading-ratio', ratio)
    args[args.index('coverage')], args[args.index('frozen')] = 'combined', 'finetune'
    tc.main(args)
    assert (out / 'best_model.pth').exists() and (out / 'best_pose_constrained.pth').exists() == saved
    pol = json.load(open(out / 'validation_metrics.json'))['checkpoint_policies']
    assert pol['unconstrained']['epoch'] == 1 and pol['unconstrained']['checkpoint'] == 'best_model.pth'
    pc = pol['pose_constrained']
    H = pd.read_csv(out / 'history.csv')
    ref = H.set_index('epoch').loc[0]
    assert pc['reference']['unshifted_pos_err_m'] == pytest.approx(ref.pose_unshifted_pos_err_m)
    assert pc['reference']['unique_unshifted_observations'] == 1                    # --val-limit 1: grid + continuous share it
    assert pc['limits']['pos_err_m'] == pytest.approx(float(ratio) * ref.pose_unshifted_pos_err_m)
    assert pc['satisfied'] == saved and (pc['epoch'] == 1) == saved
    if saved:
        assert pc['feasible_epochs'] == [1] and set(pc['thresholds']) == {'grid', 'continuous', 'pooled'}
        assert set(pc['auroc']['grid']) == {'fifth_logit', 'coverage_head'} and 'unshifted_head_err_deg' in pc
        ck = torch.load(out / 'best_pose_constrained.pth', weights_only=True)
        assert ck['epoch'] == 1 and ck['best_pose_constrained']['epoch'] == 1
    else:
        assert pc['feasible_epochs'] == [] and 'no trained epoch satisfied' in pc['note']


# ---------------------------------------------------------------------------------- adaptive fifth logit (E7/E8)
def test_finetune_adaptive_loss_reaches_intended_shared_parameters(released):
    model = make_model('adaptive_fifth_logit', released)
    tc.configure_trainable(model, 'finetune')
    tc.set_train_mode(model, 'finetune', training=True)
    batch = make_batch()
    out = tc.model_outputs(model, batch, 'finetune', cached=False)
    from losses import fifth_logit_loss
    fifth_logit_loss(out['logits5'], batch['inside']).backward()                    # detector term only
    def grad_sum(prefix):
        gs = [p.grad.abs().sum().item() for n, p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
        return sum(gs), len(gs)
    for prefix in ('adaptive_fifth_logit.', 'csmg.', 'neighbors_cross_attn.', 'coord_encoder.'):
        total, n = grad_sum(prefix)
        assert n > 0 and total > 0, prefix                                          # detector gradient arrives
    for prefix in ('pos_regressor.', 'dir_regressor.', 'backbone.'):
        assert grad_sum(prefix)[0] == 0, prefix                                     # pose heads, frozen VGG: none


def test_adaptive_head_memorizes_cached_features(released):
    g = torch.Generator().manual_seed(5)
    n = 32
    t = {'uav_descriptor': torch.randn(n, 1024, generator=g), 'context_descriptor': torch.randn(n, 1024, generator=g),
         'similarities': torch.rand(n, 4, generator=g) * 0.4 + 0.3, 'pos_pred': torch.zeros(n, 2),
         'dir_pred': torch.zeros(n, 2), 'position': torch.zeros(n, 2), 'heading': torch.zeros(n, 2),
         'inside': (torch.rand(n, generator=g) > 0.5).float(), 'overlap': torch.rand(n, generator=g),
         'case': torch.ones(n, dtype=torch.long), 'row': torch.arange(n), 'index': torch.arange(n)}
    cache = fc.CachedFeatures(t, n)
    model, args = make_model('adaptive_fifth_logit', released), args_for('adaptive_fifth_logit', 'frozen')
    shared, det = tc.configure_trainable(model, 'frozen')
    opt = tc.build_optimizer(shared, det, args)
    tc.set_train_mode(model, 'frozen', training=True)
    batch = next(iter(DataLoader(cache, batch_size=n)))
    first = tc.train_step(model, opt, scaler(), batch, args, NULL, LossWeights(), cached=True)[0]['none'].item()
    for _ in range(150):
        terms, _ = tc.train_step(model, opt, scaler(), batch, args, NULL, LossWeights(), cached=True)
    with torch.no_grad():
        l5 = model.detector_outputs(t['similarities'], t['uav_descriptor'], t['context_descriptor'])['logits5']
    from losses import fifth_logit_log_odds
    valid_pred = (-fifth_logit_log_odds(l5)) > 0
    assert terms['none'].item() < 0.05 < first and (valid_pred == (t['inside'] > 0.5)).all()   # random labels memorized


def test_existing_scalar_checkpoints_still_load_and_modes_do_not_mix(released, tmp_path):
    e1 = make_model('fifth_logit', released)
    old_arch = dict(mode='fifth_logit', none_logit_init=0.0, coverage_hidden_dims=[256, 64])   # E1-E6 metadata
    path = tmp_path / 'e1.pth'
    tc.atomic_save(dict(model_state_dict=e1.state_dict(), arch=old_arch), path)
    ck = torch.load(path, weights_only=True)
    again = CoverageBearingUAV(**ck['arch'])
    again.load_state_dict(ck['model_state_dict'], strict=True)
    assert not hasattr(again, 'adaptive_fifth_logit') and again.fifth_logit.logit.item() == e1.fifth_logit.logit.item()
    with pytest.raises(RuntimeError):
        CoverageBearingUAV(mode='adaptive_fifth_logit').load_state_dict(ck['model_state_dict'], strict=True)
    with pytest.raises(RuntimeError):
        CoverageBearingUAV(mode='fifth_logit').load_state_dict(make_model('adaptive_fifth_logit', released).state_dict(),
                                                              strict=True)


def test_adaptive_cli_strict_reload_and_extended_eval(released, synth_run_inputs, tmp_path, monkeypatch):
    import eval_shift
    import shift_geometry as geo
    root, man = synth_run_inputs
    out = tmp_path / 'e7'
    args = cli(released, root, man, out, '--epochs', '1')
    args[args.index('coverage')] = 'adaptive_fifth_logit'
    tc.main(args)
    ck = torch.load(out / 'best_model.pth', weights_only=True)
    assert ck['arch'] == dict(mode='adaptive_fifth_logit', none_logit_init=0.0, coverage_hidden_dims=[256, 64],
                              adaptive_hidden_dims=[256, 64])
    model = CoverageBearingUAV(**ck['arch'])
    model.load_state_dict(ck['model_state_dict'], strict=True)
    src = torch.load(released, weights_only=True)['model_state_dict']
    assert all(torch.equal(src[k], ck['model_state_dict'][k]) for k in src)         # frozen: inherited intact
    M = json.load(open(out / 'validation_metrics.json'))
    assert 'adaptive_fifth_logit' in M['best']['grid']['scores'] and 'fifth_logit' not in M['best']['grid']['scores']
    assert 'adaptive_fifth_logit' in M['thresholds']['pooled']
    V = pd.read_csv(out / 'predictions' / 'grid_best.csv.gz', float_precision='round_trip')
    assert {'adaptive_fifth_valid_logit', 'adaptive_p_invalid'} <= set(V) and 'fifth_valid_logit' not in V

    # extended Test 1 evaluation of the checkpoint on the first validation observation (CPU, fp32 like the run)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    df = pd.read_csv(root / 'dset' / 'metadata' / 'metadata.csv')
    # plan the whole validation split (shift directions depend on its length), keep observation 0
    P = geo.plan(df, geo.split_indices(len(df), 'val'), geo.DEFAULT_D, 0, grid=True, tiles=[0, 1, 2, 3])
    P = P[P['sample'] == 0].reset_index(drop=True)
    ev = SimpleNamespace(bearing=str(OOD.parent / 'external' / 'bearinguav'), data=str(root), extended=str(out / 'best_model.pth'),
                         precision='run', batch=1, workers=0)
    E = eval_shift.run_model(P, ev, 4)
    assert ev.precision_resolved == 'fp32' and {'adaptive_fifth_valid_logit', 'adaptive_p_invalid'} <= set(E)
    assert 'fifth_valid_logit' not in E
    want = V[V['sample'] == 0].sort_values('index').adaptive_fifth_valid_logit.to_numpy()
    assert np.allclose(E.adaptive_fifth_valid_logit.to_numpy(), want, atol=1e-4)


# ---------------------------------------------------------------------------------- E9 / E10 training policies
from losses import compute_losses, fifth_logit_loss, masked_pose_losses  # noqa: E402

AF = 'adaptive_fifth_logit'
E9 = ('--pose-supervision', 'case1', '--detector-shared-grad', 'all')
E10 = ('--pose-supervision', 'case1', '--detector-shared-grad', 'case1')


def case_batch(cases, seed=0):
    b = make_batch(seed, inside=tuple(float(c <= 2) for c in cases))
    b['case'] = torch.tensor(cases)
    return b


def ft_setup(released, *extra):
    model, args = make_model(AF, released), args_for(AF, 'finetune', *extra)
    shared, det = tc.configure_trainable(model, 'finetune')
    opt = tc.build_optimizer(shared, det, args)
    tc.set_train_mode(model, 'finetune', training=True)
    return model, args, opt


def inherited_params(model):
    return [(n, p) for n, p in model.named_parameters() if n.split('.', 1)[0] not in DETECTOR_MODULES]


def head_state(model):
    return {k: v.clone() for k, v in model.state_dict().items() if k.startswith(AF + '.')}


def test_default_policies_reproduce_e8_step(released):
    batch = case_batch((1, 2, 3, 4))
    m_new, args, opt_new = ft_setup(released)                                       # defaults: inside / all
    assert (args.pose_supervision, args.detector_shared_grad) == ('inside', 'all')
    terms_new, _ = tc.train_step(m_new, opt_new, scaler(), batch, args, NULL, LossWeights())
    m_old, _, opt_old = ft_setup(released)                                           # E8 step, pre-policy code
    out = tc.model_outputs(m_old, batch, 'finetune', False)
    terms_old = compute_losses(out, batch, AF, LossWeights(), pose_in_objective=True)
    opt_old.zero_grad(set_to_none=True)
    terms_old['total'].backward()
    opt_old.step()
    assert all(torch.equal(terms_new[k], terms_old[k]) for k in terms_old)
    new, old = m_new.state_dict(), m_old.state_dict()
    assert all(torch.equal(new[k], old[k]) for k in new)


def test_e9_detector_gradients_reach_inherited_network_from_cases_2_to_4(released):
    model, args, _ = ft_setup(released, *E9)
    batch = case_batch((2, 3, 4, 3))
    out = tc.model_outputs(model, batch, 'finetune', False)
    L = compute_losses(out, batch, AF, LossWeights(), pose_supervision='case1')
    assert L['n_valid'] == 0 and L['position'].item() == 0
    L['total'].backward()
    for prefix in ('csmg.', 'neighbors_cross_attn.', 'coord_encoder.', AF + '.'):
        assert sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                   if n.startswith(prefix) and p.grad is not None) > 0, prefix


@pytest.mark.parametrize('case', [1, 2, 3, 4])
def test_e10_updates_the_adaptive_head_on_every_case(released, case):
    model, args, opt = ft_setup(released, *E10)
    before = head_state(model)
    terms, stepped = tc.train_step(model, opt, scaler(), case_batch((case,) * 4), args, NULL, LossWeights())
    after = model.state_dict()
    assert stepped and torch.isfinite(terms['total']) and all(not torch.equal(before[k], after[k]) for k in before)


def test_e10_batch_without_case1_leaves_inherited_state_bit_identical(released):
    model, args, opt = ft_setup(released, *E10)
    tc.train_step(model, opt, scaler(), case_batch((1, 2, 3, 1)), args, NULL, LossWeights())      # fills AdamW state
    inh = inherited_params(model)
    assert all(opt.state[p] for n, p in inh if p.requires_grad and n.startswith('csmg.'))
    snap = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith(AF + '.')}
    opt_snap = {id(p): {k: v.clone() for k, v in opt.state[p].items()} for _, p in inh if opt.state[p]}
    head0 = head_state(model)
    terms, stepped = tc.train_step(model, opt, scaler(), case_batch((2, 3, 4, 2), seed=1), args, NULL, LossWeights())
    assert stepped and terms['n_valid'] == 0 and torch.isfinite(terms['total'])
    after = model.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in snap.items())        # params, BN running stats, batch counts
    assert all(p.grad is None for _, p in inh)                            # no zero tensors -> no AdamW decay / moments
    for _, p in inh:
        if id(p) in opt_snap:
            assert all(torch.equal(v, opt.state[p][k]) for k, v in opt_snap[id(p)].items())
    assert all(not torch.equal(head0[k], after[k]) for k in head0)
    assert all(m.training for m in model.modules())                       # training states restored


def shared_grads(model):
    return {n: p.grad.clone() for n, p in inherited_params(model) if p.grad is not None}


def reference_grads(released, batch, live=()):
    """Shared-network gradients when Cases 2-4 send rejection gradients only through the paths in `live`
    ('uav', 'ctx', 'denominator'); live=() is the intended E10 routing (Case 1 rows only)."""
    model, _, _ = ft_setup(released, *E10)
    c1 = batch['case'] == 1
    o1 = model(batch['patches'][c1], return_aux=True)                     # Case 1: trainable forward
    model.eval()                                                         # Cases 2-4: eval mode, with grad
    o0 = model(batch['patches'][~c1], return_aux=True)
    model.train()
    sims, uav, ctx = (o0[k] for k in ('similarities', 'uav_descriptor', 'context_descriptor'))
    s5 = model.adaptive_fifth_logit.rejection_logit(uav if 'uav' in live else uav.detach(),
                                                    ctx if 'ctx' in live else ctx.detach(), sims.detach())
    l5 = torch.cat([sims if 'denominator' in live else sims.detach(), s5], dim=1)
    pos, head, _ = masked_pose_losses(o1['pos_pred'], o1['dir_pred'], batch['position'][c1], batch['heading'][c1],
                                      torch.ones(int(c1.sum())))
    rejection = fifth_logit_loss(torch.cat([o1['logits5'], l5]), torch.cat([batch['inside'][c1], batch['inside'][~c1]]))
    (0.8 * pos + 0.2 * head + rejection).backward()
    return shared_grads(model)


def test_e10_mixed_batch_shared_gradients_come_only_from_case1(released):
    batch = case_batch((1, 2, 3, 1), seed=2)
    model, _, _ = ft_setup(released, *E10)
    out = tc.routed_outputs(model, batch)
    compute_losses(out, batch, AF, LossWeights(), pose_supervision='case1')['total'].backward()
    got, ref = shared_grads(model), reference_grads(released, batch)
    assert got.keys() == ref.keys() and len(got) > 0
    for k in ref:
        assert torch.allclose(got[k], ref[k], rtol=1e-5, atol=1e-8), k
    for leak in ('uav', 'ctx', 'denominator'):                           # each undetached path would leak
        leaky = reference_grads(released, batch, live=(leak,))
        assert any(not torch.allclose(leaky[k], ref[k], rtol=1e-5, atol=1e-8) for k in ref), leak


@pytest.mark.parametrize('cases', [(2, 3, 4, 4), (1, 2, 3, 4), (1,)])
@pytest.mark.parametrize('policy', [E9, E10])
def test_zero_and_singleton_case1_batches(released, cases, policy):
    model, args, opt = ft_setup(released, *policy)
    terms, stepped = tc.train_step(model, opt, scaler(), case_batch(cases, seed=3), args, NULL, LossWeights())
    assert stepped and terms['n_valid'] == sum(c == 1 for c in cases)
    assert all(torch.isfinite(terms[k]) for k in ('position', 'heading', 'none', 'total'))
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_e10_training_keeps_inference_and_checkpoints_compatible(released):
    model, args, opt = ft_setup(released, *E10)
    x = make_batch(9)['patches']
    tc.train_step(model, opt, scaler(), case_batch((1, 2, 3, 4)), args, NULL, LossWeights())
    again = CoverageBearingUAV(mode=AF)
    again.load_state_dict(model.state_dict(), strict=True)
    model.eval(); again.eval()
    with torch.no_grad():
        a, b = model(x, return_aux=True), again(x, return_aux=True)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_policy_cli_validation_and_resume_defaults():
    for bad in (['--mode', 'fifth_logit', '--strategy', 'finetune', '--pose-supervision', 'case1'],
                ['--mode', AF, '--strategy', 'frozen', '--pose-supervision', 'case1'],
                ['--mode', AF, '--strategy', 'finetune', '--detector-shared-grad', 'case1']):     # E10 needs case1 pose
        with pytest.raises(SystemExit):
            tc.parse_args(bad + ['--out', 'x'])
    e8 = vars(args_for(AF, 'finetune'))
    old = {k: v for k, v in e8.items() if k not in ('pose_supervision', 'detector_shared_grad')}   # pre-E9 checkpoint
    assert tc.resume_config_diff(old, args_for(AF, 'finetune')) == {}
    assert set(tc.resume_config_diff(old, args_for(AF, 'finetune', *E9))) == {'pose_supervision'}
    e10 = vars(args_for(AF, 'finetune', *E10))
    assert set(tc.resume_config_diff(e10, args_for(AF, 'finetune', *E9))) == {'detector_shared_grad'}


def test_e10_cli_records_policies_and_rejects_policy_change_on_resume(released, synth_run_inputs, tmp_path):
    root, man = synth_run_inputs
    out = tmp_path / 'e10'
    args = cli(released, root, man, out, '--epochs', '1', *E10)
    args[args.index('coverage')], args[args.index('frozen')] = AF, 'finetune'
    tc.main(args)
    cfg = json.load(open(out / 'config.json'))
    ck = torch.load(out / 'last_model.pth', weights_only=True)
    for c in (cfg, ck['config']):
        assert (c['pose_supervision'], c['detector_shared_grad']) == ('case1', 'case1')
    pol = json.load(open(out / 'validation_metrics.json'))['checkpoint_policies']
    assert set(pol) == {'unconstrained', 'pose_constrained'}
    H = pd.read_csv(out / 'history.csv')
    assert {'val_grid_none', 'val_grid_position', 'val_grid_case12_pos_err_mean_m'} <= set(H)
    with pytest.raises(ValueError, match='detector_shared_grad'):
        resume = cli(released, root, man, out, '--epochs', '2', '--resume', str(out / 'last_model.pth'), *E9)
        resume[resume.index('coverage')], resume[resume.index('frozen')] = AF, 'finetune'
        tc.main(resume)
