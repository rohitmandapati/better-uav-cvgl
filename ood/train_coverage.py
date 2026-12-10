"""Train CoverageBearingUAV variants on shifted-block manifests (ood/shift_dataset.py).

Strategies (--strategy)
  frozen    every inherited Bearing-UAV parameter and buffer is frozen and kept in eval mode;
            the shared features are computed under no_grad and only the detector heads
            (FifthLogit / AdaptiveFifthLogit / CoverageHead) train. Pose outputs stay exactly the pretrained ones.
            Optional: --feature-cache DIR trains the same heads on features cached by
            ood/feature_cache.py (no VGG pass per epoch).
  finetune  VGG-16 stays frozen (as in Bearing-UAV training; --unfreeze-backbone to train it);
            scene-graph encoder, coordinate encoder, cross-attention, pose regressors and the
            detector heads train. Two AdamW groups: shared (--shared-lr) and detector
            (--detector-lr). With --mode baseline this is the regression-only control.

Training policies (adaptive_fifth_logit + finetune only; the defaults reproduce E1-E8):
  --pose-supervision case1       pose losses on Case 1 rows only (E9, E10); detector labels unchanged
  --detector-shared-grad case1   only Case 1 rows send rejection gradients into the inherited network;
                                 Cases 2-4 update the adaptive head only (E10, routed_outputs)

Objective (ood/losses.py): 0.8 L_position + 0.2 L_heading on Cases 1-2 only (default), plus the detector
terms of the mode. Under 'frozen' the pose terms are logged but left out of the optimized total.

Validation each epoch (and once before training, 'epoch 0' = the initialized model) on each
validation manifest (default: Test 1 grid and continuous plans of the validation split).
Selection (validation only): detector modes -> mean validation AUROC (Cases 1-2 vs 3-4) over the
validation sets and enabled detectors; baseline -> lowest mean valid-pair pose loss. Only trained
epochs (>= 1) can be selected. Thresholds for every score are calibrated on the selected epoch's
validation predictions (risk = error > 64 m, budget 10%).

Outputs in --out: config.json, history.csv, validation_metrics.json, last_model.pth,
best_model.pth, predictions/<set>_{initial,last,best}.csv.gz, fig_*.png/.pdf.

Run from better-uav-cvgl/ (see ood/TRAINING.md for the experiment commands):
  python ood/train_coverage.py --mode coverage --strategy frozen --out outputs/training/e2
  python ood/train_coverage.py --mode coverage --strategy frozen --train-limit 64 --val-limit 8 \
      --epochs 1 --out /tmp/smoke                                  # smoke test
"""
import argparse, contextlib, gzip, hashlib, json, math, os, random, sys, time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coverage_metrics import calibrate_all, evaluate, heading_error_deg, position_error_m, selection_value
from losses import POSE_SUPERVISION, LossWeights, compute_losses
from models import DETECTOR_MODULES, MODES, CoverageBearingUAV
from shift_dataset import (DATA, DSET, CityImages, ShiftedBlockDataset, _sidecar, check_split, git_rev,
                           load_manifest, load_metadata)

STRATEGIES = ('frozen', 'finetune')
# training-policy keys added after E1-E8; checkpoints without them used these values
RESUME_DEFAULTS = {'pose_supervision': 'inside', 'detector_shared_grad': 'all'}
RELEASED = 'external/bearinguav/Bearing_UAV/cross_view/best_model.pth'
MANIFESTS = 'outputs/shift_dataset'
# config keys that must match when resuming
RESUME_KEYS = ('mode', 'strategy', 'checkpoint', 'train_manifest', 'val_manifest', 'seed', 'batch_size',
               'shared_lr', 'detector_lr', 'weight_decay', 'position_weight', 'heading_weight',
               'lambda_none', 'lambda_containment', 'lambda_overlap', 'amp', 'grad_clip',
               'unfreeze_backbone', 'none_logit_init', 'scheduler', 'train_limit', 'val_limit',
               'pose_max_position_ratio', 'pose_max_heading_ratio', 'pose_supervision', 'detector_shared_grad',
               'feature_cache', 'data', 'dset')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a('--mode', choices=MODES, required=True, help='architecture mode')
    a('--strategy', choices=STRATEGIES, required=True)
    a('--checkpoint', default=RELEASED, help='released Bearing-UAV checkpoint to initialize from')
    a('--resume', default='', help="continue a run from its last_model.pth (strict loading)")
    a('--data', default=DATA, help='Bearing-UAV-90K root')
    a('--dset', default=DSET)
    a('--train-manifest', nargs='+', default=[f'{MANIFESTS}/train_seed0_epoch0.csv.gz'],
      help='one manifest reused every epoch, or one per epoch (cycled)')
    a('--val-manifest', nargs='+', default=[f'grid={MANIFESTS}/val_grid.csv.gz',
                                            f'continuous={MANIFESTS}/val_continuous.csv.gz'],
      help='name=path validation manifests (validation split only)')
    a('--feature-cache', default='', help='frozen strategy: directory written by ood/feature_cache.py')
    a('--out', required=True, help='run directory')
    a('--seed', type=int, default=0)
    a('--epochs', type=int, default=10)
    a('--batch-size', type=int, default=16)
    a('--workers', type=int, default=8)
    a('--shared-lr', type=float, default=1e-5)
    a('--detector-lr', type=float, default=1e-3)
    a('--weight-decay', type=float, default=1e-4)
    a('--scheduler', choices=['none', 'cosine'], default='none', help='per-step cosine decay to 0')
    a('--position-weight', type=float, default=0.8)
    a('--heading-weight', type=float, default=0.2)
    a('--lambda-none', type=float, default=1.0)
    a('--lambda-containment', type=float, default=1.0)
    a('--lambda-overlap', type=float, default=1.0)
    a('--none-logit-init', type=float, default=0.0)
    a('--unfreeze-backbone', action='store_true', help='finetune: also train VGG-16')
    a('--amp', choices=['auto', 'off', 'fp16', 'bf16'], default='auto', help='auto = fp16 on CUDA, off on CPU')
    a('--device', default='auto', help="'auto', 'cpu', 'cuda', 'cuda:1', ...")
    a('--grad-clip', type=float, default=None, help='max gradient norm (default: no clipping)')
    a('--train-limit', type=int, default=0, help='use the first N rows of each training manifest')
    a('--val-limit', type=int, default=0, help='use the first N observations of each validation manifest')
    a('--log-every', type=int, default=50, help='optimizer steps between progress lines')
    a('--pose-max-position-ratio', type=float, default=1.10,
      help='best_pose_constrained.pth (finetune, detector modes): unshifted validation position error '
           '<= ratio x epoch-0 value')
    a('--pose-max-heading-ratio', type=float, default=1.10, help='same, for the heading error')
    a('--pose-supervision', choices=POSE_SUPERVISION, default='inside',
      help="pose-supervised rows: 'inside' = Cases 1-2 (E1-E8), 'case1' = Case 1 only (E9, E10)")
    a('--detector-shared-grad', choices=['all', 'case1'], default='all',
      help="rows whose rejection loss reaches the inherited network: 'all' (E1-E9) or 'case1' (E10; "
           "Cases 2-4 update only the adaptive head)")
    args = ap.parse_args(argv)
    if (args.pose_supervision, args.detector_shared_grad) != ('inside', 'all'):
        if args.mode != 'adaptive_fifth_logit' or args.strategy != 'finetune':
            ap.error('--pose-supervision case1 / --detector-shared-grad case1 (E9/E10) require '
                     '--mode adaptive_fifth_logit --strategy finetune')
        if args.detector_shared_grad == 'case1' and args.pose_supervision != 'case1':
            ap.error('--detector-shared-grad case1 requires --pose-supervision case1 (E10)')
    if args.strategy == 'frozen' and args.mode == 'baseline':
        ap.error('baseline has no detector parameters to train under --strategy frozen')
    if args.feature_cache and args.strategy != 'frozen':
        ap.error('--feature-cache requires --strategy frozen')
    return args


# ---------------------------------------------------------------------------------- utilities
def sha256_file(path, decompress=False):
    h = hashlib.sha256()
    with (gzip.open(path, 'rb') if decompress and str(path).endswith('.gz') else open(path, 'rb')) as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(obj, path):
    tmp = f'{path}.tmp{os.getpid()}'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def resolve_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def amp_settings(amp, device):
    if amp == 'auto':
        amp = 'fp16' if device.type == 'cuda' else 'off'
    dtype = {'off': None, 'fp16': torch.float16, 'bf16': torch.bfloat16}[amp]
    ctx = (lambda: torch.autocast(device.type, dtype=dtype)) if dtype else contextlib.nullcontext
    return amp, ctx, torch.amp.GradScaler(device.type, enabled=(amp == 'fp16'))


def rng_state():
    """RNG states as tensors / plain lists, so checkpoints load with torch.load(weights_only=True)."""
    ns, ps = np.random.get_state(), random.getstate()
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'numpy': [ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])],
            'python': [ps[0], list(ps[1]), ps[2]]}


def set_rng_state(s):
    torch.set_rng_state(s['torch'])
    if s['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s['cuda'])
    n = s['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    random.setstate((s['python'][0], tuple(s['python'][1]), s['python'][2]))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------------- data
def verify_manifest(path, split, df, metadata_sha):
    """Load a manifest built by shift_dataset.py and check split, dataset identity and rows."""
    P = load_manifest(path)
    side = _sidecar(path)
    if not os.path.exists(side):
        raise FileNotFoundError(f'{path}: JSON sidecar {side} missing; rebuild with ood/shift_dataset.py')
    info = json.load(open(side))
    if info.get('metadata_sha256') != metadata_sha:
        raise ValueError(f'{path} was built from different metadata ({info.get("metadata_sha256")} != {metadata_sha})')
    check_split(P, len(df), split)
    if not (P.target_path.to_numpy() == df.target_path.to_numpy()[P.row.to_numpy()]).all():
        raise ValueError(f'{path}: target_path does not match the metadata rows')
    return P, dict(path=path, split=split, rows=len(P), content_sha256=sha256_file(path, decompress=True),
                   sidecar={k: info.get(k) for k in ('config', 'epoch', 'seed', 'grid', 'git', 'created', 'source')})


def limit_rows(P, n, by_observation=False):
    if not n:
        return P
    return P[P['sample'] < n].reset_index(drop=True) if by_observation else P.head(n).reset_index(drop=True)


def make_loader(ds, args, device, shuffle, epoch=0):
    g = torch.Generator().manual_seed(args.seed * 1_000_003 + epoch)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, generator=g, num_workers=args.workers,
                      pin_memory=device.type == 'cuda', drop_last=False)


# ---------------------------------------------------------------------------------- model
def configure_trainable(model, strategy, unfreeze_backbone=False):
    """Set requires_grad for the strategy; returns (shared, detector) trainable parameter lists."""
    if strategy == 'frozen':
        model.requires_grad_(False)
        for p in model.detector_parameters():
            p.requires_grad_(True)
    else:
        model.requires_grad_(True)
        if not unfreeze_backbone:
            model.backbone.requires_grad_(False)      # also sgm.backbone (same module)
    det_ids = {id(p) for p in model.detector_parameters()}
    detector = [p for p in model.detector_parameters() if p.requires_grad]
    shared = [p for p in model.parameters() if p.requires_grad and id(p) not in det_ids]
    return shared, detector


def set_train_mode(model, strategy, training=True):
    """finetune: whole model in train mode. frozen: inherited modules (incl. BatchNorm) in eval
    mode, only the detector heads in train mode."""
    if training and strategy == 'finetune':
        model.train()
        return
    model.eval()
    if training:
        for name in DETECTOR_MODULES:
            if hasattr(model, name):
                getattr(model, name).train()


def build_optimizer(shared, detector, args):
    groups = []
    if shared:
        groups.append({'params': shared, 'lr': args.shared_lr, 'name': 'shared'})
    if detector:
        groups.append({'params': detector, 'lr': args.detector_lr, 'name': 'detector'})
    ids = [id(p) for g in groups for p in g['params']]
    if len(ids) != len(set(ids)):
        raise RuntimeError('a parameter appears twice in the optimizer')
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def model_outputs(model, batch, strategy, cached, amp_ctx=contextlib.nullcontext):
    """Model outputs for a batch: full forward (finetune), frozen forward under no_grad + trainable
    detector heads (frozen), or detector heads on cached features.
    The no_grad pass and the trainable head pass use separate autocast regions: autocast caches
    low-precision weight copies per region, and a copy made under no_grad has no autograd history."""
    if cached:
        out = {k: batch[k] for k in ('pos_pred', 'dir_pred', 'similarities', 'uav_descriptor', 'context_descriptor')}
    elif strategy == 'frozen':
        with torch.no_grad(), amp_ctx():
            out = model(batch['patches'], return_aux=True)
    else:
        with amp_ctx():
            return model(batch['patches'], return_aux=True)
    with amp_ctx():
        out.update(model.detector_outputs(out['similarities'], out['uav_descriptor'], out['context_descriptor']))
    return out


def resume_config_diff(saved, args):
    """{key: (checkpoint value, requested value)} for resume-relevant settings that differ; keys absent
    from older checkpoints take RESUME_DEFAULTS (the behaviour those runs had)."""
    return {k: (saved.get(k, RESUME_DEFAULTS.get(k)), getattr(args, k)) for k in RESUME_KEYS
            if json.dumps(saved.get(k, RESUME_DEFAULTS.get(k))) != json.dumps(getattr(args, k))}


def routed_outputs(model, batch, amp_ctx=contextlib.nullcontext):
    """E10 training forward (--detector-shared-grad case1); inference is unchanged.

    Case 1 rows: ordinary trainable forward (pose and rejection losses reach the inherited trainable
    parameters). Cases 2-4 rows: inherited network under no_grad with every module in eval mode (no
    BatchNorm statistic update), then the adaptive head on the detached similarities, UAV descriptors
    and context descriptors, so their rejection loss updates the head only. The subsets are merged back
    into the original row order (compute_losses normalizes over the whole batch). Separate autocast
    regions for the no_grad pass and the trainable passes (see model_outputs). Module training states
    are restored after the no_grad pass."""
    case1 = batch['case'] == 1
    idx = {True: case1.nonzero(as_tuple=True)[0], False: (~case1).nonzero(as_tuple=True)[0]}
    parts = {}
    if len(idx[True]):
        with amp_ctx():
            parts[True] = model(batch['patches'][idx[True]], return_aux=True)
    if len(idx[False]):
        states = [(m, m.training) for m in model.modules()]
        model.eval()
        try:
            with torch.no_grad(), amp_ctx():
                out = model(batch['patches'][idx[False]], return_aux=True)
        finally:
            for m, training in states:
                m.training = training
        feats = [out[k].detach() for k in ('similarities', 'uav_descriptor', 'context_descriptor')]
        with amp_ctx():
            out.update(model.detector_outputs(*feats))
        parts[False] = out
    if len(parts) == 1:
        return next(iter(parts.values()))
    order = torch.cat([idx[True], idx[False]])
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=order.device)
    return {k: torch.cat([v, parts[False][k].to(v.dtype)])[inverse] for k, v in parts[True].items()
            if k in parts[False]}


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def train_step(model, optimizer, scaler, batch, args, amp_ctx, weights, cached=False, scheduler=None):
    """One optimizer step. Returns (loss terms, stepped). A regression-only (baseline) batch
    without valid pairs is skipped entirely, before the forward pass: no BatchNorm statistics,
    gradients, optimizer (AdamW decay / moments) or scaler update. Returns (None, False) then."""
    if args.mode == 'baseline' and not bool((batch['inside'] > 0.5).any()):
        return None, False
    if getattr(args, 'detector_shared_grad', 'all') == 'case1':
        out = routed_outputs(model, batch, amp_ctx)          # E10
    else:
        out = model_outputs(model, batch, args.strategy, cached, amp_ctx)
    terms = compute_losses(out, batch, args.mode, weights, pose_in_objective=args.strategy == 'finetune',
                           pose_supervision=getattr(args, 'pose_supervision', 'inside'))
    # set_to_none: parameters outside this batch's graph (the inherited network in an E10 batch
    # without Case 1) keep grad None, so AdamW applies neither weight decay nor moment updates to them
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(terms['total']).backward()
    if args.grad_clip:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], args.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    if scheduler is not None:
        scheduler.step()
    return terms, True


@torch.no_grad()
def predict(model, loader, manifest, args, device, amp_ctx, cached=False):
    """Validation predictions as a table (eval_shift.py column names plus detector outputs) and the
    raw tensors for the validation losses."""
    set_train_mode(model, args.strategy, training=False)
    keep = {k: [] for k in ('index', 'pos_pred', 'dir_pred', 'similarities', 'logits5', 'containment_logit',
                            'overlap_ratio')}
    for batch in loader:
        batch = to_device(batch, device)
        out = model_outputs(model, batch, args.strategy, cached, amp_ctx)
        keep['index'].append(batch['index'].cpu())
        for k in list(keep)[1:]:
            if k in out:
                keep[k].append(out[k].float().cpu())
    T = {k: torch.cat(v) for k, v in keep.items() if v}
    M = manifest.iloc[T['index'].numpy()].reset_index(drop=True)
    P = M[['sample', 'row', 'city', 'case', 'inside', 'overlap', 'kind', 'x_new', 'y_new', 'cos_t', 'sin_t',
           'shift_x_m', 'shift_y_m', 'theta']].copy()
    P.insert(0, 'index', T['index'].numpy())
    pos, d, s = T['pos_pred'].numpy(), T['dir_pred'].numpy(), T['similarities'].numpy()
    P['pred_x'], P['pred_y'], P['pred_cos'], P['pred_sin'] = pos[:, 0], pos[:, 1], d[:, 0], d[:, 1]
    P['pos_err_m'] = position_error_m(pos, P[['x_new', 'y_new']].to_numpy())
    P['head_err_deg'] = heading_error_deg(d, P[['cos_t', 'sin_t']].to_numpy())
    for t in range(4):
        P[f'sim{t + 1}'] = s[:, t]
    e = np.exp(s - s.max(1, keepdims=True))
    P['max_prob'] = (e / e.sum(1, keepdims=True)).max(1)
    if 'logits5' in T:        # scalar (fifth_valid_logit, p_invalid) or adaptive (adaptive_ prefix)
        l5, pre = T['logits5'], 'adaptive_' if args.mode == 'adaptive_fifth_logit' else ''
        P[f'{pre}fifth_valid_logit'] = (torch.logsumexp(l5[:, :4].double(), 1) - l5[:, 4].double()).numpy()
        P[f'{pre}p_invalid'] = torch.softmax(l5.double(), 1)[:, 4].numpy()
    if 'containment_logit' in T:
        P['containment_logit'] = T['containment_logit'].numpy()
        P['p_contained'] = torch.sigmoid(T['containment_logit'].double()).numpy()
        P['overlap_pred'] = T['overlap_ratio'].numpy()
    batch_all = {'position': torch.tensor(P[['x_new', 'y_new']].to_numpy()),
                 'heading': torch.tensor(P[['cos_t', 'sin_t']].to_numpy()),
                 'inside': torch.tensor(P.inside.to_numpy(bool), dtype=torch.float32),
                 'overlap': torch.tensor(P.overlap.to_numpy(), dtype=torch.float32),
                 'case': torch.tensor(P.case.to_numpy())}
    return P, T, batch_all


def validate(model, val_sets, args, device, amp_ctx, weights):
    """{set: (predictions, metrics, losses)} for every validation manifest."""
    res = {}
    for name, (manifest, loader, cached) in val_sets.items():
        P, T, b = predict(model, loader, manifest, args, device, amp_ctx, cached)
        terms = compute_losses(T, b, args.mode, weights, pose_in_objective=args.strategy == 'finetune',
                               pose_supervision=args.pose_supervision)
        res[name] = (P, evaluate(P, args.mode), {k: float(v) for k, v in terms.items()})
    return res


# ---------------------------------------------------------------------------------- logging
def flat_metrics(res, mode):
    row = {}
    for name, (P, m, terms) in res.items():
        for k, v in terms.items():
            row[f'val_{name}_{k}'] = v
        for s, sm in m['scores'].items():
            for k in ('auroc_C12_vs_C34', 'auroc_C2_vs_C3', 'auroc_C1_vs_C4', 'aupr_invalid', 'aurc',
                      'coverage_at_risk', 'accuracy'):
                if k in sm:
                    row[f'val_{name}_{s}_{k}'] = sm[k]
        if 'overlap_mae' in m:
            row[f'val_{name}_overlap_mae'] = m['overlap_mae']
        for g in ('unshifted', 'case12', 'all'):
            row[f'val_{name}_{g}_pos_err_mean_m'] = m['localization'][g]['pos_err_mean_m']
            row[f'val_{name}_{g}_head_err_mean_deg'] = m['localization'][g]['head_err_mean_deg']
        row[f'val_{name}_valid_pose_loss'] = m['valid_pose_loss']
    row['pose_unshifted_pos_err_m'], row['pose_unshifted_head_err_deg'], row['pose_unshifted_n'] = \
        unshifted_errors([r[0] for r in res.values()])
    row['selection'] = selection_value({n: r[1] for n, r in res.items()}, mode)
    # tie-breaker: mean validation detector loss (pose loss for baseline); lower is better
    keys = [k for k in ('none', 'containment', 'overlap') if k in next(iter(res.values()))[2]] or ['position']
    row['selection_tiebreak'] = float(np.mean([sum(r[2][k] for k in keys) for r in res.values()]))
    return row


def plot_history(H, out, val_names, mode):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analyze_shift import INK, SERIES, save, style
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
    tr = H[H.epoch >= 1]
    terms = [t for t in ('total', 'position', 'heading', 'none', 'containment', 'overlap') if f'train_{t}' in H]
    panels = [('Loss (total objective)', [('train', tr.epoch, tr.train_total, '-')] +
               [(f'val {n}', H.epoch, H[f'val_{n}_total'], '--') for n in val_names]),
              ('Training loss components', [(t, tr.epoch, tr[f'train_{t}'], '-') for t in terms if t != 'total'])]
    det = {'fifth_logit': ['fifth_logit'], 'coverage': ['coverage_head'], 'combined': ['fifth_logit', 'coverage_head'],
           'adaptive_fifth_logit': ['adaptive_fifth_logit'],
           'baseline': []}[mode] + ['max_cosine']
    panels.append(('Validation AUROC, Cases 1-2 vs 3-4',
                   [(f'{s} ({n})', H.epoch, H[f'val_{n}_{s}_auroc_C12_vs_C34'], '-' if i == 0 else '--')
                    for i, n in enumerate(val_names) for s in det]))
    if f'val_{val_names[0]}_overlap_mae' in H:
        panels.append(('Validation overlap MAE', [(n, H.epoch, H[f'val_{n}_overlap_mae'], '-') for n in val_names]))
    panels.append(('Unshifted validation position error (m)',
                   [(n, H.epoch, H[f'val_{n}_unshifted_pos_err_mean_m'], '-') for n in val_names]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.0))
    for ax, (title, series) in zip(np.atleast_1d(axes), panels):
        for i, (lab, x, y, ls) in enumerate(series):
            ax.plot(x, y, ls, color=SERIES[i % len(SERIES)], lw=2, marker='o', ms=4, label=lab)
        ax.set_title(title, color=INK, fontsize=9)
        ax.set_xlabel('epoch (0 = initialized model)')
        style(ax)
        if len(series) > 1:
            ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, 'fig_training')


def unshifted_errors(tables):
    """Mean position (m) and heading (deg) error over the genuinely unshifted validation pairs of all
    validation sets. The unshifted pair of an observation is identical in the grid and continuous sets,
    so errors are first averaged per original metadata row: each observation counts once.
    Returns (position, heading, number of unique observations)."""
    U = pd.concat([P.loc[P.kind == 'unshifted', ['row', 'pos_err_m', 'head_err_deg']] for P in tables])
    if not len(U):
        return float('nan'), float('nan'), 0
    U = U.groupby('row').mean()
    return float(U.pos_err_m.mean()), float(U.head_err_deg.mean()), int(len(U))


def pose_limits(reference, position_ratio, heading_ratio):
    """Localization limits from the epoch-0 (pretrained) history row."""
    return dict(pos_err_m=position_ratio * reference['pose_unshifted_pos_err_m'],
                head_err_deg=heading_ratio * reference['pose_unshifted_head_err_deg'])


def satisfies_pose_constraint(row, limits):
    p, h = row['pose_unshifted_pos_err_m'], row['pose_unshifted_head_err_deg']
    return bool(np.isfinite(p) and np.isfinite(h) and p <= limits['pos_err_m'] and h <= limits['head_err_deg'])


def is_better(row, best, tol=1e-9):
    """Higher selection value wins; on a tie (e.g. a frozen fifth logit, whose AUROC cannot change)
    the lower validation detector loss wins."""
    if row['selection'] > best['value'] + tol:
        return True
    return abs(row['selection'] - best['value']) <= tol and row['selection_tiebreak'] < best['tiebreak']


# ---------------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    amp, amp_ctx, scaler = amp_settings(args.amp, device)
    weights = LossWeights(args.position_weight, args.heading_weight, args.lambda_none,
                          args.lambda_containment, args.lambda_overlap)
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
        diff = resume_config_diff(ckpt['config'], args)
        if diff:
            raise ValueError(f'--resume: configuration differs from the checkpoint: {diff}')
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(f'{args.out}/predictions', exist_ok=True)
    seed_all(args.seed)

    # ---- data (train split / validation split only; the test split is never read)
    meta_csv = f'{args.data}/{args.dset}/metadata/metadata.csv'
    df = load_metadata(args.data, args.dset)
    meta_sha = sha256_file(meta_csv)
    train_P, manifests = [], {'train': [], 'val': {}}
    for path in args.train_manifest:
        P, info = verify_manifest(path, 'train', df, meta_sha)
        train_P.append(limit_rows(P, args.train_limit))
        manifests['train'].append(info)
    val_P = {}
    for item in args.val_manifest:
        name, path = item.split('=', 1)
        P, info = verify_manifest(path, 'val', df, meta_sha)
        val_P[name] = limit_rows(P, args.val_limit, by_observation=True)
        manifests['val'][name] = info

    # ---- model
    if ckpt is not None:
        model = CoverageBearingUAV(**ckpt['arch'])
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        missing = []
    else:
        model = CoverageBearingUAV(mode=args.mode, none_logit_init=args.none_logit_init)
        missing = model.load_bearing_checkpoint(args.checkpoint)
    arch = dict(mode=model.mode, none_logit_init=args.none_logit_init, coverage_hidden_dims=[256, 64])
    if model.mode == 'adaptive_fifth_logit':      # E1-E6 metadata unchanged
        arch['adaptive_hidden_dims'] = [256, 64]
    model.to(device)
    shared, detector = configure_trainable(model, args.strategy, args.unfreeze_backbone)
    optimizer = build_optimizer(shared, detector, args)

    cached = bool(args.feature_cache)
    if cached:
        from feature_cache import CachedFeatures
        ck_sha = sha256_file(args.checkpoint)
        train_sets = [CachedFeatures.open(args.feature_cache, info, ck_sha, P, amp)
                      for P, info in zip(train_P, manifests['train'])]
        val_ds = {n: CachedFeatures.open(args.feature_cache, manifests['val'][n], ck_sha, P, amp)
                  for n, P in val_P.items()}
    else:      # one decoded copy of the city images, shared by all datasets (and forked workers)
        cities = CityImages(args.data, sorted(set().union(*(set(P.city) for P in train_P + list(val_P.values())))))
        train_sets = [ShiftedBlockDataset(P, args.data, preload=False) for P in train_P]
        val_ds = {n: ShiftedBlockDataset(P, args.data, preload=False) for n, P in val_P.items()}
        for d in train_sets + list(val_ds.values()):
            d.cities = cities
    val_sets = {n: (val_P[n], make_loader(val_ds[n], args, device, shuffle=False), cached) for n in val_P}
    steps_per_epoch = [math.ceil(len(d) / args.batch_size) for d in train_sets]
    total_steps = sum(steps_per_epoch[e % len(train_sets)] for e in range(args.epochs))
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
                 if args.scheduler == 'cosine' else None)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in shared + detector)
    groups = [dict(name=g['name'], lr=g['lr'], weight_decay=g['weight_decay'], tensors=len(g['params']),
                   parameters=sum(p.numel() for p in g['params'])) for g in optimizer.param_groups]
    print(f'mode {args.mode}  strategy {args.strategy}  device {device}  amp {amp}  cached features {cached}  '
          f'pose supervision {args.pose_supervision}  detector shared gradients {args.detector_shared_grad}')
    print(f'parameters: total {n_total:,}  trainable {n_train:,}  checkpoint keys initialized fresh: {missing}')
    for g in groups:
        print(f'  optimizer group {g["name"]}: {g["tensors"]} tensors, {g["parameters"]:,} parameters, '
              f'lr {g["lr"]:g}, weight decay {g["weight_decay"]:g}')
    print(f'train pairs/epoch {[len(d) for d in train_sets]}   validation pairs '
          f'{ {n: len(P) for n, P in val_P.items()} }')

    start_epoch, global_step, history, best = 1, 0, [], dict(epoch=None, value=-math.inf, tiebreak=math.inf)
    constrained = args.strategy == 'finetune' and args.mode != 'baseline'      # E3, E4, E6
    best_pc = dict(epoch=None, value=-math.inf, tiebreak=math.inf)              # best_pose_constrained.pth
    if ckpt is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
        scaler.load_state_dict(ckpt['scaler'])
        if scheduler is not None:
            scheduler.load_state_dict(ckpt['scheduler'])
        set_rng_state(ckpt['rng'])
        start_epoch, global_step, best = ckpt['epoch'] + 1, ckpt['global_step'], ckpt['best']
        best_pc = ckpt.get('best_pose_constrained', best_pc)
        H = pd.read_csv(f'{args.out}/history.csv')
        history = H[H.epoch <= ckpt['epoch']].to_dict('records')
        print(f'resumed from {args.resume} at epoch {ckpt["epoch"]}, step {global_step}')
    else:
        config = dict(vars(args), arch=arch, manifests=manifests, device=str(device), amp_resolved=amp,
                      checkpoint_sha256=sha256_file(args.checkpoint), metadata_csv=meta_csv, metadata_sha256=meta_sha,
                      git=git_rev(), torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                      parameters=dict(total=n_total, trainable=n_train), optimizer_groups=groups,
                      fresh_checkpoint_keys=missing, loss_weights=asdict(weights),
                      selection=('mean validation AUROC (Cases 1-2 vs 3-4) of the enabled detectors over the '
                                 'validation sets; ties -> lower mean validation detector loss'
                                 if args.mode != 'baseline' else
                                 'lowest mean valid-pair validation pose loss over the validation sets'))
        json.dump(config, open(f'{args.out}/config.json', 'w'), indent=2, default=str)

    val_names = list(val_P)

    def run_validation(epoch):
        t0 = time.time()
        res = validate(model, val_sets, args, device, amp_ctx, weights)
        for n, (P, m, _) in res.items():
            P.to_csv(f'{args.out}/predictions/{n}_{"initial" if epoch == 0 else "last"}.csv.gz', index=False)
        print(f'  validation ({time.time() - t0:.0f}s): ' + '  '.join(
            f'{n}: ' + ', '.join(f'{s} AUROC {sm["auroc_C12_vs_C34"]:.3f}' for s, sm in m['scores'].items())
            + f', unshifted err {m["localization"]["unshifted"]["pos_err_mean_m"]:.2f} m'
            for n, (P, m, _) in res.items()), flush=True)
        return res

    def write_metrics(res_best, res_initial):
        metrics = dict(selection=dict(criterion=json.load(open(f'{args.out}/config.json'))['selection'],
                                      best_epoch=best['epoch'], best_value=best['value']),
                       best={n: m for n, (P, m, _) in res_best.items()},
                       thresholds=calibrate_all({n: P for n, (P, m, _) in res_best.items()}, args.mode),
                       initial={n: m for n, (P, m, _) in res_initial.items()} if res_initial else None)
        if res_initial:
            metrics['localization_vs_initial'] = {
                n: {g: dict(selected=res_best[n][1]['localization'][g], initial=res_initial[n][1]['localization'][g])
                    for g in ('unshifted', 'case1', 'case2', 'case12')} for n in res_best}
        path = f'{args.out}/validation_metrics.json'
        if os.path.exists(path):              # keep the policy record written by write_policies
            metrics['checkpoint_policies'] = json.load(open(path)).get('checkpoint_policies')
        json.dump(metrics, open(path, 'w'), indent=2, default=float)

    def write_policies(pc_thresholds=None):
        """Record both checkpoint-selection policies in validation_metrics.json."""
        path = f'{args.out}/validation_metrics.json'
        M = json.load(open(path)) if os.path.exists(path) else {}
        rows = {int(r['epoch']): r for r in history}

        def summary(ep):
            r = rows[ep]
            return dict(epoch=ep, validation_selection_value=r['selection'],
                        auroc={n: {s: r[f'val_{n}_{s}_auroc_C12_vs_C34'] for s in ('fifth_logit', 'adaptive_fifth_logit', 'coverage_head')
                                   if f'val_{n}_{s}_auroc_C12_vs_C34' in r} for n in val_names},
                        unshifted_pos_err_m=r['pose_unshifted_pos_err_m'],
                        unshifted_head_err_deg=r['pose_unshifted_head_err_deg'])
        pol = {'unconstrained': dict(checkpoint='best_model.pth',
                                     criterion=json.load(open(f'{args.out}/config.json'))['selection'],
                                     **(summary(best['epoch']) if best['epoch'] else {'epoch': None}))}
        if constrained:
            ref = rows[0]
            prev = (M.get('checkpoint_policies') or {}).get('pose_constrained') or {}
            pc = dict(checkpoint='best_pose_constrained.pth',
                      criterion=('same ranking as best_model.pth, restricted to trained epochs whose unshifted '
                                 'validation errors (each observation counted once over the validation sets) '
                                 'stay within the ratios of the epoch-0 (pretrained) values'),
                      position_ratio=args.pose_max_position_ratio, heading_ratio=args.pose_max_heading_ratio,
                      reference=dict(epoch=0, unshifted_pos_err_m=ref['pose_unshifted_pos_err_m'],
                                     unshifted_head_err_deg=ref['pose_unshifted_head_err_deg'],
                                     unique_unshifted_observations=int(ref['pose_unshifted_n'])),
                      limits=limits,
                      feasible_epochs=[e for e, r in rows.items() if e >= 1 and r.get('pose_constraint_ok') == True],  # noqa: E712 (bool, numpy bool or NaN from CSV)
                      satisfied=best_pc['epoch'] is not None)
            if best_pc['epoch'] is not None:
                pc.update(summary(best_pc['epoch']), thresholds=pc_thresholds or prev.get('thresholds'))
            else:
                pc.update(epoch=None, note='no trained epoch satisfied the localization constraints; '
                                           'no constrained checkpoint was saved')
            pol['pose_constrained'] = pc
        M['checkpoint_policies'] = pol
        json.dump(M, open(path, 'w'), indent=2, default=float)

    def save_checkpoint(path, epoch):
        atomic_save(dict(model_state_dict=model.state_dict(), arch=arch, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict() if scheduler else None, scaler=scaler.state_dict(),
                         epoch=epoch, global_step=global_step, best=best, best_pose_constrained=best_pc,
                         config=vars(args), rng=rng_state()), path)

    res_initial = None
    if start_epoch == 1:
        print('epoch 0: validating the initialized model')
        res_initial = run_validation(0)
        history.append(dict(epoch=0, **flat_metrics(res_initial, args.mode)))
        pd.DataFrame(history).to_csv(f'{args.out}/history.csv', index=False)
    limits = pose_limits(history[0], args.pose_max_position_ratio, args.pose_max_heading_ratio)
    if constrained:
        print(f'pose constraint for best_pose_constrained.pth: unshifted validation error <= '
              f'{limits["pos_err_m"]:.2f} m and {limits["head_err_deg"]:.2f} deg '
              f'({args.pose_max_position_ratio:g} / {args.pose_max_heading_ratio:g} x epoch 0, '
              f'{int(history[0]["pose_unshifted_n"])} unique observations)')

    t_start = time.time()
    steps_done = 0
    for epoch in range(start_epoch, args.epochs + 1):
        ds = train_sets[(epoch - 1) % len(train_sets)]
        loader = make_loader(ds, args, device, shuffle=True, epoch=epoch)
        set_train_mode(model, args.strategy, training=True)
        sums, count, skipped, n_seen, t_epoch = {}, {}, 0, 0, time.time()
        steps_left_total = sum(steps_per_epoch[(e - 1) % len(train_sets)] for e in range(epoch, args.epochs + 1))
        for i, batch in enumerate(loader):
            batch = to_device(batch, device)
            terms, stepped = train_step(model, optimizer, scaler, batch, args, amp_ctx, weights, cached, scheduler)
            global_step += stepped
            skipped += not stepped
            steps_done += 1
            if terms is None:
                continue
            nv, bs = int(terms['n_valid']), len(batch['inside'])
            n_seen += bs
            for k, v in terms.items():
                if k == 'n_valid':
                    continue
                w = nv if k in ('position', 'heading') else bs
                sums[k] = sums.get(k, 0.0) + float(v) * w
                count[k] = count.get(k, 0) + w
            if (i + 1) % args.log_every == 0 or i + 1 == len(loader):
                el = time.time() - t_start
                eta = el / steps_done * (steps_left_total - (i + 1))
                mem = (f'  gpu max {torch.cuda.max_memory_allocated(device) / 2 ** 30:.2f} GiB'
                       if device.type == 'cuda' else '')
                print(f'epoch {epoch}/{args.epochs} step {i + 1}/{len(loader)}  ' +
                      ' '.join(f'{k} {sums[k] / max(count[k], 1):.4f}' for k in sums) +
                      '  lr ' + '/'.join(f'{g["lr"]:.2g}' for g in optimizer.param_groups) +
                      f'  {n_seen / (time.time() - t_epoch):.0f} pairs/s  elapsed {el / 60:.1f} min'
                      f'  eta {eta / 60:.1f} min{mem}', flush=True)
        res = run_validation(epoch)
        row = dict(epoch=epoch, global_step=global_step, skipped_steps=skipped, epoch_seconds=time.time() - t_epoch,
                   **{f'lr_{g["name"]}': g['lr'] for g in optimizer.param_groups},
                   **{f'train_{k}': sums[k] / max(count[k], 1) for k in sums}, **flat_metrics(res, args.mode))
        history.append(row)
        if is_better(row, best):
            best = dict(epoch=epoch, value=row['selection'], tiebreak=row['selection_tiebreak'])
            save_checkpoint(f'{args.out}/best_model.pth', epoch)
            for n, (P, m, _) in res.items():
                P.to_csv(f'{args.out}/predictions/{n}_best.csv.gz', index=False)
            if res_initial is None and os.path.exists(f'{args.out}/predictions/{val_names[0]}_initial.csv.gz'):
                res_initial = {n: (P0, evaluate(P0, args.mode), {}) for n in val_names
                               for P0 in [pd.read_csv(f'{args.out}/predictions/{n}_initial.csv.gz')]}
            write_metrics(res, res_initial)
        pc_thresholds = None
        if constrained:
            row['pose_constraint_ok'] = satisfies_pose_constraint(row, limits)
            if row['pose_constraint_ok'] and is_better(row, best_pc):
                best_pc = dict(epoch=epoch, value=row['selection'], tiebreak=row['selection_tiebreak'])
                save_checkpoint(f'{args.out}/best_pose_constrained.pth', epoch)
                for n, (P, m, _) in res.items():
                    P.to_csv(f'{args.out}/predictions/{n}_best_pose_constrained.csv.gz', index=False)
                pc_thresholds = calibrate_all({n: P for n, (P, m, _) in res.items()}, args.mode)
        write_policies(pc_thresholds)
        save_checkpoint(f'{args.out}/last_model.pth', epoch)
        H = pd.DataFrame(history)
        H.to_csv(f'{args.out}/history.csv', index=False)
        plot_history(H, args.out, val_names, args.mode)
        print(f'epoch {epoch} done: selection {row["selection"]:.4f} (best epoch {best["epoch"]}: {best["value"]:.4f})'
              f', skipped steps {skipped}, unshifted error {row["pose_unshifted_pos_err_m"]:.2f} m / '
              f'{row["pose_unshifted_head_err_deg"]:.2f} deg'
              + (f', pose constraint {"met" if row["pose_constraint_ok"] else "violated"} '
                 f'(best constrained epoch {best_pc["epoch"]})' if constrained else ''), flush=True)
    print(f'finished: {args.out}  best epoch {best["epoch"]}')
    if constrained:
        print(f'best_pose_constrained.pth: epoch {best_pc["epoch"]}' if best_pc['epoch'] is not None else
              'best_pose_constrained.pth: NOT saved - no trained epoch satisfied the localization constraints')
    return best


if __name__ == '__main__':
    main()
