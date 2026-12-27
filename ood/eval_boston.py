"""Test 1 on Boston-CVGL: released Bearing-UAV variants, zero-shot, on Boston-SY and Boston-CY.

One run = (benchmark, split, model). Each writes
  <out>/<benchmark>/<split>/<model>/grid.csv, continuous.csv   eval_shift.py columns + Boston IDs
  <out>/<benchmark>/<split>/<model>/run.json                   configuration, hashes, time, memory
Manifests are shared by all runs: <out>/manifests/{split}_{grid,continuous}.csv.

  python ood/eval_boston.py --models original E2 E9 --out outputs/boston_cvgl/smoke      # some models
  python ood/eval_boston.py --verify-only                                                # checkpoints only

Completed runs with the same configuration are skipped. An interrupted run continues after its last
saved part (--save-every batches). A finished run with another configuration is never overwritten
unless --overwrite is given. See BOSTON_EVAL.md.
"""
import argparse
import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import boston_shift as bs
from coverage_metrics import heading_error_deg, position_error_m
from eval_shift import eval_precision
from shift_dataset import ShiftGroups, git_rev, load_manifest

ORIGINAL = 'external/bearinguav/Bearing_UAV/cross_view/best_model.pth'
MODELS = ('original', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E9-C', 'E10')
CHECKPOINT = {'E9-C': 'best_pose_constrained.pth'}                    # all others: best_model.pth
FULL_MIN_OBS = 1000


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=bs.ROOT)
    ap.add_argument('--npy', default=bs.NPY, help='exported mosaics (datasets.boston_cvgl.export_mosaic)')
    ap.add_argument('--released', default='models/released', help='download of the Hugging Face repository')
    ap.add_argument('--weights', default=ORIGINAL, help='original pretrained Bearing-UAV checkpoint')
    ap.add_argument('--models', nargs='+', default=list(MODELS), choices=MODELS, metavar='MODEL')
    ap.add_argument('--benchmarks', nargs='+', default=['SY', 'CY'], choices=list(bs.BENCHMARKS))
    ap.add_argument('--splits', nargs='+', default=['val', 'test'], choices=bs.SPLITS)
    ap.add_argument('--batch', type=int, default=4, help='observations per batch (x 14 blocks)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='first N observations per split (order is seeded random)')
    ap.add_argument('--save-every', type=int, default=50, help='batches per resumable part')
    ap.add_argument('--overwrite', action='store_true', help='redo finished runs whose configuration differs')
    ap.add_argument('--verify-only', action='store_true', help='load every checkpoint strictly, then stop')
    ap.add_argument('--require-full', action='store_true',
                    help=f'stop if the test split has fewer than {FULL_MIN_OBS} observations')
    ap.add_argument('--out', default='outputs/boston_cvgl')
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------------- models
def checkpoint_path(name, args):
    return args.weights if name == 'original' else f'{args.released}/{name}/{CHECKPOINT.get(name, "best_model.pth")}'


def load_model(name, path):
    """(model on CPU, precision, info). The released model is upstream's class; the variants are built from
    the architecture stored in the checkpoint. Any missing, unexpected or misshapen parameter raises."""
    import torch
    from models.bearing import BEARING_V5A_KWARGS, PARCASGM_v5a
    from models import CoverageBearingUAV
    if not os.path.exists(path):
        raise SystemExit(f'{name}: {path} not found (see BOSTON_EVAL.md, Checkpoints)')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if name == 'original':
        if 'arch' in ck:
            raise SystemExit(f'{path} is a trained variant, not the released Bearing-UAV checkpoint')
        model, arch = PARCASGM_v5a(**BEARING_V5A_KWARGS), None
        ns = SimpleNamespace(extended='', precision='run')
    else:
        if 'arch' not in ck:
            raise SystemExit(f'{path} has no architecture metadata')
        arch = ck['arch']
        model = CoverageBearingUAV(**arch)
        ns = SimpleNamespace(extended=path, precision='run')
    model.load_state_dict(ck['model_state_dict'], strict=True)
    precision = eval_precision(ns, ck.get('config'), cuda=torch.cuda.is_available())
    info = dict(checkpoint=path, checkpoint_sha256=bs.file_sha256(path), arch=arch, precision=precision,
                tensors=len(ck['model_state_dict']), parameters=sum(p.numel() for p in model.parameters()))
    return model.eval(), precision, info


# ---------------------------------------------------------------------------------- inference
def predict(model, precision, groups, batch, workers, parts, save_every, signature, log=print):
    """Raw outputs for every block of `groups` (ShiftGroups), in order. Saved in parts of save_every
    batches under `parts`; existing parts with the same signature are reused. Returns (outputs, stats)."""
    import torch
    from torch.utils.data import DataLoader, Subset
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(dev)
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(precision)
    autocast = (lambda: torch.autocast(dev.type, dtype=dtype)) if dtype else contextlib.nullcontext
    aux = hasattr(model, 'forward_aux')

    parts = Path(parts)
    sig = parts / 'signature.json'
    if parts.exists() and (not sig.exists() or json.loads(sig.read_text()) != signature):
        log('  discarding partial results of another configuration')
        shutil.rmtree(parts)
    parts.mkdir(parents=True, exist_ok=True)
    sig.write_text(json.dumps(signature))
    step = batch * save_every
    n_parts = -(-len(groups) // step)
    done = 0
    while done < n_parts and (parts / f'{done:05d}.npz').exists():
        done += 1
    start = done * step
    if done:
        log(f'  resuming after {start} of {len(groups)} observations')

    sims = []                                              # pre-softmax tile similarities, as eval_shift.py
    hook = model.sim_pos_prior.cos.register_forward_hook(lambda m, i, o: sims.append(o.detach().float().cpu()))
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t0, k, buf = time.time(), done, []
    todo = range(start, len(groups))
    if len(todo):
        loader = DataLoader(Subset(groups, todo), batch_size=batch, num_workers=workers, pin_memory=dev.type == 'cuda')
        with torch.no_grad():
            for j, x in enumerate(loader, 1):
                x = x.flatten(0, 1).to(dev, non_blocking=True)
                sims.clear()
                with autocast():
                    out = model(x, return_aux=True) if aux else dict(zip(('pos_pred', 'dir_pred'), model(x)))
                r = {n: out[n].float().cpu().numpy() for n in ('pos_pred', 'dir_pred')}
                r['sims'] = sims[0].numpy()
                r.update({n: out[n].double().cpu().numpy() for n in ('logits5', 'containment_logit', 'overlap_ratio')
                          if n in out})
                shapes = dict(pos_pred=(len(x), 2), dir_pred=(len(x), 2), sims=(len(x), 4), logits5=(len(x), 5))
                for n, a in r.items():
                    if a.shape != shapes.get(n, (len(x),)) or not np.isfinite(a).all():
                        raise RuntimeError(f'{n}: shape {a.shape} or non-finite values')
                buf.append(r)
                if len(buf) == save_every or j == len(loader):
                    tmp = parts / 'tmp.npz'
                    np.savez(tmp, **{n: np.concatenate([b[n] for b in buf]) for n in buf[0]})
                    tmp.replace(parts / f'{k:05d}.npz')
                    k, buf = k + 1, []
                    dt = time.time() - t0
                    log(f'  {min(start + j * batch, len(groups))}/{len(groups)} observations  {dt:.0f}s  '
                        f'eta {dt / j * (len(loader) - j) / 60:.1f} min', flush=True)
    hook.remove()
    dt, new = time.time() - t0, len(todo) * groups.n
    stats = dict(seconds=round(dt, 1), pairs_run=new, pairs_per_s=round(new / dt, 1) if new else None,
                 resumed_from_observation=start, device=torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu')
    if dev.type == 'cuda':
        stats.update(peak_gpu_allocated_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                     peak_gpu_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3))
    Z = [np.load(parts / f'{i:05d}.npz') for i in range(n_parts)]
    return {n: np.concatenate([z[n] for z in Z]) for n in Z[0].files}, stats


def add_predictions(P, raw, mode):
    """eval_shift.py's prediction columns (same names and formulas), plus pred_cos / pred_sin."""
    if any(len(a) != len(P) for a in raw.values()):
        raise ValueError('outputs do not match the manifest')
    P, pos, d, s = P.copy(), raw['pos_pred'], raw['dir_pred'], raw['sims']
    P['pred_x'], P['pred_y'], P['pred_cos'], P['pred_sin'] = pos[:, 0], pos[:, 1], d[:, 0], d[:, 1]
    P['pos_err_m'] = position_error_m(pos, P[['x_new', 'y_new']])
    P['head_err_deg'] = heading_error_deg(d, P[['cos_t', 'sin_t']])
    for t in range(4):
        P[f'sim{t + 1}'] = s[:, t]
    e = np.exp(s - s.max(1, keepdims=True))
    P['max_prob'] = (e / e.sum(1, keepdims=True)).max(1)
    if 'logits5' in raw:
        l5, pre = raw['logits5'], 'adaptive_' if mode == 'adaptive_fifth_logit' else ''
        P[f'{pre}fifth_valid_logit'] = np.logaddexp.reduce(l5[:, :4], axis=1) - l5[:, 4]
        P[f'{pre}p_invalid'] = np.exp(l5[:, 4] - np.logaddexp.reduce(l5, axis=1))
    if 'containment_logit' in raw:
        c = raw['containment_logit']
        P['containment_logit'], P['p_contained'] = c, 0.5 * (1 + np.tanh(c / 2))
        P['overlap_pred'] = raw['overlap_ratio']
    return P


# ---------------------------------------------------------------------------------- runs
def run_state(d, signature, overwrite):
    """'done' if the run in directory d is complete with this configuration, else 'run'."""
    f = d / 'run.json'
    if not f.exists():
        return 'run'
    old = json.loads(f.read_text())['signature']
    if old == signature and (d / 'grid.csv').exists() and (d / 'continuous.csv').exists():
        return 'done'
    if not overwrite:
        diff = {k for k in set(old) | set(signature) if old.get(k) != signature.get(k)}
        raise SystemExit(f'{d} holds a finished run with a different configuration ({sorted(diff)}); use another '
                         '--out, or --overwrite to replace it')
    return 'run'


def write_csv(P, path):
    tmp = path.with_suffix('.tmp')
    P.to_csv(tmp, index=False)
    tmp.replace(path)


def main(argv=None):
    args = parse_args(argv)
    paths = {m: checkpoint_path(m, args) for m in args.models}
    info = {}
    for m, p in paths.items():                        # all checkpoints are verified before any long run
        info[m] = load_model(m, p)[2]
        print(f"{m:9s} strict load OK  {info[m]['tensors']} tensors  {info[m]['parameters']:,} parameters  "
              f"{info[m]['precision']}  {(info[m]['arch'] or {}).get('mode', 'PARCASGM_v5a')}  {p}", flush=True)
    if args.verify_only:
        return
    B = bs.Boston(args.root)
    n_test = int((B.records().split == 'test').sum())
    if args.require_full and n_test < FULL_MIN_OBS:
        raise SystemExit(f'{args.root} has only {n_test} test observations: this is the smoke generation, not the '
                         'full 20,000-observation dataset. Generate the full dataset first (BOSTON_EVAL.md).')
    man = bs.write_manifests(args.root, f'{args.out}/manifests')
    for m in args.models:
        model = None
        for b in args.benchmarks:
            for split in args.splits:
                d = Path(args.out) / b / split / m
                signature = dict(model=m, checkpoint_sha256=info[m]['checkpoint_sha256'], precision=info[m]['precision'],
                                 benchmark=b, years=list(B.years[b]), split=split, limit=args.limit, batch=args.batch,
                                 save_every=args.save_every, grid_sha256=man[split, 'grid']['sha256'],
                                 continuous_sha256=man[split, 'continuous']['sha256'],
                                 mosaic_sha256={str(y): B.meta['mosaics'][str(y)]['sha256'] for y in B.years[b]})
                if run_state(d, signature, args.overwrite) == 'done':
                    print(f'== {m} Boston-{b} {split}: done, skipped', flush=True)
                    continue
                G, C = (load_manifest(man[split, k]['path']) for k in ('grid', 'continuous'))
                if args.limit:
                    G, C = G[G['sample'] < args.limit], C[C['sample'] < args.limit]
                U, n = bs.merge_unique(G, C)
                groups = ShiftGroups(bs.BostonShiftedBlocks(U, b, args.root, args.npy, boston=B), n)
                print(f'== {m} Boston-{b} {split}: {len(groups)} observations x {n} blocks', flush=True)
                if model is None:
                    model = load_model(m, paths[m])[0]
                raw, stats = predict(model, info[m]['precision'], groups, args.batch, args.workers, d / 'parts',
                                     args.save_every, signature)
                Pg, Pc = bs.split_unique(add_predictions(U, raw, (info[m]['arch'] or {}).get('mode')), G, C)
                write_csv(Pg, d / 'grid.csv'); write_csv(Pc, d / 'continuous.csv')
                rec = dict(signature=signature, model_info=info[m], stats=stats, args=vars(args), git=git_rev(),
                           manifests={k: man[split, k] for k in ('grid', 'continuous')},
                           command=sys.argv, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
                (d / 'run.json').write_text(json.dumps(rec, indent=2))
                shutil.rmtree(d / 'parts')
                u = Pg[Pg.kind == 'unshifted']
                print(f"  unshifted error {u.pos_err_m.mean():.2f} m / {u.head_err_deg.mean():.2f} deg   {stats}",
                      flush=True)
        if model is not None:
            import torch
            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
