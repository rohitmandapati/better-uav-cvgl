"""Test 1: Bearing-UAV under controlled block shifts (Cases 1-4 at adjustable severity).

For every sample of one split (default: test; the authors' seed-42 85/5/10 split) and
every shift distance d,
the 2x2 reference block is re-cropped from the city image, displaced by d meters in a
random direction (one direction per sample, shared by all d). The model is run on the
shifted block and everything is logged per (sample, d).

Geometry (verified with ood/check_geometry.py):
  city image 4096 px, 0.25 m/px; tile 256 px = 64 m; block 512 px = 128 m;
  1 normalized unit = 128 px = 32 m; block edges at +-2 units; training positions in [-1, 1].
  block_x/block_y are x/y tile offsets; y points down. p1..p4 = top-left, top-right,
  bottom-left, bottom-right.

Cases (from the true position (x', y') relative to the shifted block, in units):
  1  |x'|,|y'| <= 1            position in the training region
  2  inside block, not case 1  position inside block (<= 2) but outside the training region
  3  outside block, overlap > 0
  4  footprint does not overlap the block

Grid mode (--grid): shifts by whole tiles (k = 0..3 tiles, one of 8 directions per sample),
so every block stays aligned to the 256-px tile grid the model was trained on and that
navigation uses. This separates the out-of-block effect from crop misalignment.

Run from better-uav-cvgl/:
  python ood/eval_shift.py                     # full run (GPU)
  python ood/eval_shift.py --grid              # grid-aligned run
  python ood/eval_shift.py --limit 20          # quick check
  python ood/eval_shift.py --dry-run --limit 200   # labels only, no model
  python ood/eval_shift.py --split val --grid      # validation split (output tagged _val)
"""
import argparse, contextlib, json, os, sys, time
import numpy as np, pandas as pd

# Geometry, case labels and split live in shift_geometry.py (shared with the training dataset,
# shift_dataset.py); re-exported here so `from eval_shift import label` etc. keep working.
from shift_geometry import (TILE, BLOCK, UNIT, M_PER_PX, M_PER_UNIT, CITY_PX, RSI, DEFAULT_D,  # noqa: F401
                            DIRS8, N_BLOCKS, split_indices, city_of, shifted_origin, overlap_ratio,
                            label, grid_origin, plan)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/Bearing_UAV_90K')
    ap.add_argument('--dset', default='c4m_254k_96bc_b15_s100_v3d')
    ap.add_argument('--bearing', default='external/bearinguav', help='Bearing-UAV code dir')
    ap.add_argument('--weights', default='external/bearinguav/Bearing_UAV/cross_view/best_model.pth')
    ap.add_argument('--d', type=float, nargs='+', default=DEFAULT_D, help='shift distances (m)')
    ap.add_argument('--seed', type=int, default=0, help='seed for shift directions')
    ap.add_argument('--split', choices=['train', 'val', 'test'], default='test',
                    help="which part of the authors' 85/5/10 split to evaluate")
    ap.add_argument('--limit', type=int, default=0,
                    help='use only the first N samples of the split (already in random order)')
    ap.add_argument('--batch', type=int, default=4, help='test samples per batch (x len(d) blocks)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='outputs/test1')
    ap.add_argument('--dry-run', action='store_true', help='compute labels only, no model')
    ap.add_argument('--grid', action='store_true', help='grid-aligned shifts by whole tiles')
    ap.add_argument('--tiles', type=int, nargs='+', default=[0, 1, 2, 3], help='grid mode: shifts in tiles')
    ap.add_argument('--extended', default='',
                    help='checkpoint from ood/train_coverage.py (CoverageBearingUAV, architecture read from it; '
                         'replaces --weights) -> adds detector columns')
    ap.add_argument('--precision', choices=['run', 'fp32', 'fp16', 'bf16'], default='run',
                    help="--extended only: inference precision; 'run' = the precision the training run validated "
                         "with (amp_resolved in its config.json), so test scores match the validation-calibrated "
                         "thresholds. The released model is always evaluated in fp32, as before.")
    return ap.parse_args()


PRECISION = {'off': 'fp32', 'fp32': 'fp32', 'fp16': 'fp16', 'bf16': 'bf16'}


def eval_precision(args, ckpt_config=None, cuda=True):
    """Inference precision: fp32 for the released model (unchanged evaluator); for --extended the
    requested one, by default the training run's validation precision."""
    if not args.extended:
        if args.precision not in ('run', 'fp32'):
            raise SystemExit('--precision applies to --extended checkpoints; the released model is evaluated in fp32')
        return 'fp32'
    if args.precision != 'run':
        prec = args.precision
    else:
        cfg = os.path.join(os.path.dirname(os.path.abspath(args.extended)), 'config.json')
        if os.path.exists(cfg):
            prec = PRECISION[json.load(open(cfg))['amp_resolved']]
        elif (ckpt_config or {}).get('amp') in PRECISION:
            prec = PRECISION[ckpt_config['amp']]
        else:
            raise SystemExit(f'cannot tell the validation precision of {args.extended} (no config.json next to it); '
                             'pass --precision')
    if prec != 'fp32' and not cuda:
        raise SystemExit(f'{prec} inference needs CUDA (the run validated in {prec}); pass --precision fp32 to '
                         'override, knowing the validation thresholds were calibrated in another precision')
    return prec


# ---------------------------------------------------------------- model run
def run_model(P, args, n_d):
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, os.path.abspath(args.bearing))
    from cvphr.models.posaglreg.models import MODEL_CLASS_DICT, model_kwargs_par_ca_sgm_v5a
    from cvphr.utils.utils_transform import transform_pipeline3
    from shift_dataset import ShiftedBlockDataset, ShiftGroups

    tf = transform_pipeline3()                                       # ToTensor + ImageNet Normalize
    # one item = one test sample with all its shifted blocks, [n_d, 5, 3, 256, 256] (city images
    # decoded once here; tiles p1..p4 cropped per block, UAV image as patch 5)
    shift_set = ShiftGroups(ShiftedBlockDataset(P, args.data, transform=tf), n_d)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.extended:            # trained variant: its own architecture, strictly loaded
        from models import CoverageBearingUAV
        ckpt = torch.load(args.extended, map_location='cpu')
        if 'arch' not in ckpt:
            raise SystemExit(f'{args.extended} is not an ood/train_coverage.py checkpoint (no arch)')
        model = CoverageBearingUAV(**ckpt['arch'])
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        model.to(dev)
        args.precision_resolved = eval_precision(args, ckpt.get('config'), cuda=dev.type == 'cuda')
    else:
        model = MODEL_CLASS_DICT['PARCASGM_v5a'](**model_kwargs_par_ca_sgm_v5a).to(dev)
        ckpt = torch.load(args.weights, map_location=dev)
        if 'arch' in ckpt:
            raise SystemExit(f'{args.weights} is an ood/train_coverage.py checkpoint; pass it with --extended')
        model.load_state_dict(ckpt['model_state_dict'])
        args.precision_resolved = eval_precision(args)
    model.eval()
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(args.precision_resolved)
    autocast = (lambda: torch.autocast(dev.type, dtype=dtype)) if dtype else contextlib.nullcontext

    sims = []                                                          # pre-softmax tile similarities
    model.sim_pos_prior.cos.register_forward_hook(lambda m, i, o: sims.append(o.detach().float().cpu()))

    loader = DataLoader(shift_set, batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    pos, dirs, det = [], [], {}
    t0 = time.time()
    with torch.no_grad():
        for j, x in enumerate(loader):
            x = x.flatten(0, 1).to(dev, non_blocking=True)            # [B*n_d, 5, 3, H, W]
            if args.extended:
                with autocast():
                    out = model(x, return_aux=True)
                p, d = out['pos_pred'], out['dir_pred']
                for k in ('logits5', 'containment_logit', 'overlap_ratio'):
                    if k in out:
                        det.setdefault(k, []).append(out[k].double().cpu())
            else:
                p, d = model(x)
            pos.append(p.float().cpu()); dirs.append(d.float().cpu())
            if j % 50 == 0:
                print(f'  batch {j + 1}/{len(loader)}  {time.time() - t0:.0f}s', flush=True)
    pos = torch.cat(pos).numpy(); dirs = torch.cat(dirs).numpy(); sim = torch.cat(sims).numpy()

    P = P.copy()
    P['pred_x'], P['pred_y'] = pos[:, 0], pos[:, 1]
    P['pos_err_m'] = np.hypot(pos[:, 0] - P.x_new, pos[:, 1] - P.y_new) * M_PER_UNIT
    gt = np.stack([P.cos_t, P.sin_t], 1)
    cosang = (dirs * gt).sum(1) / (np.linalg.norm(dirs, axis=1) * np.linalg.norm(gt, axis=1) + 1e-8)
    P['head_err_deg'] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    for t in range(4):
        P[f'sim{t + 1}'] = sim[:, t]
    e = np.exp(sim - sim.max(1, keepdims=True))
    P['max_prob'] = (e / e.sum(1, keepdims=True)).max(1)
    if 'logits5' in det:          # fifth logit: validity log-odds log((1 - p_invalid) / p_invalid);
        l5 = torch.cat(det['logits5'])          # adaptive_ prefix for the adaptive fifth logit
        pre = 'adaptive_' if model.mode == 'adaptive_fifth_logit' else ''
        P[f'{pre}fifth_valid_logit'] = (torch.logsumexp(l5[:, :4], 1) - l5[:, 4]).numpy()
        P[f'{pre}p_invalid'] = torch.softmax(l5, 1)[:, 4].numpy()
    if 'containment_logit' in det:   # coverage head: containment logit, P(contained), overlap ratio
        c = torch.cat(det['containment_logit'])
        P['containment_logit'], P['p_contained'] = c.numpy(), torch.sigmoid(c).numpy()
        P['overlap_pred'] = torch.cat(det['overlap_ratio']).numpy()
    print(f'model run: {len(P)} blocks in {time.time() - t0:.0f}s on {dev}')
    return P


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    df = pd.read_csv(f'{args.data}/{args.dset}/metadata/metadata.csv')
    idx = split_indices(len(df), args.split)
    if args.limit:
        idx = idx[:args.limit]
    n_shift = len(args.tiles) if args.grid else len(args.d)
    print(f'{args.split} samples: {len(idx)}   ' + (f'grid shifts (tiles): {args.tiles}' if args.grid else f'shifts (m): {args.d}'))

    P = plan(df, idx, args.d, args.seed, grid=args.grid, tiles=args.tiles)
    if not args.dry_run:
        P = run_model(P, args, n_shift)

    os.makedirs(args.out, exist_ok=True)
    tag = (time.strftime('%Y%m%d_%H%M%S') + ('_grid' if args.grid else '')
           + ('' if args.split == 'test' else f'_{args.split}') + ('_dry' if args.dry_run else ''))
    P.drop(columns=['target_path']).to_csv(f'{args.out}/shift_{tag}.csv', index=False)
    json.dump(vars(args), open(f'{args.out}/shift_{tag}_args.json', 'w'), indent=2)

    pd.set_option('display.width', 200)
    cols = {'n': ('case', 'size'), 'overlap': ('overlap', 'mean')}
    for c in range(1, 5):
        cols[f'case{c}'] = ('case', lambda s, c=c: (s == c).mean())
    if not args.dry_run:
        cols.update(pos_err_m=('pos_err_m', 'mean'), head_err_deg=('head_err_deg', 'mean'),
                    max_prob=('max_prob', 'mean'))
    key = 'shift_tiles' if args.grid else 'd_m'
    print(f'\nBy shift ({key}):')
    print(P.groupby(key).agg(**cols).round(3).to_string())
    if not args.dry_run:
        print('\nBy case:')
        print(P.groupby('case').agg(n=('case', 'size'), pos_err_m=('pos_err_m', 'mean'),
                                    head_err_deg=('head_err_deg', 'mean'),
                                    max_prob=('max_prob', 'mean')).round(3).to_string())
    print(f'\nsaved: {args.out}/shift_{tag}.csv')


if __name__ == '__main__':
    main()
