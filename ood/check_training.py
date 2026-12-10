"""Real-data checks of the training pipeline (ood/train_coverage.py). No full training.

overfit  Fit fresh detector heads (--mode combined: coverage + scalar fifth logit, default;
         --mode adaptive_fifth_logit: adaptive fifth logit) with the frozen strategy
         (train_coverage.train_step on cached features) to a small training subset and report initial /
         final containment BCE, overlap MAE, accuracy and AUROC (coverage head), and the fifth-logit BCE,
         accuracy and AUROC of the validity log-odds, plus the scalar b, on that subset (memorization check).
frozen   For a run trained with --strategy frozen on images: every inherited parameter and buffer of
         <run>/last_model.pth equals the released checkpoint, and its position / heading predictions
         on identical real inputs equal the released PARCASGM_v5a's (fp32 and fp16 autocast), and the
         run's initial and last validation pose predictions are identical.

  python ood/check_training.py overfit --n 256 --epochs 300
  python ood/check_training.py overfit --mode adaptive_fifth_logit --n 256 --epochs 300
  python ood/check_training.py frozen --run outputs/training/E2_<job>
"""
import argparse, contextlib, os, sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_cache as fc
import train_coverage as tc
from coverage_metrics import auroc
from losses import LossWeights, coverage_losses, fifth_logit_log_odds, fifth_logit_loss
from models import DETECTOR_MODULES, CoverageBearingUAV
from models.bearing import BEARING_V5A_KWARGS, PARCASGM_v5a
from shift_dataset import ShiftedBlockDataset, load_manifest


def head_metrics(model, cache, device):
    t = {k: v.to(device) for k, v in cache.t.items()}
    with torch.no_grad():
        out = model.detector_outputs(t['similarities'], t['uav_descriptor'], t['context_descriptor'])
    inside, case = t['inside'].cpu().numpy() > 0.5, t['case'].cpu().numpy()
    m = {}
    if 'containment_logit' in out:
        lc, lo = coverage_losses(out['containment_logit'], out['overlap_ratio'], t['inside'], t['overlap'])
        logit = out['containment_logit'].float().cpu().numpy()
        m.update(containment_bce=lc.item(), overlap_mae=lo.item(), accuracy=float(((logit > 0) == inside).mean()),
                 auroc=auroc(logit, case, [1, 2], [3, 4]))
    if 'logits5' in out:
        valid = -fifth_logit_log_odds(out['logits5']).cpu().numpy()          # log((1 - p_invalid) / p_invalid)
        m.update(fifth_bce=fifth_logit_loss(out['logits5'], t['inside']).item(),
                 fifth_accuracy=float(((valid > 0) == inside).mean()), fifth_auroc=auroc(valid, case, [1, 2], [3, 4]))
    if model.has_fifth_logit:
        m['fifth_b'] = model.fifth_logit.logit.item()
    return m


def overfit(a):
    device = tc.resolve_device(a.device)
    P = load_manifest(a.manifest).head(a.n)
    base = CoverageBearingUAV(mode='baseline')
    base.load_bearing_checkpoint(a.checkpoint)
    base.to(device)
    loader = DataLoader(ShiftedBlockDataset(P, a.data), batch_size=32, num_workers=a.workers)
    cache = fc.CachedFeatures(fc.extract(base, loader, device, contextlib.nullcontext), len(P))   # fp32 features
    model = CoverageBearingUAV(mode=a.mode)
    model.load_bearing_checkpoint(a.checkpoint)
    model.to(device)
    args = tc.parse_args(['--mode', a.mode, '--strategy', 'frozen', '--out', 'unused'])
    shared, det = tc.configure_trainable(model, 'frozen')
    opt = tc.build_optimizer(shared, det, args)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    print(f'{len(P)} training pairs, cases {np.bincount(P.case, minlength=5)[1:].tolist()}')
    print('initial', {k: round(v, 4) for k, v in head_metrics(model, cache, device).items()})
    g = torch.Generator().manual_seed(0)
    for epoch in range(1, a.epochs + 1):
        tc.set_train_mode(model, 'frozen', training=True)
        for batch in DataLoader(cache, batch_size=32, shuffle=True, generator=g):
            tc.train_step(model, opt, scaler, tc.to_device(batch, device), args, contextlib.nullcontext,
                          LossWeights(), cached=True)
        if epoch in (1, 10, 50) or epoch % 100 == 0 or epoch == a.epochs:
            model.eval()
            print(f'epoch {epoch}', {k: round(v, 4) for k, v in head_metrics(model, cache, device).items()})


def frozen(a):
    device = tc.resolve_device(a.device)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    ck = torch.load(f'{a.run}/last_model.pth', map_location='cpu', weights_only=True)
    if ck['config']['strategy'] != 'frozen':
        raise SystemExit('not a frozen-strategy run')
    released = torch.load(a.checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    trained = ck['model_state_dict']
    inherited = [k for k in trained if k.split('.', 1)[0] not in DETECTOR_MODULES]
    same = [torch.equal(trained[k], released[k]) for k in inherited]
    print(f'inherited tensors identical to the released checkpoint: {sum(same)}/{len(inherited)} '
          f'(buffers incl.: {sum("running" in k or "num_batches" in k for k in inherited)}); '
          f'set equal: {set(inherited) == set(released)}')
    det = [k for k in trained if k.split('.', 1)[0] in DETECTOR_MODULES]
    print(f'detector tensors: {len(det)}, trained epochs {ck["epoch"]}, optimizer steps {ck["global_step"]}')

    model = CoverageBearingUAV(**ck['arch'])
    model.load_state_dict(trained, strict=True)
    ref = PARCASGM_v5a(**BEARING_V5A_KWARGS)
    ref.load_state_dict(released)
    model.to(device).eval(); ref.to(device).eval()
    P = load_manifest(ck['config']['val_manifest'][0].split('=', 1)[1]).head(a.n)
    x = next(iter(DataLoader(ShiftedBlockDataset(P, a.data), batch_size=a.n)))['patches'].to(device)
    for name, ctx in (('fp32', contextlib.nullcontext), ('fp16 autocast', lambda: torch.autocast('cuda', torch.float16))):
        if name != 'fp32' and device.type != 'cuda':
            continue
        with torch.no_grad(), ctx():
            p1, d1 = model(x)
            p0, d0 = ref(x)
        print(f'{name}: {len(x)} real validation pairs, position identical {torch.equal(p1, p0)}, '
              f'heading identical {torch.equal(d1, d0)}, max |diff| {(p1 - p0).abs().max().item():.3g}')
    import pandas as pd
    for name in [v.split('=', 1)[0] for v in ck['config']['val_manifest']]:
        i = pd.read_csv(f'{a.run}/predictions/{name}_initial.csv.gz', float_precision='round_trip')
        l = pd.read_csv(f'{a.run}/predictions/{name}_last.csv.gz', float_precision='round_trip')
        cols = ['pred_x', 'pred_y', 'pred_cos', 'pred_sin', 'sim1', 'sim2', 'sim3', 'sim4']
        print(f'validation {name}: {len(l)} pairs, epoch-0 vs last pose/similarity columns identical: '
              f'{i[cols].equals(l[cols])}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('check', choices=['overfit', 'frozen'])
    ap.add_argument('--run', help='frozen: run directory')
    ap.add_argument('--mode', choices=['combined', 'adaptive_fifth_logit'], default='combined', help='overfit: heads')
    ap.add_argument('--manifest', default='outputs/shift_dataset/train_seed0_epoch0.csv.gz')
    ap.add_argument('--checkpoint', default=tc.RELEASED)
    ap.add_argument('--data', default=tc.DATA)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='auto')
    a = ap.parse_args()
    overfit(a) if a.check == 'overfit' else frozen(a)


if __name__ == '__main__':
    main()
