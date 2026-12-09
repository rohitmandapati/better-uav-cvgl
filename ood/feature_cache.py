"""Frozen-feature cache for frozen-head training (train_coverage.py --strategy frozen --feature-cache DIR).

Under the frozen strategy the inherited Bearing-UAV network never changes, so its outputs can be
computed once per manifest row: UAV GLUF descriptor, cross-attention context descriptor, the four
raw cosine similarities, and the pretrained position / heading predictions, plus the targets and
labels. One extraction serves the fifth-logit, adaptive fifth-logit, coverage and combined heads
(the cache record has no mode). Training then runs the model's own FifthLogit / AdaptiveFifthLogit /
CoverageHead modules on these tensors (CoverageBearingUAV.detector_outputs).

Each cache file records the manifest content hash, checkpoint hash, model configuration, image
transform and precision; train_coverage.py refuses a cache whose record differs from the run.
Tensors are stored as float32 (~8 KB per row: 630 MB for the 76,500-pair training manifest).

  python ood/feature_cache.py --manifest outputs/shift_dataset/train_seed0_epoch0.csv.gz \
      outputs/shift_dataset/val_grid.csv.gz outputs/shift_dataset/val_continuous.csv.gz \
      --out outputs/feature_cache
"""
import argparse, os, sys, time

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CoverageBearingUAV
from models.bearing import BEARING_V5A_KWARGS
from shift_dataset import DATA, DSET, ShiftedBlockDataset, git_rev, load_metadata, upstream_transform
from train_coverage import (RELEASED, amp_settings, atomic_save, resolve_device, sha256_file, to_device,
                            verify_manifest)

FORMAT = 1
FEATURES = ('uav_descriptor', 'context_descriptor', 'similarities', 'pos_pred', 'dir_pred')
LABELS = ('position', 'heading', 'inside', 'overlap', 'case', 'row', 'index')


def cache_path(cache_dir, manifest_path):
    name = os.path.basename(manifest_path)
    for ext in ('.csv.gz', '.csv'):
        if name.endswith(ext):
            name = name[:-len(ext)]
    return os.path.join(cache_dir, f'{name}.features.pt')


def expected_meta(checkpoint_sha256, amp):
    return dict(format=FORMAT, checkpoint_sha256=checkpoint_sha256, model_config=dict(BEARING_V5A_KWARGS),
                transform=repr(upstream_transform()), amp=amp)


@torch.no_grad()
def extract(model, loader, device, amp_ctx):
    """Frozen features and labels for every row of the loader's manifest, in manifest order."""
    model.eval()
    keep = {k: [] for k in FEATURES + LABELS}
    for batch in loader:
        b = to_device(batch, device)
        with amp_ctx():
            out = model(b['patches'], return_aux=True)
        for k in FEATURES:
            keep[k].append(out[k].float().cpu())
        for k in LABELS:
            keep[k].append(batch[k])
    return {k: torch.cat(v) for k, v in keep.items()}


class CachedFeatures(Dataset):
    """Items with the keys of ShiftedBlockDataset except 'patches', plus the cached features."""

    def __init__(self, tensors, n_rows):
        self.t = {k: v[:n_rows] for k, v in tensors.items()}
        self.n = n_rows

    @classmethod
    def open(cls, cache_dir, manifest_info, checkpoint_sha256, manifest, amp):
        """Load the cache of a verified manifest (train_coverage.verify_manifest info) and reject it
        unless manifest content, checkpoint, model config, transform and precision all match; the
        first len(manifest) rows are used (training/validation limits keep manifest prefixes)."""
        path = cache_path(cache_dir, manifest_info['path'])
        if not os.path.exists(path):
            raise FileNotFoundError(f'no feature cache {path}; run ood/feature_cache.py first')
        blob = torch.load(path, map_location='cpu', weights_only=True)
        meta, want = blob['meta'], expected_meta(checkpoint_sha256, amp)
        want['manifest_sha256'] = manifest_info['content_sha256']
        bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
        if bad:
            raise ValueError(f'stale or incompatible feature cache {path}: {bad}')
        n = len(manifest)
        t = blob['tensors']
        if len(t['row']) < n or not (t['row'][:n].numpy() == manifest.row.to_numpy()).all() \
                or not (t['case'][:n].numpy() == manifest.case.to_numpy()).all():
            raise ValueError(f'feature cache {path} rows do not match the manifest')
        return cls(t, n)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.t.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', nargs='+', required=True, help='train/val manifests (never test)')
    ap.add_argument('--out', default='outputs/feature_cache')
    ap.add_argument('--checkpoint', default=RELEASED)
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--dset', default=DSET)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', choices=['auto', 'off', 'fp16', 'bf16'], default='auto')
    args = ap.parse_args()
    device = resolve_device(args.device)
    amp, amp_ctx, _ = amp_settings(args.amp, device)
    meta_csv = f'{args.data}/{args.dset}/metadata/metadata.csv'
    df, meta_sha = load_metadata(args.data, args.dset), sha256_file(meta_csv)
    ck_sha = sha256_file(args.checkpoint)
    model = CoverageBearingUAV(mode='baseline')
    model.load_bearing_checkpoint(args.checkpoint)
    model.to(device)
    os.makedirs(args.out, exist_ok=True)
    for path in args.manifest:
        split = 'val' if os.path.basename(path).startswith('val') else 'train'
        P, info = verify_manifest(path, split, df, meta_sha)
        loader = DataLoader(ShiftedBlockDataset(P, args.data), batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == 'cuda')
        t0 = time.time()
        tensors = extract(model, loader, device, amp_ctx)
        meta = dict(expected_meta(ck_sha, amp), manifest=path, manifest_sha256=info['content_sha256'],
                    split=split, rows=len(P), checkpoint=args.checkpoint, metadata_sha256=meta_sha,
                    torch=str(torch.__version__), git=git_rev(), created=time.strftime('%Y-%m-%d %H:%M:%S'))
        out = cache_path(args.out, path)
        atomic_save(dict(meta=meta, tensors=tensors), out)
        mem = (f', peak GPU memory {torch.cuda.max_memory_allocated(device) / 2 ** 30:.2f} GiB'
               if device.type == 'cuda' else '')
        print(f'{path}: {len(P)} rows in {time.time() - t0:.0f}s ({len(P) / (time.time() - t0):.0f} pairs/s{mem}) -> {out}',
              flush=True)


if __name__ == '__main__':
    main()
