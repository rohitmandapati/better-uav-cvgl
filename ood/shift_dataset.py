"""Shifted reference-block dataset: (UAV observation, 2x2 reference block) pairs with
containment and footprint-overlap labels, for training and evaluating invalid-block detectors.

Every pair is one row of a *manifest* (pandas DataFrame, same columns as Test 1's plan()). The
block is cropped on demand from the 4096 px city image, so no shifted image is ever written to
disk. Geometry, case labels and the split come from shift_geometry.py (Test 1, unchanged).

Manifests
  training_manifest(df, cfg, epoch)  train split only. Each pair gets a target case (exact counts
                                     from cfg.case_probs) and a perturbation kind, then a
                                     perturbation is drawn until its *computed* label is that case.
  evaluation_manifest(df, split, grid)
                                     val/test: Test 1's plan() exactly as eval_shift.py runs it
                                     (seed 0, DEFAULT_D or tiles 0-3); not balanced or resampled.
  save_manifest / load_manifest      CSV(.gz) + JSON sidecar (config, counts, data hash, git rev)

Datasets
  ShiftedBlockDataset(manifest, data)  item = dict(patches [5,3,256,256], position [2],
                                       heading [2], inside, overlap, case, row, index)
  ShiftGroups(dataset, n)              eval_shift.py view: item = the n consecutive rows of one
                                       observation, [n, 5, 3, 256, 256], UAV decoded once

Image loading is Test 1's: city image and UAV image decoded with PIL as RGB; tiles p1..p4 =
top-left, top-right, bottom-left, bottom-right of the block; UAV image is patch 5; each patch goes
through Bearing-UAV's transform_pipeline3() (ToTensor + ImageNet Normalize).

Build manifests (run from better-uav-cvgl/, CPU):
  python ood/shift_dataset.py --out outputs/shift_dataset            # train seed 0 + val manifests
  python ood/shift_dataset.py --seed 1 --epochs 3 --out outputs/shift_dataset
See ood/SHIFT_DATASET.md.
"""
import argparse, hashlib, importlib.util, json, math, os, subprocess, sys, time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from shift_geometry import (TILE, BLOCK, CITY_PX, RSI, DEFAULT_D, DIRS8, split_indices, city_of,
                            shifted_origin, grid_origin, valid_origin, shift_record, plan)

DATA, DSET = 'data/Bearing_UAV_90K', 'c4m_254k_96bc_b15_s100_v3d'      # eval_shift.py defaults
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEARING_DIR = os.path.join(REPO, 'external', 'bearinguav')
CASES = (1, 2, 3, 4)
KINDS = ('unshifted', 'grid', 'continuous')
REQUIRED = ['row', 'city', 'target_path', 'origin_x', 'origin_y', 'x_new', 'y_new', 'cos_t', 'sin_t',
            'inside', 'overlap', 'case']


# ---------------------------------------------------------------------------------- data
def load_metadata(data=DATA, dset=DSET):
    return pd.read_csv(f'{data}/{dset}/metadata/metadata.csv')


def upstream_transform():
    """Bearing-UAV's transform_pipeline3() (ToTensor + ImageNet Normalize), imported unmodified."""
    if importlib.util.find_spec('cvphr') is None:
        sys.path.insert(0, BEARING_DIR)
    from cvphr.utils.utils_transform import transform_pipeline3
    return transform_pipeline3()


class CityImages:
    """City images as uint8 RGB arrays [4096, 4096, 3], decoded once per process and cached.

    The cache is not pickled: workers started with fork share the parent's arrays copy-on-write
    (decode them in the parent first, e.g. ShiftedBlockDataset(preload=True)); workers started
    with spawn decode their own copy on first use.
    """

    def __init__(self, data=DATA, cities=()):
        self.data = data
        self._img = {}
        for c in cities:
            self[c]

    def path(self, city):
        return f'{self.data}/city_rsi/{RSI[city]}.jpg'

    def __getitem__(self, city):
        img = self._img.get(city)
        if img is None:
            img = np.asarray(Image.open(self.path(city)).convert('RGB'))
            if img.shape != (CITY_PX, CITY_PX, 3):
                raise ValueError(f'{self.path(city)}: expected {(CITY_PX, CITY_PX, 3)}, got {img.shape}')
            self._img[city] = img
        return img

    def __getstate__(self):
        return {'data': self.data, '_img': {}}


# ---------------------------------------------------------------------------------- datasets
class ShiftedBlockDataset(Dataset):
    """One item per manifest row; no random state, so items do not depend on the worker count.

    item = {'patches':  float32 [5, 3, 256, 256]  tiles p1..p4 of the block, then the UAV image
            'position': float32 [2]   true (x', y') relative to *this* block, normalized units
            'heading':  float32 [2]   (cos, sin) of theta from the metadata (x_cosa, y_sina)
            'inside':   float32 []    1 for Cases 1-2, 0 for Cases 3-4
            'overlap':  float32 []    computed footprint/block overlap ratio in [0, 1]
            'case':     int64 []      1-4
            'row':      int64 []      original metadata row
            'index':    int64 []      manifest row (join key for the diagnostic columns)}
    Items are a deterministic function of the manifest row (unless `transform` is random).
    """

    def __init__(self, manifest, data=DATA, transform=None, preload=True):
        missing = [c for c in REQUIRED if c not in manifest.columns]
        if missing:
            raise ValueError(f'manifest lacks columns {missing}')
        self.data = os.path.normpath(data)
        self.origin = manifest[['origin_x', 'origin_y']].to_numpy(np.int64)
        self.city = np.asarray(manifest.city, dtype=str)
        root = os.path.dirname(self.data)
        self.uav_path = np.asarray([os.path.join(root, p[2:]) for p in manifest.target_path], dtype=str)
        self.position = manifest[['x_new', 'y_new']].to_numpy(np.float32)
        self.heading = manifest[['cos_t', 'sin_t']].to_numpy(np.float32)
        self.inside = manifest.inside.to_numpy(bool).astype(np.float32)
        self.overlap = manifest.overlap.to_numpy(np.float32)
        self.case = manifest.case.to_numpy(np.int64)
        self.row = manifest.row.to_numpy(np.int64)
        check_labels(manifest)
        self.transform = transform if transform is not None else upstream_transform()
        self.cities = CityImages(self.data, sorted(set(self.city)) if preload else ())

    def __len__(self):
        return len(self.row)

    def uav(self, i):
        return self.transform(Image.open(self.uav_path[i]).convert('RGB'))

    def tiles(self, i):
        """The four 256 px tiles p1..p4 of manifest row i, transformed."""
        nx, ny = (int(v) for v in self.origin[i])
        b = self.cities[self.city[i]][ny:ny + BLOCK, nx:nx + BLOCK]
        if not valid_origin(nx, ny) or b.shape != (BLOCK, BLOCK, 3):
            raise ValueError(f'manifest row {i}: block at ({nx}, {ny}) is not a full {BLOCK} px crop')
        tiles = [b[:TILE, :TILE], b[:TILE, TILE:], b[TILE:, :TILE], b[TILE:, TILE:]]   # p1..p4
        return [self.transform(Image.fromarray(t)) for t in tiles]

    def patches(self, i, uav=None):
        return torch.stack(self.tiles(i) + [self.uav(i) if uav is None else uav])

    def __getitem__(self, i):
        f32, i64 = torch.float32, torch.int64
        return {'patches': self.patches(i),
                'position': torch.tensor(self.position[i], dtype=f32),
                'heading': torch.tensor(self.heading[i], dtype=f32),
                'inside': torch.tensor(self.inside[i], dtype=f32),
                'overlap': torch.tensor(self.overlap[i], dtype=f32),
                'case': torch.tensor(self.case[i], dtype=i64),
                'row': torch.tensor(self.row[i], dtype=i64),
                'index': torch.tensor(i, dtype=i64)}


class ShiftGroups(Dataset):
    """Evaluation view used by eval_shift.py: item k = manifest rows k*n ... k*n+n-1 (all shifts
    of one observation) as a [n, 5, 3, 256, 256] tensor; the UAV image is decoded once."""

    def __init__(self, dataset, n):
        self.ds, self.n = dataset, n
        for name in ('uav_path', 'city'):
            col = getattr(dataset, name)[:len(self) * n].reshape(len(self), n)
            if (col != col[:, :1]).any():
                raise ValueError(f'rows of a group must share {name}; is the manifest in plan() order?')

    def __len__(self):
        return len(self.ds) // self.n

    def __getitem__(self, k):
        uav = self.ds.uav(k * self.n)
        return torch.stack([self.ds.patches(i, uav) for i in range(k * self.n, (k + 1) * self.n)])


# ---------------------------------------------------------------------------------- checks
def check_labels(P):
    """Raise unless every row has a valid crop origin and self-consistent labels."""
    ok = np.array([valid_origin(x, y) for x, y in zip(P.origin_x, P.origin_y)], dtype=bool)
    if not ok.all():
        raise ValueError(f'{(~ok).sum()} manifest rows have block origins outside the city image')
    case, inside, ov = P.case.to_numpy(), P.inside.to_numpy(bool), P.overlap.to_numpy(float)
    if not np.isin(case, CASES).all():
        raise ValueError('case must be 1-4')
    if (inside != (case <= 2)).any():
        raise ValueError('inside must equal (case <= 2)')
    if ((ov < 0) | (ov > 1)).any() or (ov[case == 4] != 0).any() or (ov[case == 3] <= 0).any():
        raise ValueError('overlap must lie in [0, 1], be 0 for Case 4 and > 0 for Case 3')


def check_split(P, n_rows, split):
    """Raise unless every original row of manifest P belongs to `split` (85/5/10, torch seed 42)."""
    bad = set(P.row.tolist()) - set(split_indices(n_rows, split))
    if bad:
        raise ValueError(f'{len(bad)} manifest rows are not in the {split} split, e.g. {sorted(bad)[:5]}')


# ---------------------------------------------------------------------------------- sampling
@dataclass(frozen=True)
class SamplingConfig:
    """Training-pair sampling. Defaults: balanced Cases 1-4; half of Case 1 keeps the original
    block, half of Cases 2-4 uses tile-grid shifts, so crop alignment is independent of the case."""
    seed: int = 0
    pairs: int = 0                                   # pairs per epoch; 0 = one per training row
    case_probs: tuple = (0.25, 0.25, 0.25, 0.25)     # target fractions of Cases 1-4
    unshifted_frac: float = 0.5                      # Case 1 pairs on the original, unshifted block
    grid_frac: float = 0.5                           # Case 2-4 pairs from tile-grid shifts
    shift_range_m: tuple = (0.0, 192.0)              # continuous: d ~ U[lo, hi] m, direction ~ U[0, 2pi)
    grid_tiles: tuple = (1, 2, 3)                    # grid: k tiles in one of 8 directions
    max_tries: int = 1000                            # continuous candidates per observation
    max_redraws: int = 50                            # replacement observations per pair

    def __post_init__(self):
        p = np.asarray(self.case_probs, float)
        if p.shape != (4,) or (p < 0).any() or not math.isclose(p.sum(), 1.0, abs_tol=1e-9):
            raise ValueError('case_probs must be 4 non-negative numbers summing to 1')
        for name in ('unshifted_frac', 'grid_frac'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in [0, 1]')
        lo, hi = self.shift_range_m
        if not 0 <= lo <= hi or hi == 0:
            raise ValueError('shift_range_m must satisfy 0 <= lo <= hi, hi > 0')
        if not self.grid_tiles or any(int(k) != k or k < 1 for k in self.grid_tiles):
            raise ValueError('grid_tiles must be positive integers')
        if self.pairs < 0 or self.max_tries < 1 or self.max_redraws < 0:
            raise ValueError('pairs >= 0, max_tries >= 1, max_redraws >= 0 required')


def allocate(n, probs):
    """Integer counts summing to n, proportional to probs (largest remainder)."""
    raw = np.asarray(probs, float) * n
    cnt = np.floor(raw).astype(int)
    cnt[np.argsort(-(raw - cnt), kind='stable')[:n - cnt.sum()]] += 1
    return cnt


def requested_slots(n, cfg):
    """Exact (case, kind) counts for n pairs."""
    slots = {}
    for c, m in zip(CASES, allocate(n, cfg.case_probs)):
        aligned = int(round((cfg.unshifted_frac if c == 1 else cfg.grid_frac) * m))
        slots[(c, 'unshifted' if c == 1 else 'grid')] = aligned
        slots[(c, 'continuous')] = m - aligned
    return slots


def _perturb(r, case, kind, rng, cfg):
    """A block for observation r whose computed label is `case`, or None.
    Returns (shift_record, d_m, shift_tiles, grid_dir, tries)."""
    bx, by = int(r.block_x), int(r.block_y)
    home = (bx * TILE, by * TILE)
    if kind == 'unshifted':
        rec = shift_record(r, *home)
        return (rec, 0.0, 0, -1, 1) if rec['case'] == case else None
    if kind == 'grid':      # every (k, direction) option in random order; first match is uniform
        opts = [(k, di) for k in cfg.grid_tiles for di in range(8)]
        for tries, o in enumerate(rng.permutation(len(opts)), 1):
            k, di = opts[o]
            nx, ny = grid_origin(bx, by, int(k), *DIRS8[di])
            if valid_origin(nx, ny) and (nx, ny) != home:
                rec = shift_record(r, nx, ny)
                if rec['case'] == case:
                    return rec, round(math.hypot(rec['shift_x_m'], rec['shift_y_m']), 1), int(k), di, tries
        return None
    lo, hi = cfg.shift_range_m
    for tries in range(1, cfg.max_tries + 1):
        d, phi = rng.uniform(lo, hi), rng.uniform(0, 2 * math.pi)
        nx, ny = shifted_origin(bx, by, d, phi)
        if valid_origin(nx, ny) and (nx, ny) != home:
            rec = shift_record(r, nx, ny)
            if rec['case'] == case:
                return rec, d, np.nan, -1, tries
    return None


def training_manifest(df, cfg=None, epoch=0):
    """Case-controlled training pairs from the original training split only.

    Pair j gets a (case, kind) slot (exact counts, shuffled) and a training observation (a
    permutation of the split, repeated if pairs > split size). Its perturbation is drawn from an
    RNG seeded by (seed, epoch, j), so a pair does not depend on the others, the DataLoader or
    worker count. kind 'unshifted' keeps the original block; 'grid' tries all grid_tiles x 8
    directions in random order; 'continuous' draws (d, phi) up to max_tries times. Only
    perturbations whose computed label equals the slot's case are accepted. If an observation
    cannot reach the case it is replaced by a random training observation ('redraws' counts the
    replacements, 'assigned_row' keeps the first one); after max_redraws a RuntimeError is raised.
    Returns (manifest, info).
    """
    cfg = cfg or SamplingConfig()
    t0 = time.time()
    train = np.asarray(split_indices(len(df), 'train'))
    n = cfg.pairs or len(train)
    master = np.random.default_rng([cfg.seed, epoch])
    slots = requested_slots(n, cfg)
    order = [s for s, m in slots.items() for _ in range(m)]
    order = [order[i] for i in master.permutation(n)]
    obs = np.concatenate([master.permutation(train) for _ in range(-(-n // len(train)))])[:n]
    records = list(df.itertuples(index=False))

    out = []
    for j, ((case, kind), row) in enumerate(zip(order, obs)):
        rng = np.random.default_rng([cfg.seed, epoch, j])
        assigned = int(row)
        for redraw in range(cfg.max_redraws + 1):
            if redraw:
                row = train[rng.integers(len(train))]
            hit = _perturb(records[row], case, kind, rng, cfg)
            if hit is not None:
                break
        else:
            raise RuntimeError(
                f'pair {j}: no {kind} perturbation with Case {case} found for {cfg.max_redraws + 1} '
                f'observations (shift_range_m={cfg.shift_range_m}, grid_tiles={cfg.grid_tiles}, '
                f'max_tries={cfg.max_tries}); widen the ranges or lower this case/kind proportion')
        rec, d_m, k, di, tries = hit
        r = records[row]
        out.append(dict(sample=j, row=int(row), city=city_of(r.p1_path), block_x=int(r.block_x),
                        block_y=int(r.block_y), theta=r.theta, d_m=d_m, shift_tiles=k, **rec,
                        target_path=r.target_path, cos_t=r.x_cosa, sin_t=r.y_sina,
                        split='train', kind=kind, grid_dir=di, tries=tries, redraws=redraw,
                        assigned_row=assigned, epoch=epoch))
    P = pd.DataFrame(out)
    check_labels(P)
    check_split(P, len(df), 'train')
    realized = P.groupby(['case', 'kind']).size()
    if any(realized.get(s, 0) != m for s, m in slots.items()):      # cannot happen; guard anyway
        raise RuntimeError('realized (case, kind) counts differ from the requested ones')
    info = dict(split='train', epoch=epoch, config=asdict(cfg), n_pairs=n, n_split_rows=len(train),
                n_observations=int(P.row.nunique()),
                requested={f'{c}/{k}': int(m) for (c, k), m in slots.items()},
                realized={f'{c}/{k}': int(m) for (c, k), m in realized.items()},
                pairs_with_redraws=int((P.redraws > 0).sum()), max_tries_used=int(P.tries.max()),
                seconds=round(time.time() - t0, 1))
    return P, info


def evaluation_manifest(df, split='val', grid=False, seed=0, ds=DEFAULT_D, tiles=(0, 1, 2, 3)):
    """Test 1 perturbations of the val or test split, exactly as `eval_shift.py --split <split>
    [--grid]` plans them (defaults = Test 1 / A1 configuration). Not balanced or resampled."""
    if split not in ('val', 'test'):
        raise ValueError("evaluation manifests are for the 'val' or 'test' split")
    P = plan(df, split_indices(len(df), split), ds, seed, grid=grid, tiles=list(tiles))
    P['split'] = split
    P['kind'] = np.where((P.shift_x_m == 0) & (P.shift_y_m == 0), 'unshifted',
                         'grid' if grid else 'continuous')
    check_labels(P)
    return P


# ---------------------------------------------------------------------------------- manifest I/O
def _sidecar(path):
    for ext in ('.csv.gz', '.csv'):
        if path.endswith(ext):
            return path[:-len(ext)] + '.json'
    return path + '.json'


def git_rev():
    try:
        rev = subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', REPO, 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        return rev + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def save_manifest(P, path, info=None, metadata_csv=None):
    """Write P (CSV, gzip if path ends in .gz) and a JSON sidecar with provenance."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    P.to_csv(path, index=False)
    meta = dict(info or {}, n_rows=len(P), columns=list(P.columns), git=git_rev(),
                created=time.strftime('%Y-%m-%d %H:%M:%S'))
    if metadata_csv:
        meta['metadata_csv'] = metadata_csv
        meta['metadata_sha256'] = hashlib.sha256(open(metadata_csv, 'rb').read()).hexdigest()
    with open(_sidecar(path), 'w') as f:
        json.dump(meta, f, indent=2, default=str)
    return _sidecar(path)


def load_manifest(path):
    """Read a manifest; round_trip parsing restores the saved float64 values exactly."""
    return pd.read_csv(path, float_precision='round_trip')


# ---------------------------------------------------------------------------------- reporting
def describe(P, title):
    """Text summary: cases, kinds, overlap and shift distance by case."""
    shift = np.hypot(P.shift_x_m, P.shift_y_m)
    by = P.assign(shift_m=shift).groupby('case')
    cases = pd.DataFrame({'n': by.size(), 'frac': by.size() / len(P)})
    ov = by.overlap.describe(percentiles=[0.05, 0.5, 0.95])[['mean', 'min', '5%', '50%', '95%', 'max']]
    ov['frac<1'] = by.overlap.apply(lambda s: (s < 1).mean())
    sh = (P.assign(shift_m=shift).groupby(['case', 'kind']).shift_m
          .describe(percentiles=[0.05, 0.5, 0.95])[['count', 'mean', 'min', '5%', '50%', '95%', 'max']])
    pd.set_option('display.width', 200)
    return '\n'.join([
        f'== {title} ==',
        f'pairs {len(P)}   original observations {P.row.nunique()}   '
        f'valid (Cases 1-2) {P.inside.astype(bool).mean():.3f}   invalid {1 - P.inside.astype(bool).mean():.3f}',
        'cases:', cases.round(4).to_string(),
        'pairs by case and kind:', pd.crosstab(P.case, P.kind, margins=True).to_string(),
        'footprint overlap ratio by case:', ov.round(3).to_string(),
        'actual block shift (m) by case and kind:', sh.round(1).to_string(), ''])


def parse_args():
    d = SamplingConfig()
    ap = argparse.ArgumentParser(description='Build training and validation shift manifests.')
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--dset', default=DSET)
    ap.add_argument('--out', default='outputs/shift_dataset')
    ap.add_argument('--seed', type=int, default=d.seed)
    ap.add_argument('--epochs', type=int, default=1, help='write manifests for epochs 0..N-1')
    ap.add_argument('--pairs', type=int, default=d.pairs, help='pairs per epoch (0 = one per train row)')
    ap.add_argument('--case-probs', type=float, nargs=4, default=list(d.case_probs))
    ap.add_argument('--unshifted-frac', type=float, default=d.unshifted_frac)
    ap.add_argument('--grid-frac', type=float, default=d.grid_frac)
    ap.add_argument('--shift-range', type=float, nargs=2, default=list(d.shift_range_m), metavar=('LO', 'HI'))
    ap.add_argument('--grid-tiles', type=int, nargs='+', default=list(d.grid_tiles))
    ap.add_argument('--max-tries', type=int, default=d.max_tries)
    ap.add_argument('--max-redraws', type=int, default=d.max_redraws)
    ap.add_argument('--no-val', action='store_true', help='skip the validation manifests')
    return ap.parse_args()


def main():
    args = parse_args()
    meta_csv = f'{args.data}/{args.dset}/metadata/metadata.csv'
    df = load_metadata(args.data, args.dset)
    cfg = SamplingConfig(seed=args.seed, pairs=args.pairs, case_probs=tuple(args.case_probs),
                         unshifted_frac=args.unshifted_frac, grid_frac=args.grid_frac,
                         shift_range_m=tuple(args.shift_range), grid_tiles=tuple(args.grid_tiles),
                         max_tries=args.max_tries, max_redraws=args.max_redraws)
    lines = [f'metadata: {meta_csv}   rows: {len(df)}   config: {asdict(cfg)}', '']
    for e in range(args.epochs):
        P, info = training_manifest(df, cfg, epoch=e)
        path = f'{args.out}/train_seed{cfg.seed}_epoch{e}.csv.gz'
        save_manifest(P, path, info, meta_csv)
        req = pd.Series(info['requested']); rea = pd.Series(info['realized']).reindex(req.index, fill_value=0)
        lines += [describe(P, f'train seed {cfg.seed} epoch {e}: {path}'),
                  'requested vs realized (case/kind):',
                  pd.DataFrame({'requested': req, 'realized': rea, 'diff': rea - req}).to_string(),
                  f'pairs with replaced observations: {info["pairs_with_redraws"]}   '
                  f'max continuous tries: {info["max_tries_used"]}   build time: {info["seconds"]} s', '']
    if not args.no_val:
        for grid in (True, False):
            V = evaluation_manifest(df, 'val', grid=grid)
            path = f'{args.out}/val_{"grid" if grid else "continuous"}.csv.gz'
            save_manifest(V, path, dict(split='val', grid=grid, seed=0, ds=DEFAULT_D, tiles=[0, 1, 2, 3],
                                        source='shift_geometry.plan (Test 1 configuration)'), meta_csv)
            lines.append(describe(V, f'validation ({"grid" if grid else "continuous"}, Test 1 plan): {path}'))
    with open(f'{args.out}/summary.txt', 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
