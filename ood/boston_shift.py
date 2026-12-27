"""Boston-CVGL adapter for the Test 1 pipeline: partition-aware shift manifests and a dataset that
plugs into ShiftGroups / eval_boston.py. See BOSTON_EVAL.md.

Shared with Bearing-UAV-90K (imported, not copied): case labels, overlap ratio, target coordinates
(shift_geometry.shift_record), shift distances and directions, image transform, item layout.

Coordinates. A Boston observation becomes a Bearing-UAV-style record: block_x / block_y are the mosaic
tile column / row of p1, x_norm / y_norm the offset from the block centre in 32 m units with y DOWN,
theta the heading counter-clockwise in the y-up map frame. shift_record() then works in mosaic pixels
(0 ... 24575) exactly as it does in city-image pixels.

Shift rule (the only geometric change). Bearing-UAV reflects an axis when the block would leave the
4096 px city image. Here the allowed area is not a rectangle but the core tiles of the observation's
own split that are fully valid in every reference year. The candidates are tried in the order
(+dx, +dy), (-dx, +dy), (+dx, -dy), (-dx, -dy) and the first block lying entirely in the allowed area is
used. On a rectangular area this is identical to the original per-axis reflection (tested). If no
candidate fits, the whole observation is dropped for every model and listed in the manifest sidecar.

Manifests depend on the geography only, so Boston-SY and Boston-CY share them.
Reference pixels come from memory-mapped mosaics (python -m datasets.boston_cvgl.export_mosaic).
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from shift_dataset import CASES, REQUIRED, ShiftedBlockDataset, check_labels, save_manifest, upstream_transform
from shift_geometry import BLOCK, DEFAULT_D, DIRS8, M_PER_PX, TILE, shift_record

ROOT, NPY = 'data/Boston_CVGL', 'data/Boston_CVGL_npy'
BENCHMARKS = {'SY': 'sameyear', 'CY': 'crossyear'}
SPLITS = ('dev', 'val', 'test')
TILES_K = (0, 1, 2, 3)
REFLECT = ((1, 1), (-1, 1), (1, -1), (-1, -1))


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip', keep_default_na=False)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------- dataset tables
class Boston:
    """The Boston-CVGL tables the evaluation needs (no rasterio)."""

    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text())
        t, cfg = self.meta['transform'], self.meta['generation']['config']
        self.left, self.top, self.gsd = t['gdal_geotransform'][0], t['gdal_geotransform'][3], t['gsd_m']
        self.shape = (t['height'], t['width'])
        o = cfg['observations']
        if (self.gsd != M_PER_PX or cfg['tiles']['size_px'] != TILE or cfg['tiles']['size_m'] != TILE * M_PER_PX
                or list(o['size_px']) != [TILE, TILE] or list(o['footprint_m']) != [TILE * M_PER_PX] * 2):
            raise ValueError('Boston-CVGL must have 0.25 m pixels and 64 m / 256 px tiles and queries')
        man = self.root / 'manifests'
        self.tiles = read_csv(man / 'tiles.csv')
        self.obs = read_csv(man / 'observations.csv')
        self.bench = {b: read_csv(man / f'{f}.csv') for b, f in BENCHMARKS.items()}
        geo = ['obs_id', 'split', 'region_id', 'block_row', 'block_col', 'x_norm', 'y_norm', 'theta', 'x_cosa', 'y_sina']
        if not self.bench['SY'][geo].equals(self.bench['CY'][geo]):
            raise ValueError('Boston-SY and Boston-CY geometry differ')
        self.years = {b: (int(d.reference_year.iloc[0]), int(d.query_year.iloc[0])) for b, d in self.bench.items()}

    def records(self):
        """One Bearing-UAV-style record per observation (columns used by shift_record)."""
        d = self.bench['SY']
        row = pd.Index(self.obs.obs_id).get_indexer(d.obs_id)
        return pd.DataFrame(dict(row=row, obs_id=d.obs_id, region_id=d.region_id, split=d.split,
                                 block_x=d.block_col, block_y=d.block_row, x_norm=d.x_norm, y_norm=d.y_norm,
                                 theta=d.theta, x_cosa=d.x_cosa, y_sina=d.y_sina))

    def allowed(self, split):
        """[rows, cols] bool: core tiles of `split`, fully valid in every benchmark's reference year."""
        t = self.tiles
        out = np.zeros((t.row.max() + 1, t.col.max() + 1), bool)
        out[t.row, t.col] = (t.split == split) & (t.zone == 'core')
        im = read_csv(self.root / 'manifests' / 'imagery.csv')
        for y in {ry for ry, _ in self.years.values()}:
            v = im[(im.entity_type == 'tile') & (im.year == y)].set_index('entity_id').valid_fraction.reindex(t.tile_id)
            out[t.row, t.col] &= v.to_numpy() >= 1.0
        return out


# ---------------------------------------------------------------------------------- shifts
def block_fits(allowed, ox, oy):
    """True if the 512 px block with top-left mosaic pixel (ox, oy) touches allowed tiles only."""
    c0, r0 = math.floor(ox / TILE), math.floor(oy / TILE)
    c1, r1 = math.ceil((ox + BLOCK) / TILE), math.ceil((oy + BLOCK) / TILE)
    return (c0 >= 0 and r0 >= 0 and c1 <= allowed.shape[1] and r1 <= allowed.shape[0]
            and bool(allowed[r0:r1, c0:c1].all()))


def place_block(allowed, bx, by, sx, sy):
    """Top-left pixel of the block at tile (bx, by) shifted by (sx, sy) px, and the reflection used;
    None if no reflection fits. Feasibility is tested before rounding, as in shifted_origin()."""
    for fx, fy in REFLECT:
        nx, ny = bx * TILE + fx * sx, by * TILE + fy * sy
        if block_fits(allowed, nx, ny):
            return int(round(nx)), int(round(ny)), (fx, fy)
    return None


def boston_plan(records, allowed, seed=0, ds=DEFAULT_D, tiles=TILES_K):
    """Test 1's plan() on Boston records of one split: (grid manifest, continuous manifest, dropped).

    Same draws as plan(): one angle and one of 8 grid directions per observation from
    default_rng(seed), shared by all shifts. The records are first put in a seeded random order,
    because the Boston manifests are sorted geographically (the Bearing-UAV split indices are already
    random), so --limit N takes a spatially unbiased subset."""
    rec = records.iloc[np.random.default_rng([seed, 1]).permutation(len(records))]
    rng = np.random.default_rng(seed)
    phis, dirs = rng.uniform(0, 2 * math.pi, len(rec)), rng.integers(0, 8, len(rec))
    out, dropped, k = {'grid': [], 'continuous': []}, [], 0
    for r, phi, di in zip(rec.itertuples(index=False), phis, dirs):
        bx, by, rows, bad = int(r.block_x), int(r.block_y), [], []
        shifts = [('grid', t, DIRS8[di][0] * t * TILE, DIRS8[di][1] * t * TILE) for t in tiles]
        shifts += [('continuous', d, d / M_PER_PX * math.cos(phi), d / M_PER_PX * math.sin(phi)) for d in ds]
        for kind, d, sx, sy in shifts:
            hit = place_block(allowed, bx, by, sx, sy)
            if hit is None:
                bad.append(f'{kind}:{d}')
                continue
            nx, ny, (fx, fy) = hit
            s = shift_record(r, nx, ny)
            grid = kind == 'grid'
            rows.append((kind, dict(
                sample=k, row=r.row, obs_id=r.obs_id, region_id=r.region_id, split=r.split, city='boston',
                block_x=bx, block_y=by, theta=r.theta,
                d_m=round(math.hypot(s['shift_x_m'], s['shift_y_m']), 1) if grid else d,
                shift_tiles=d if grid else np.nan, **s, reflect_x=fx < 0, reflect_y=fy < 0,
                cos_t=r.x_cosa, sin_t=r.y_sina)))
        if bad:                                  # keep the pairs identical across shifts and models
            dropped.append(dict(obs_id=r.obs_id, infeasible=bad))
            continue
        for kind, row in rows:
            out[kind].append(row)
        k += 1
    P = {kind: pd.DataFrame(rows) for kind, rows in out.items()}
    for M in P.values():
        M['kind'] = np.where((M.shift_x_m == 0) & (M.shift_y_m == 0), 'unshifted',
                             'grid' if M.shift_tiles.notna().all() else 'continuous')
        check_manifest(M, allowed)
    return P['grid'], P['continuous'], dropped


def check_manifest(P, allowed):
    """Raise unless labels are self-consistent and every block lies in the allowed tiles of its split."""
    check_labels(P.assign(origin_x=0, origin_y=0))      # labels; its origin check is for 4096 px cities
    bad = [not block_fits(allowed, x, y) for x, y in zip(P.origin_x, P.origin_y)]
    if any(bad):
        raise ValueError(f'{sum(bad)} blocks leave the allowed tiles of their split')


def write_manifests(root, out, splits=SPLITS, seed=0):
    """Write (or verify) <out>/{split}_{grid,continuous}.csv + .json. An existing manifest that differs from
    the one this dataset produces raises: results of two dataset generations must not be mixed."""
    B = Boston(root)
    rec, info = B.records(), {}
    src = {f: B.meta['manifests'][f] for f in ('observations.csv', 'sameyear.csv', 'crossyear.csv', 'tiles.csv')}
    for f, h in src.items():
        if file_sha256(B.root / 'manifests' / f) != h:
            raise ValueError(f'{B.root}/manifests/{f} does not match metadata.json')
    for s in splits:
        g, c, dropped = boston_plan(rec[rec.split == s], B.allowed(s), seed)
        for name, P in (('grid', g), ('continuous', c)):
            path = Path(out) / f'{s}_{name}.csv'
            text = P.to_csv(index=False)
            sha = hashlib.sha256(text.encode()).hexdigest()
            if path.exists():
                if file_sha256(path) != sha:
                    raise SystemExit(f'{path} was built from another dataset generation or seed; use a new --out '
                                     'directory (or remove the old results yourself)')
            else:
                save_manifest(P, str(path), dict(
                    split=s, kind=name, seed=seed, ds=DEFAULT_D, tiles=list(TILES_K), sha256=sha,
                    n_observations=int(P['sample'].nunique()), dropped_observations=dropped,
                    reflected_pairs=int((P.reflect_x | P.reflect_y).sum()),
                    case_counts={int(k): int((P.case == k).sum()) for k in CASES}, dataset_manifests=src))
            info[s, name] = dict(path=str(path), sha256=sha, pairs=len(P), observations=int(P['sample'].nunique()),
                                 dropped=len(dropped))
    return info


# ---------------------------------------------------------------------------------- dataset
class Mosaic:
    """Memory-mapped uint8 mosaic [H, W, 3]; reopened (not copied) in every DataLoader worker."""

    def __init__(self, npy, year, shape, sha256=None):
        self.path = Path(npy) / f'{year}.npy'
        side = self.path.with_suffix('.json')
        if not self.path.exists() or not side.exists():
            raise SystemExit(f'{self.path} missing; run: .venv-boston/bin/python -m '
                             f'datasets.boston_cvgl.export_mosaic --years {year}')
        s = json.loads(side.read_text())
        if s['shape'] != [*shape, 3] or (sha256 and s['mosaic_sha256'] != sha256):
            raise SystemExit(f'{self.path} was exported from another mosaic; re-export it')
        self._a = None

    def __getitem__(self, idx):
        if self._a is None:
            self._a = np.load(self.path, mmap_mode='r')
        return self._a[idx]

    def __getstate__(self):
        return dict(path=self.path, _a=None)


class BostonShiftedBlocks(ShiftedBlockDataset):
    """ShiftedBlockDataset over Boston-CVGL for one benchmark (SY or CY): same items, patch order
    and transform; only the sources of the tiles (mosaic window) and of the query image differ."""

    def __init__(self, manifest, benchmark, root=ROOT, npy=NPY, transform=None, boston=None):
        missing = [c for c in REQUIRED if c not in manifest.columns and c != 'target_path']
        if missing:
            raise ValueError(f'manifest lacks columns {missing}')
        B = boston or Boston(root)
        ry, _ = B.years[benchmark]
        q = B.bench[benchmark].set_index('obs_id').query_path.reindex(manifest.obs_id)
        if q.isna().any() or (q == '').any():
            raise ValueError('observations without a query image')
        self.uav_path = np.asarray([os.path.join(root, p) for p in q], dtype=str)
        self.origin = manifest[['origin_x', 'origin_y']].to_numpy(np.int64)
        self.city = np.asarray(manifest.city, dtype=str)
        self.position = manifest[['x_new', 'y_new']].to_numpy(np.float32)
        self.heading = manifest[['cos_t', 'sin_t']].to_numpy(np.float32)
        self.inside = manifest.inside.to_numpy(bool).astype(np.float32)
        self.overlap = manifest.overlap.to_numpy(np.float32)
        self.case = manifest.case.to_numpy(np.int64)
        self.row = manifest.row.to_numpy(np.int64)
        for s, M in manifest.groupby('split'):
            check_manifest(M, B.allowed(s))
        self.transform = transform if transform is not None else upstream_transform()
        self.mosaic = Mosaic(npy, ry, B.shape, B.meta['mosaics'][str(ry)]['sha256'])

    def block(self, i):
        """The 512 px reference block of manifest row i, uint8 RGB."""
        nx, ny = (int(v) for v in self.origin[i])
        return np.array(self.mosaic[ny:ny + BLOCK, nx:nx + BLOCK])

    def tiles(self, i):
        b = self.block(i)
        if b.shape != (BLOCK, BLOCK, 3):
            raise ValueError(f'manifest row {i}: not a full {BLOCK} px crop')
        return [self.transform(Image.fromarray(np.ascontiguousarray(t))) for t in
                (b[:TILE, :TILE], b[:TILE, TILE:], b[TILE:, :TILE], b[TILE:, TILE:])]       # p1..p4


def merge_unique(grid, continuous):
    """Rows to run, grouped by observation: all continuous shifts plus the shifted grid blocks. The unshifted
    grid block equals the continuous d = 0 block, so it is not run twice. Returns (U, rows per group)."""
    U = pd.concat([continuous.assign(dist='continuous'), grid[grid.shift_tiles > 0].assign(dist='grid')],
                  ignore_index=True)
    U = U.sort_values('sample', kind='stable').reset_index(drop=True)
    n = U.groupby('sample').size()
    if n.nunique() != 1:
        raise ValueError('observations have different numbers of shifts')
    return U, int(n.iloc[0])


def split_unique(U, grid, continuous):
    """Inverse of merge_unique for a prediction table U: (grid table, continuous table) in manifest order."""
    key = ['sample', 'origin_x', 'origin_y']
    new = [c for c in U.columns if c not in continuous.columns and c != 'dist']
    out = []
    for name, M in (('grid', grid), ('continuous', continuous)):
        src = U[(U.dist == name) | ((U.dist == 'continuous') & (U.d_m == 0))] if name == 'grid' else U[U.dist == name]
        R = M.merge(src[key + new].drop_duplicates(key), on=key, how='left', validate='many_to_one')
        if len(R) != len(M) or R[new].isna().any().any():
            raise ValueError('predictions do not cover the manifest')
        out.append(R)
    return out

