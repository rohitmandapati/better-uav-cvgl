"""Test 1 block-shift geometry, case labels and split, shared by eval_shift.py and shift_dataset.py.

Moved unchanged from ood/eval_shift.py, which re-exports every name, so
`from eval_shift import label` etc. keep working. The only change: the per-pair columns of
plan() are computed by shift_record(), which the training sampler in shift_dataset.py reuses.

Geometry (verified with ood/check_geometry.py):
  city image 4096 px, 0.25 m/px; tile 256 px = 64 m; block 512 px = 128 m;
  1 normalized unit = 128 px = 32 m; block edges at +-2 units; training positions in [-1, 1].
  block_x/block_y are x/y tile offsets; y points down. p1..p4 = top-left, top-right,
  bottom-left, bottom-right. A block is identified by its top-left pixel (origin_x, origin_y).

Cases (from the true position (x', y') relative to the shifted block, in units):
  1  |x'|,|y'| <= 1            position in the training region
  2  inside block, not case 1  position inside block (<= 2) but outside the training region
  3  outside block, overlap > 0
  4  footprint does not overlap the block
"""
import math

import numpy as np
import pandas as pd

TILE, BLOCK, UNIT, M_PER_PX = 256, 512, 128, 0.25
M_PER_UNIT = UNIT * M_PER_PX                      # 32 m
CITY_PX = 4096
RSI = {
    '34bc': '35.67091338738739_139.69289911300856_1791.95_1024_1024_4326_city',
    '36bc': '25.030947387387386_121.51462868800057_1791.95_1024_1024_4326_city',
    '37bc': '1.2897673873873876_103.84197619336068_1791.95_1024_1024_4326_city',
    '38bc': '37.75538738738739_-122.4533351740761_1791.95_1024_1024_4326_city',
}
DEFAULT_D = [0, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192]


# ---------------------------------------------------------------- data split
def split_indices(n, split='test'):
    """Same split as Bearing-UAV's par_dataloader (85/5/10, torch seed 42)."""
    import torch
    from torch.utils.data import random_split
    tr, va = int(0.85 * n), int(0.05 * n)
    parts = random_split(range(n), [tr, va, n - tr - va], generator=torch.Generator().manual_seed(42))
    return list(dict(zip(['train', 'val', 'test'], parts))[split].indices)


# ---------------------------------------------------------------- geometry
def city_of(p):          # './Bearing_UAV_90K/citya/sat_254k_34bc_b15_s100/...' -> '34bc'
    return p.split('/')[3].split('_')[2]


def shifted_origin(bx, by, d_m, phi):
    """Top-left pixel of the shifted block. An axis that would leave the image is reflected."""
    s = d_m / M_PER_PX
    ox, oy = bx * TILE, by * TILE
    sx, sy = s * math.cos(phi), s * math.sin(phi)
    nx, ny = ox + sx, oy + sy
    lim = CITY_PX - BLOCK
    if not 0 <= nx <= lim:
        nx = ox - sx
    if not 0 <= ny <= lim:
        ny = oy - sy
    return int(round(nx)), int(round(ny))


_U, _V = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41))   # footprint sample grid (units)


def overlap_ratio(x, y, theta_deg):
    """Fraction of the 2x2-unit footprint (64 m square, rotated by theta) inside the block [-2,2]^2.
    Approximation: square footprint, theta counter-clockwise in a y-up frame."""
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    px = x + c * _U - s * _V
    py_up = -y + s * _U + c * _V          # work in y-up, then flip back
    inside = (np.abs(px) <= 2) & (np.abs(py_up) <= 2)
    return float(inside.mean())


def label(x, y, theta):
    ov = overlap_ratio(x, y, theta)
    inside = abs(x) <= 2 and abs(y) <= 2
    if abs(x) <= 1 and abs(y) <= 1:
        case = 1
    elif inside:
        case = 2
    elif ov > 0:
        case = 3
    else:
        case = 4
    dist_out = math.hypot(max(abs(x) - 2, 0), max(abs(y) - 2, 0)) * M_PER_UNIT
    return case, inside, ov, dist_out


DIRS8 = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
N_BLOCKS = CITY_PX // TILE - 1                       # 15 block positions per axis (0..14)


def grid_origin(bx, by, k, dx, dy):
    """Top-left pixel of the block k tiles away in direction (dx, dy); an axis leaving the grid is reflected."""
    nbx, nby = bx + dx * k, by + dy * k
    if not 0 <= nbx < N_BLOCKS:
        nbx = bx - dx * k
    if not 0 <= nby < N_BLOCKS:
        nby = by - dy * k
    return nbx * TILE, nby * TILE


def valid_origin(nx, ny):
    """True if the 512 px block with top-left pixel (nx, ny) lies inside the city image."""
    lim = CITY_PX - BLOCK
    return 0 <= nx <= lim and 0 <= ny <= lim


def shift_record(r, nx, ny):
    """Per-pair columns of plan() for metadata row r on the block with top-left pixel (nx, ny):
    actual shift from the original block, true position (x', y') in that block's units, labels."""
    bx, by = int(r.block_x), int(r.block_y)
    px = (bx + 1) * TILE + r.x_norm * UNIT          # UAV center, city-image pixels
    py = (by + 1) * TILE + r.y_norm * UNIT
    x, y = (px - (nx + TILE)) / UNIT, (py - (ny + TILE)) / UNIT
    case, inside, ov, dist_out = label(x, y, r.theta)
    dxm, dym = (nx - bx * TILE) * M_PER_PX, (ny - by * TILE) * M_PER_PX
    return dict(shift_x_m=dxm, shift_y_m=dym,
                phi_deg=math.degrees(math.atan2(dym, dxm)) % 360 if (dxm or dym) else 0.0,
                x_orig=r.x_norm, y_orig=r.y_norm, x_new=x, y_new=y,
                case=case, inside=inside, overlap=ov, dist_out_m=dist_out,
                origin_x=nx, origin_y=ny)


def plan(df, idx, ds, seed, grid=False, tiles=(0, 1, 2, 3)):
    """One row per (test sample, shift): shifted block origin, new target, labels."""
    rng = np.random.default_rng(seed)
    phis = rng.uniform(0, 2 * math.pi, len(idx))
    dirs = rng.integers(0, 8, len(idx))
    out = []
    for k, (i, phi, di) in enumerate(zip(idx, phis, dirs)):
        r = df.iloc[i]
        bx, by = int(r.block_x), int(r.block_y)
        for t, d in enumerate(tiles if grid else ds):
            if grid:
                nx, ny = grid_origin(bx, by, d, *DIRS8[di])
            else:
                nx, ny = shifted_origin(bx, by, d, phi)
            rec = shift_record(r, nx, ny)
            out.append(dict(sample=k, row=i, city=city_of(r.p1_path), block_x=bx, block_y=by,
                            theta=r.theta,
                            d_m=round(math.hypot(rec['shift_x_m'], rec['shift_y_m']), 1) if grid else d,
                            shift_tiles=d if grid else np.nan, **rec,
                            target_path=r.target_path, cos_t=r.x_cosa, sin_t=r.y_sina))
    return pd.DataFrame(out)
