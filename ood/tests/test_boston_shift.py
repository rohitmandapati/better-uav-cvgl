"""CPU tests of the Boston-CVGL adapter (ood/boston_shift.py).   python -m pytest ood/tests/test_boston_shift.py -q

Real-data tests need data/Boston_CVGL and data/Boston_CVGL_npy and are skipped otherwise.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import shapely
from PIL import Image

OOD = Path(__file__).resolve().parents[1]
REPO = OOD.parent
sys.path.insert(0, str(OOD))
import boston_shift as bs  # noqa: E402
from shift_geometry import BLOCK, DEFAULT_D, DIRS8, M_PER_PX, TILE, UNIT, grid_origin, shifted_origin  # noqa: E402

ROOT, NPY = REPO / bs.ROOT, REPO / bs.NPY
real = pytest.mark.skipif(not (ROOT / 'metadata.json').exists() or not (NPY / '2021.npy').exists(),
                          reason='Boston-CVGL or its exported mosaics not found')


@pytest.fixture(scope='module')
def boston():
    return bs.Boston(ROOT)


@pytest.fixture(scope='module')
def plans(boston):
    rec = boston.records()
    return {s: bs.boston_plan(rec[rec.split == s], boston.allowed(s)) for s in bs.SPLITS}


def raw_dataset(P, bench, boston):
    return bs.BostonShiftedBlocks(P, bench, str(ROOT), str(NPY), transform=lambda im: np.asarray(im), boston=boston)


# ---------------------------------------------------------------------------------- shift rule
def test_rectangular_area_reproduces_bearing_uav_reflection():
    """On a 4096 px square (16 x 16 tiles, all allowed) the rule equals Test 1's shifted/grid_origin."""
    allowed, rng = np.ones((16, 16), bool), np.random.default_rng(0)
    for _ in range(4000):
        bx, by = (int(v) for v in rng.integers(0, 15, 2))
        phi, d, k, di = rng.uniform(0, 2 * math.pi), rng.choice(DEFAULT_D), int(rng.integers(0, 4)), rng.integers(8)
        s = d / M_PER_PX
        assert bs.place_block(allowed, bx, by, s * math.cos(phi), s * math.sin(phi))[:2] == shifted_origin(bx, by, d, phi)
        dx, dy = DIRS8[di]
        assert bs.place_block(allowed, bx, by, dx * k * TILE, dy * k * TILE)[:2] == grid_origin(bx, by, k, dx, dy)


def test_infeasible_observation_is_dropped_for_all_shifts():
    allowed = np.zeros((20, 20), bool)
    allowed[5:7, 5:7] = True                                   # only the nominal block itself fits
    allowed[10:20, 10:20] = True
    rec = pd.DataFrame(dict(row=[0, 1], obs_id=['a', 'b'], region_id='r', split='val', block_x=[5, 14], block_y=[5, 14],
                            x_norm=0.1, y_norm=-0.2, theta=30.0, x_cosa=math.cos(math.radians(30)), y_sina=0.5))
    g, c, dropped = bs.boston_plan(rec, allowed)
    assert [d['obs_id'] for d in dropped] == ['a']
    assert set(g.obs_id) == set(c.obs_id) == {'b'} and len(g) == 4 and len(c) == 11


# ---------------------------------------------------------------------------------- real data
@real
def test_plans_deterministic_isolated_and_complete(boston, plans):
    geo = json.loads((ROOT / 'manifests/splits.geojson').read_text())
    core = {s: shapely.union_all([shapely.geometry.shape(f['geometry']) for f in geo['features']
                                  if f['properties'].get('kind') == 'core' and f['properties']['split'] == s])
            for s in bs.SPLITS}
    rec = boston.records()
    for s, (g, c, dropped) in plans.items():
        g2, c2, _ = bs.boston_plan(rec[rec.split == s].copy(), boston.allowed(s))
        pd.testing.assert_frame_equal(g, g2); pd.testing.assert_frame_equal(c, c2)
        assert not dropped and set(g.obs_id) == set(c.obs_id) == set(rec.obs_id[rec.split == s])
        assert len(g) == 4 * g.obs_id.nunique() and len(c) == 11 * c.obs_id.nunique()
        assert boston.allowed(s).sum() * 64 ** 2 == pytest.approx(core[s].area)      # core = whole tiles
        for P in (g, c):                                       # independent check against the core polygons
            left, top = boston.left + P.origin_x * M_PER_PX, boston.top - P.origin_y * M_PER_PX
            assert shapely.covers(core[s], shapely.box(left, top - 128, left + 128, top)).all()
            for t in bs.SPLITS:
                if t != s:
                    assert (shapely.distance(core[t], shapely.box(left, top - 128, left + 128, top)) >= 128 - 1e-6).all()


@real
def test_labels_against_projected_coordinates_and_exact_polygons(boston, plans):
    """x_new / y_new, containment and overlap recomputed from easting / northing / heading only."""
    obs = boston.obs.set_index('obs_id')
    for g, c, _ in plans.values():
        P = pd.concat([g, c], ignore_index=True)
        o = obs.loc[P.obs_id]
        ce, cn = boston.left + P.origin_x * M_PER_PX + 64, boston.top - P.origin_y * M_PER_PX - 64
        e, n = o.easting.to_numpy(), o.northing.to_numpy()
        np.testing.assert_allclose((e - ce) / 32, P.x_new, atol=1e-6)
        np.testing.assert_allclose((cn - n) / 32, P.y_new, atol=1e-6)
        inside = (np.abs(e - ce) <= 64) & (np.abs(n - cn) <= 64)
        assert (inside == P.inside).all() and (P.inside == P.case.le(2)).all()
        assert (P.case.eq(1) == ((np.abs(e - ce) <= 32) & (np.abs(n - cn) <= 32))).all()
        foot = shapely.polygons(np.stack([o[[f'{k}_e', f'{k}_n']].to_numpy() for k in ('tl', 'tr', 'br', 'bl')], 1))
        box = shapely.box(ce - 64, cn - 64, ce + 64, cn + 64)
        exact = shapely.area(shapely.intersection(foot, box)) / 64 ** 2
        assert np.abs(exact - P.overlap).max() < 0.03          # 41 x 41 sample approximation (Test 1's)
        assert (exact[P.case == 4] < 0.03).all()
        np.testing.assert_allclose(P.cos_t, np.cos(np.radians(o.heading_deg)), atol=1e-9)
        np.testing.assert_allclose(P.sin_t, np.sin(np.radians(o.heading_deg)), atol=1e-9)


@real
@pytest.mark.parametrize('bench', ['SY', 'CY'])
def test_unshifted_patches_equal_official_tiles_and_query(boston, plans, bench):
    """p1..p4 of unshifted blocks are the official TL, TR, BL, BR tile PNGs of the reference year."""
    g = plans['test'][0]
    P = g[g.kind == 'unshifted'].reset_index(drop=True)
    ds, B = raw_dataset(P, bench, boston), boston.bench[bench].set_index('obs_id')
    for i in range(len(P)):
        b = B.loc[P.obs_id[i]]
        for k, tile in enumerate(ds.tiles(i), 1):
            assert np.array_equal(tile, np.asarray(Image.open(ROOT / b[f'p{k}_path']).convert('RGB')))
        assert np.array_equal(ds.uav(i), np.asarray(Image.open(ROOT / b.query_path).convert('RGB')))
        assert f'/{ {"SY": 2021, "CY": 2023}[bench] }/' in ds.uav_path[i]


def render(block, x, y, cos, sin):
    """Query image predicted from the labels alone: 64 m crop of `block` centred at (x', y')."""
    u = np.arange(TILE) + 0.5 - TILE / 2
    U, V = np.meshgrid(u, u)
    col = BLOCK / 2 + x * UNIT + U * cos + V * sin - 0.5        # image right = (cos, sin) east/north, y down
    row = BLOCK / 2 + y * UNIT - U * sin + V * cos - 0.5
    return cv2.remap(block, col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR)


@real
def test_shifted_labels_reproduce_the_query_image(boston, plans):
    """End to end: position, heading and tile order together must re-create the Boston-SY query from
    the four stitched tiles; mirrored conventions must not."""
    P = pd.concat([pd.concat(p[:2]) for p in plans.values()])
    P = P[(P.overlap == 1) & (P.kind != 'unshifted')].reset_index(drop=True)
    ds = raw_dataset(P, 'SY', boston)
    good, flip_h, flip_y = [], [], []
    for i in range(0, len(P), max(1, len(P) // 60)):
        t, q, r = ds.tiles(i), ds.uav(i).astype(float), P.iloc[i]
        block = np.vstack([np.hstack(t[:2]), np.hstack(t[2:])])
        err = lambda *a: np.abs(render(block, *a).astype(float) - q)[16:-16, 16:-16].mean()
        good.append(err(r.x_new, r.y_new, r.cos_t, r.sin_t))
        flip_h.append(err(r.x_new, r.y_new, r.cos_t, -r.sin_t))
        flip_y.append(err(r.x_new, -r.y_new, r.cos_t, r.sin_t))
    assert len(good) >= 50 and max(good) < 1.0
    assert np.median(flip_h) > 10 and np.median(flip_y) > 10


@real
def test_merge_split_unique_roundtrip(plans):
    g, c, _ = plans['val']
    U, n = bs.merge_unique(g, c)
    assert n == 14 and len(U) == 14 * g.obs_id.nunique()
    U['val'] = U.origin_x * 1e5 + U.origin_y + U['sample'] / 1000
    for M, R in zip((g, c), bs.split_unique(U, g, c)):
        assert np.array_equal(R[M.columns].to_numpy(dtype=str), M.to_numpy(dtype=str))
        assert np.array_equal(R.val, M.origin_x * 1e5 + M.origin_y + M['sample'] / 1000)


@real
def test_manifests_refuse_another_generation(tmp_path):
    bs.write_manifests(str(ROOT), tmp_path, splits=('val',))
    bs.write_manifests(str(ROOT), tmp_path, splits=('val',))    # identical: accepted
    with pytest.raises(SystemExit):
        bs.write_manifests(str(ROOT), tmp_path, splits=('val',), seed=1)
