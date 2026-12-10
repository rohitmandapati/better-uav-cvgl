"""Boston-CVGL tests on small synthetic georeferenced rasters (CPU only, no network).

Synthetic sources are written like MassGIS tiles (NAD83(2011) / UTM 19N, 4 bands, one lattice). Their
content is a known function of UTM position: R and G are steep wrapped ramps in easting and northing,
and B is a texture plus a per-year offset. The 2019 survey lacks one source tile, and one 2023 tile
declares nodata = 0 over a square hole. The sources go through the real pipeline (register_local ->
build_mosaic -> generate) into EPSG:6491.

    .venv-boston/bin/python -m pytest datasets/boston_cvgl/tests -q
"""
import copy
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from datasets.boston_cvgl import BostonCVGL
from datasets.boston_cvgl.common import load_config, sha256
from datasets.boston_cvgl.download import register_local, usng_name
from datasets.boston_cvgl.generate import MANIFESTS, generate
from datasets.boston_cvgl.geometry import (Grid, bilinear, footprint_corners, footprint_polygon,
                                           lonlat_to_xy, nominal_block, overlap_ratio, rotated_crop,
                                           transformer, xy_to_lonlat)
from datasets.boston_cvgl.preprocess import build_mosaic
from datasets.boston_cvgl.validate import alignment, phase_shift, validate

UTM = 'EPSG:6348'
SRC_RES, SRC_TILE = 0.2, 200.0
SLOPE, LO, SPAN = 1.5, 30.0, 190.0                 # ramp: LO + (SLOPE * metres) mod SPAN
YEARS = [2019, 2021, 2023]


def ramp(v):
    return LO + np.mod(SLOPE * v, SPAN)


def pattern(e, n, k):
    """Expected (R, G, B) at UTM (e, n) for year index k."""
    return ramp(e), ramp(n), 70 + 40 * k + 25 * np.sin(e / 3.1) * np.cos(n / 2.3)


def synth_config():
    cfg = copy.deepcopy(load_config())
    left, top = 231104, 902528
    cfg['study_area'] = dict(left=left, bottom=top - 512, right=left + 768, top=top)
    cfg['tiles'] = dict(size_m=32, size_px=128)
    cfg['observations'].update(count=150, seed=7, footprint_m=[32, 32], size_px=[128, 128])
    cfg['partitions'].update(region_tiles=8, buffer_m=32, regions=[['dev', 'test', 'val'],
                                                                   ['test', 'test', 'test']])
    cfg['mosaic'].update(chunk_px=1024, block_px=256, overviews=[2, 4])
    return cfg


def write_sources(root, cfg):
    sa = cfg['study_area']
    l, b, r, t = transformer(cfg['crs'], UTM).transform_bounds(sa['left'] - 20, sa['bottom'] - 20,
                                                                sa['right'] + 20, sa['top'] + 20)
    se = transformer(cfg['crs'], UTM).transform(sa['right'] - 40, sa['bottom'] + 40)
    mid = transformer(cfg['crs'], UTM).transform((sa['left'] + sa['right']) / 2, (sa['top'] + sa['bottom']) / 2)
    n_px = int(SRC_TILE / SRC_RES)
    c = (np.arange(n_px) + 0.5) * SRC_RES
    for k, y in enumerate(YEARS):
        d = root / 'raw' / str(y)
        d.mkdir(parents=True)
        for e0 in np.arange(math.floor(l / SRC_TILE), math.ceil(r / SRC_TILE)) * SRC_TILE:
            for n0 in np.arange(math.floor(b / SRC_TILE), math.ceil(t / SRC_TILE)) * SRC_TILE:
                has_se = e0 <= se[0] < e0 + SRC_TILE and n0 <= se[1] < n0 + SRC_TILE
                if y == 2019 and has_se:
                    continue                                    # missing coverage
                E, N = np.meshgrid(e0 + c, n0 + SRC_TILE - c)
                bands = [np.clip(np.rint(v), 0, 255).astype(np.uint8) for v in pattern(E, N, k)]
                nodata = None
                if y == 2023 and e0 <= mid[0] < e0 + SRC_TILE and n0 <= mid[1] < n0 + SRC_TILE:
                    hole = (np.abs(E - mid[0]) < 10) & (np.abs(N - mid[1]) < 10)
                    for a in bands:
                        a[hole] = 0
                    nodata = 0
                with rasterio.open(d / f'{int(e0)}_{int(n0)}.tif', 'w', driver='GTiff', width=n_px, height=n_px,
                                   count=4, dtype='uint8', crs=UTM, nodata=nodata,
                                   transform=from_origin(e0, n0 + SRC_TILE, SRC_RES, SRC_RES)) as f:
                    f.write(np.stack(bands + [np.full_like(bands[0], 9)]))
                    f.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined]
    return dict(se=se, hole=mid)


def build(root, cfg, mosaics_from=None, **kw):
    if mosaics_from is None:
        info = write_sources(root, cfg)
        register_local(root, cfg, YEARS)
        for y in YEARS:
            build_mosaic(root, cfg, y, jobs=2)
    else:
        info = None
        for sub in ('raw', 'mosaics'):
            shutil.copytree(mosaics_from / sub, root / sub)
    generate(root, cfg, jobs=2, **kw)
    return info


@pytest.fixture(scope='session')
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp('boston') / 'Boston_CVGL'
    cfg = synth_config()
    info = build(root, cfg)
    return root, cfg, info, BostonCVGL(root)


def asym(h=200, w=240):
    """Asymmetric test raster: R = col, G = row, B = mixed."""
    r, c = np.mgrid[:h, :w]
    return np.dstack([c % 256, r % 256, (3 * c + 7 * r) % 256]).astype(np.uint8), np.ones((h, w), bool)


# ---------------------------------------------------------------------------------------- 1
def test_coordinate_round_trips():
    lon, lat = -71.0589, 42.3601
    x, y = lonlat_to_xy(lon, lat)
    lon2, lat2 = xy_to_lonlat(x, y)
    assert abs(lon2 - lon) < 1e-9 and abs(lat2 - lat) < 1e-9
    g = Grid(231104.0, 902528.0, 0.25, 400, 300)
    col, row = np.random.default_rng(0).uniform(-10, 410, (2, 50))
    assert np.allclose(g.xy_to_colrow(*g.colrow_to_xy(col, row)), (col, row), atol=1e-9)
    # USNG names of real MassGIS tiles (bounds read from the distributed JPEG 2000 headers)
    assert usng_name(19, 'T', 327000, 4689000) == '19TCG270890'
    assert usng_name(19, 'T', 324000, 4686000) == '19TCG240860'


# ---------------------------------------------------------------------------------------- 2
def test_shared_alignment_across_years(synth):
    root, cfg, _, ds = synth
    profiles = []
    rng = np.random.default_rng(1)
    for k, y in enumerate(YEARS):
        with rasterio.open(root / 'mosaics' / f'{y}.tif') as s:
            profiles.append((s.crs.to_string(), tuple(s.transform), s.width, s.height, s.res))
            rgb = s.read()
            ok = s.read_masks(1) > 0
        rows, cols = rng.integers(0, rgb.shape[1], 4000), rng.integers(0, rgb.shape[2], 4000)
        keep = ok[rows, cols]
        rows, cols = rows[keep], cols[keep]
        x, yy = ds.grid.colrow_to_xy(cols + 0.5, rows + 0.5)
        e, n = transformer(cfg['crs'], UTM).transform(x, yy)
        er, eg, eb = pattern(e, n, k)
        for band, exp in ((0, er), (1, eg)):
            far = (exp > LO + 3) & (exp < LO + SPAN - 3)          # away from the ramp wrap
            res = rgb[band, rows, cols][far].astype(float) - exp[far]
            assert np.abs(res).max() <= 1.01, (y, band, np.abs(res).max())
            assert abs(res.mean()) < 0.05                      # < 3.3 cm systematic offset
        assert np.abs(rgb[2, rows, cols] - eb).mean() < 3      # year identity (B offset 40 per year)
    assert len(set(profiles)) == 1
    # cross-year alignment diagnostic: sign convention, then ~0 shift on identical synthetic geometry
    base = np.random.default_rng(2).random((128, 128))
    dy, dx, peak = phase_shift(base, np.roll(base, (3, -5), axis=(0, 1)))
    assert np.allclose((dy, dx), (3, -5), atol=0.01) and peak > 0.9
    _, summ = alignment(ds, step_m=192.0, patch_m=64.0)
    assert all(v['confident'] > 0 and v['median_abs_m'] < 0.05 for v in summ.values()), summ


# ---------------------------------------------------------------------------------------- 3
def test_pixel_center_and_edge_conventions(synth):
    root, cfg, _, ds = synth
    g = Grid(100.0, 200.0, 0.5, 10, 8)
    assert g.colrow_to_xy(0, 0) == (100.0, 200.0)                       # top-left corner (edge)
    assert g.colrow_to_xy(0.5, 0.5) == (100.25, 199.75)                 # centre of pixel [0, 0]
    assert g.window(100.0, 196.0, 105.0, 200.0) == (0, 0, 8, 10)        # edges are not widened
    assert g.window(100.1, 196.0, 104.9, 199.9) == (0, 0, 8, 10)
    with rasterio.open(root / 'mosaics' / '2021.tif') as s:
        sa = cfg['study_area']
        assert s.xy(0, 0) == (sa['left'] + 0.125, sa['top'] - 0.125)
        t = ds.tiles.iloc[37]
        win = s.read(window=((t.px_row0, t.px_row1), (t.px_col0, t.px_col1)))
    png, ok = ds.image('tile', t.tile_id, 2021)
    assert ok.all() and np.array_equal(png, np.moveaxis(win, 0, -1))
    crop, _ = ds.crop(2021, t.center_e, t.center_n, 0.0, ds.tile_m, ds.tile_m, ds.tile_px, ds.tile_px)
    assert np.array_equal(crop, png)                    # crop at heading 0 == tile, pixel for pixel


# ---------------------------------------------------------------------------------------- 4
def test_physical_crop_dimensions():
    img, ok = asym(400, 400)
    g = Grid(0.0, 100.0, 0.25, 400, 400)
    for h in (0.0, 37.0, 90.0, 211.5):
        c = footprint_corners(50.0, 50.0, h, 20.0, 10.0)
        assert np.isclose(np.linalg.norm(c[1] - c[0]), 20.0) and np.isclose(np.linalg.norm(c[3] - c[0]), 10.0)
        assert np.isclose(footprint_polygon(50.0, 50.0, h, 20.0, 10.0).area, 200.0)
    out, v = rotated_crop(img, ok, g, 50.0, 50.0, 0.0, 20.0, 10.0, 80, 40)
    assert out.shape == (40, 80, 3) and v.all()
    assert int(out[0, -1, 0]) - int(out[0, 0, 0]) == 79          # 20 m wide = 80 px east
    assert int(out[-1, 0, 1]) - int(out[0, 0, 1]) == 39          # 10 m high = 40 px south
    assert out[0, 0, 0] == (50 - 10) / 0.25 and out[0, 0, 1] == (100 - 55) / 0.25   # top-left pixel


# ---------------------------------------------------------------------------------------- 5
def test_rotations_0_90_180_270():
    img, ok = asym()
    g = Grid(0.0, 50.0, 0.25, 240, 200)
    x, y = 30.0, 25.0                                      # a pixel corner: samples hit pixel centres
    c0, _ = rotated_crop(img, ok, g, x, y, 0, 16, 16, 64, 64)
    c, r = g.xy_to_colrow(x, y)
    assert np.array_equal(c0, img[int(r) - 32:int(r) + 32, int(c) - 32:int(c) + 32])
    for h, k in ((90, -1), (180, 2), (270, 1), (-90, 1)):
        ch, v = rotated_crop(img, ok, g, x, y, h, 16, 16, 64, 64)
        assert v.all() and np.array_equal(ch, np.rot90(c0, k)), h  # map rotated clockwise by h
    c90, _ = rotated_crop(img, ok, g, x, y, 90, 16, 16, 64, 64)
    assert (np.diff(c90[:, 10, 0].astype(int)) == 1).all()      # image down = east (col up)
    assert (np.diff(c90[10, :, 1].astype(int)) == -1).all()     # image right = north (row down)
    # arbitrary heading: exact against a linear field f(E, N) = a + b E + c N (bilinear is exact)
    E, N = np.meshgrid(np.arange(240) * 0.25 + 0.125, 50 - (np.arange(200) * 0.25 + 0.125))
    f = lambda e, n: 20 + 2.0 * e + 1.5 * n
    lin = f(E, N).astype(np.float32)
    for h in (17.0, 133.0, 301.5):
        val, v = bilinear(lin, ok, *g.xy_to_colrow(*_sample_points(x, y, h, 12, 8, 48, 32)))
        assert v.all() and np.allclose(val, f(*_sample_points(x, y, h, 12, 8, 48, 32)), atol=1e-3)


def _sample_points(x, y, h, w, hgt, nw, nh):
    t = math.radians(h)
    u = ((np.arange(nw) + 0.5) / nw - 0.5) * w
    v = ((np.arange(nh) + 0.5) / nh - 0.5) * hgt
    return (x + u[None] * math.cos(t) + v[:, None] * math.sin(t),
            y + u[None] * math.sin(t) - v[:, None] * math.cos(t))


# ---------------------------------------------------------------------------------------- 6
def test_tile_adjacency_and_block_ordering(synth):
    root, cfg, _, ds = synth
    t = ds.tiles.set_index(['row', 'col'])
    assert ds.tiles.tile_id.is_unique
    r, c = 5, 9
    assert t.loc[(r, c + 1)].left == t.loc[(r, c)].right and t.loc[(r + 1, c)].top == t.loc[(r, c)].bottom
    im = ds.imagery[ds.imagery.entity_type == 'tile']
    assert all(set(im[im.year == y].entity_id) == set(ds.tiles.tile_id) for y in YEARS)
    sy = ds.benchmark('sameyear')
    for row in sy.head(10).itertuples():
        p = {k: ds.tile(getattr(row, f'{k}_tile')) for k in ('p1', 'p2', 'p3', 'p4')}
        assert p['p2'].left == p['p1'].right and p['p2'].top == p['p1'].top          # top-right
        assert p['p3'].top == p['p1'].bottom and p['p3'].left == p['p1'].left         # bottom-left
        assert p['p4'].left == p['p1'].right and p['p4'].top == p['p1'].bottom        # bottom-right
        assert (row.block_center_e, row.block_center_n) == (p['p1'].right, p['p1'].bottom)
        imgs = [ds.image('tile', getattr(row, f'{k}_tile'), 2021)[0] for k in ('p1', 'p2', 'p3', 'p4')]
        block = np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:])])
        ref, ok, _ = ds.window(2021, p['p1'].left, p['p3'].bottom, p['p2'].right, p['p1'].top)
        assert ok.all() and np.array_equal(block, ref)
        o = ds.observation(row.obs_id)
        col0, row0, xn, yn = nominal_block(o.easting, o.northing, ds.grid.left, ds.grid.top, ds.tile_m)
        assert (col0, row0) == (row.block_col, row.block_row)
        assert np.isclose(xn, row.x_norm) and np.isclose(yn, row.y_norm) and max(abs(xn), abs(yn)) <= 1
        assert np.array_equal(ds.neighborhood(o.easting, o.northing), [[row.p1_tile, row.p2_tile],
                                                                       [row.p3_tile, row.p4_tile]])


# ---------------------------------------------------------------------------------------- 7
def test_arbitrary_window_and_neighborhood(synth):
    root, cfg, _, ds = synth
    sa = cfg['study_area']
    req = (sa['left'] + 100.1, sa['bottom'] + 77.33, sa['left'] + 143.9, sa['bottom'] + 120.0)
    rgb, ok, (l, b, r, t) = ds.window(2021, *req)
    assert l <= req[0] < l + 0.25 and b <= req[1] < b + 0.25 and r - 0.25 < req[2] <= r and t - 0.25 < req[3] <= t
    with rasterio.open(root / 'mosaics' / '2021.tif') as s:
        ref = s.read(window=s.window(l, b, r, t))
    assert ok.all() and np.array_equal(rgb, np.moveaxis(ref, 0, -1))
    x, y = sa['left'] + 300.0, sa['top'] - 200.0
    ids = ds.neighborhood(x, y, 3, 3)
    mid = ds.tile(ids[1, 1])
    assert mid.left <= x < mid.right and mid.bottom < y <= mid.top               # odd: containing tile
    img, ok = ds.stitch(ids, 2021)
    assert img.shape == (3 * ds.tile_px, 3 * ds.tile_px, 3)
    assert np.array_equal(img[ds.tile_px:2 * ds.tile_px, ds.tile_px:2 * ds.tile_px],
                          ds.image('tile', ids[1, 1], 2021)[0])
    edge = ds.neighborhood(sa['left'] + 1.0, sa['top'] - 1.0, 2, 2)
    assert edge[0, 0] is None and edge[1, 1] is not None                          # outside -> None


# ---------------------------------------------------------------------------------------- 8
def test_nodata_and_out_of_bounds(synth):
    root, cfg, info, ds = synth
    sa = cfg['study_area']
    to_local = transformer(UTM, cfg['crs'])
    x, y = to_local.transform(*info['se'])
    rgb, ok = ds.crop(2019, x, y, 0.0, 8, 8, 32, 32)
    assert not ok.any() and not rgb.any()                       # missing 2019 source tile
    assert ds.crop(2021, x, y, 0.0, 8, 8, 32, 32)[1].all()
    hx, hy = to_local.transform(*info['hole'])
    assert not ds.crop(2023, hx, hy, 0.0, 8, 8, 32, 32)[1].any()  # declared nodata
    assert ds.crop(2023, hx + 25, hy, 0.0, 8, 8, 32, 32)[1].all()
    rgb, ok = ds.crop(2021, sa['left'] - 500, sa['top'] + 500, 33.0)
    assert not ok.any() and not rgb.any()                       # entirely outside the study area
    rgb, ok = ds.crop(2021, sa['left'] + 4.0, sa['top'] - 100.0, 0.0, 16, 16, 64, 64)
    assert not ok[:, :16].any() and ok[:, 16:].all() and not rgb[:, :16].any()   # partly outside
    _, v = bilinear(np.zeros((4, 4)), np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], bool),
                    np.array([1.0, 1.5, 2.7, 3.5]), np.array([1.0, 1.5, 2.7, 3.5]))
    assert v.tolist() == [False, False, True, True]
    im = ds.imagery
    t19 = im[(im.entity_type == 'tile') & (im.year == 2019)]
    part = t19[(t19.valid_fraction > 0) & (t19.valid_fraction < 1)].iloc[0]
    png, pok = ds.image('tile', part.entity_id, 2019)
    t = ds.tile(part.entity_id)
    assert np.array_equal(pok, ds.window(2019, t.left, t.bottom, t.right, t.top)[1])   # RGBA alpha = mask
    assert (t19.valid_fraction == 0).sum() > 0 and (t19[t19.valid_fraction == 0].path == '').all()
    obs = im[im.entity_type == 'observation']
    assert (obs.valid_fraction == 1).all()                      # intersection of valid coverage


# ---------------------------------------------------------------------------------------- 9
def test_exact_footprint_overlap():
    a = footprint_polygon(0, 0, 0, 64, 64)
    assert overlap_ratio(a, a) == 1.0
    assert np.isclose(overlap_ratio(a, footprint_polygon(32, 0, 0, 64, 64)), 0.5)
    assert np.isclose(overlap_ratio(a, footprint_polygon(0, 0, 45, 64, 64)), 2 * (math.sqrt(2) - 1))
    assert overlap_ratio(a, footprint_polygon(64.001, 0, 0, 64, 64)) == 0.0
    block = shapely.box(-64, -64, 64, 64)
    assert np.isclose(overlap_ratio(footprint_polygon(64, 0, 90, 64, 64), block), 0.5)


# ---------------------------------------------------------------------------------------- 10
def test_deterministic_generation(synth, tmp_path):
    root, cfg, _, _ = synth
    other = tmp_path / 'again'
    build(other, cfg, mosaics_from=root)
    for m in ('observations.csv', 'tiles.csv', 'imagery.csv', 'sameyear.csv', 'crossyear.csv', 'splits.geojson'):
        assert sha256(root / 'manifests' / m) == sha256(other / 'manifests' / m), m
    for p in sorted((root / 'queries' / '2023').glob('*.png'))[:20] + sorted((root / 'tiles' / '2019').glob('*.png'))[:20]:
        assert sha256(p) == sha256(other / p.relative_to(root))
    build_mosaic(other, cfg, 2023, jobs=3)                     # rebuild with another worker count
    with rasterio.open(root / 'mosaics' / '2023.tif') as a, rasterio.open(other / 'mosaics' / '2023.tif') as b:
        assert np.array_equal(a.read(), b.read()) and np.array_equal(a.read_masks(1), b.read_masks(1))
    cfg2 = copy.deepcopy(cfg)
    cfg2['observations']['seed'] = 8
    third = tmp_path / 'seed8'
    build(third, cfg2, mosaics_from=root, write_images=False)
    a = pd.read_csv(root / 'manifests' / 'observations.csv')
    b = pd.read_csv(third / 'manifests' / 'observations.csv')
    assert len(a) == len(b) and not np.allclose(a.easting, b.easting)


# ---------------------------------------------------------------------------------------- 11
def test_sameyear_crossyear_identical_geometry(synth):
    _, cfg, _, ds = synth
    sy, cy = ds.benchmark('sameyear'), ds.benchmark('crossyear')
    geo = ['obs_id', 'split', 'region_id', 'block_row', 'block_col', 'block_left', 'block_top',
           'p1_tile', 'p2_tile', 'p3_tile', 'p4_tile', 'x_norm', 'y_norm', 'theta', 'x_cosa', 'y_sina']
    assert len(sy) == len(ds.observations) and sy[geo].equals(cy[geo])
    assert (sy.reference_year == 2021).all() and (sy.query_year == 2021).all()
    assert (cy.reference_year == 2019).all() and (cy.query_year == 2023).all()
    assert sy.query_path.str.startswith('queries/2021/').all() and cy.query_path.str.startswith('queries/2023/').all()
    assert sy.p1_path.str.startswith('tiles/2021/').all() and cy.p4_path.str.startswith('tiles/2019/').all()
    o = ds.observations.set_index('obs_id').loc[sy.obs_id]
    assert np.allclose(np.cos(np.radians(sy.theta)), o.heading_cos) and np.allclose(sy.x_uccs, sy.x_norm)


# ---------------------------------------------------------------------------------------- 12
def test_split_isolation(synth):
    _, cfg, _, ds = synth
    fc = ds.splits()
    regions = [shapely.geometry.shape(f['geometry']) for f in fc['features'] if f['properties']['kind'] == 'region']
    sa = cfg['study_area']
    assert np.isclose(shapely.union_all(regions).area, (sa['right'] - sa['left']) * (sa['top'] - sa['bottom']))
    assert np.isclose(sum(r.area for r in regions), shapely.union_all(regions).area)        # disjoint
    cores = {}
    for f in fc['features']:
        if f['properties']['kind'] == 'core':
            cores.setdefault(f['properties']['split'], []).append(shapely.geometry.shape(f['geometry']))
    sy = ds.benchmark('sameyear')
    stuff = {}
    for s, grp in sy.groupby('split'):
        o = ds.observations.set_index('obs_id').loc[grp.obs_id].reset_index()
        fp = ds.footprints(o)
        blocks = shapely.box(grp.block_left, grp.block_top - 2 * ds.tile_m, grp.block_left + 2 * ds.tile_m, grp.block_top)
        core = shapely.union_all(cores[s])
        assert shapely.covered_by(fp, core).all() and shapely.covered_by(blocks, core).all()
        stuff[s] = shapely.union_all(np.concatenate([fp, blocks]))
    assert set(stuff) == {'dev', 'val', 'test'}
    for a in stuff:
        for b in stuff:
            if a < b:
                assert stuff[a].distance(stuff[b]) >= 2 * cfg['partitions']['buffer_m'] - 1e-6, (a, b)


# ---------------------------------------------------------------------------------------- 13
def test_manifest_associations(synth):
    root, cfg, _, ds = synth
    im = ds.imagery
    assert not im.duplicated(['entity_type', 'entity_id', 'year']).any()
    assert len(im) == len(YEARS) * (len(ds.tiles) + len(ds.observations))
    assert set(im[im.entity_type == 'observation'].entity_id) == set(ds.observations.obs_id)
    for p in im.path[im.materialized]:
        assert (root / p).is_file(), p
    q = im[(im.entity_type == 'observation') & im.materialized]
    assert set(q.year) == set(cfg['observations']['query_years'])
    for name in ('sameyear', 'crossyear'):
        b = ds.benchmark(name)
        assert set(b.obs_id) <= set(ds.observations.obs_id)
        for k in ('p1', 'p2', 'p3', 'p4'):
            assert set(b[f'{k}_tile']) <= set(ds.tiles.tile_id) and all((root / p).is_file() for p in b[f'{k}_path'])
    for m, h in ds.meta['manifests'].items():
        assert sha256(root / 'manifests' / m) == h
    assert set(ds.meta['manifests']) == set(MANIFESTS)
    o = ds.observations
    c = footprint_corners(o.easting, o.northing, o.heading_deg, o.footprint_w_m, o.footprint_h_m)
    assert np.allclose(c[:, 0], o[['tl_e', 'tl_n']]) and np.allclose(c[:, 2], o[['br_e', 'br_n']])
    q2023, ok = ds.image('observation', o.obs_id.iloc[3], 2023)
    again, ok2 = ds.crop(2023, o.easting.iloc[3], o.northing.iloc[3], o.heading_deg.iloc[3])
    assert np.array_equal(q2023, again) and ok.all() and ok2.all()      # PNG == regenerated crop


# ---------------------------------------------------------------------------------------- 14
def test_portability_after_moving_root(synth, tmp_path):
    root, _, _, ds = synth
    moved = tmp_path / 'copy'
    shutil.copytree(root, moved)
    final = tmp_path / 'elsewhere' / 'renamed'
    final.parent.mkdir()
    shutil.move(str(moved), str(final))
    ds2 = BostonCVGL(final)
    o = ds2.observations.obs_id.iloc[5]
    t = ds2.tiles.tile_id.iloc[11]
    for e, i, y in (('observation', o, 2021), ('tile', t, 2019)):
        assert np.array_equal(ds2.image(e, i, y)[0], ds.image(e, i, y)[0])
    assert np.array_equal(ds2.crop(2019, *ds2.observations[['easting', 'northing', 'heading_deg']].iloc[5])[0],
                          ds.crop(2019, *ds.observations[['easting', 'northing', 'heading_deg']].iloc[5])[0])
    for f in list((final / 'manifests').iterdir()) + [final / 'metadata.json'] + list((final / 'mosaics').glob('*.json')) \
            + list((final / 'raw').rglob('*.csv')):
        assert str(root) not in f.read_text(), f


# ---------------------------------------------------------------------------------------- validator
def test_validator_passes_on_synthetic_dataset(synth):
    root = synth[0]
    rep = validate(root, n_content=20)
    assert all(v['ok'] for v in rep.values()), {k: v for k, v in rep.items() if not v['ok']}
