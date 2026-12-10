"""Generate the canonical Boston-CVGL manifests, partitions and images from the aligned mosaics.

Canonical tables (manifests/):
  tiles.csv          one row per geographic reference tile (independent of year)
  observations.csv   one row per geographic observation: pose, footprint, split (independent of year)
  imagery.csv        (entity, year) -> image file, size, GSD, validity
  splits.geojson     regions, buffer zones and cores in EPSG:6491 (authoritative);
                     splits_lonlat.geojson is an RFC 7946 lon/lat copy for web maps
Derived benchmark manifests (Bearing-UAV-compatible nominal 2 x 2 reference blocks):
  sameyear.csv       Boston-SY: 2021 reference tiles, 2021 queries
  crossyear.csv      Boston-CY: 2019 reference tiles, 2023 queries (same observations)

Sampling. The study area is cut into reference tiles (64 m) and partition regions (24 x 24 tiles). Each
region belongs to one split. A buffer of buffer_m is removed from each region along every edge it
shares with a region of another split, which leaves the region's core. A stratum is the tile_m x
tile_m square centred on an interior tile-grid vertex. A stratum is eligible if the worst-case
envelope of its observations (any position in the stratum, any heading) and its nominal 2 x 2 block
lie inside the cores of one split (cores of adjacent same-split regions join), and are valid in
every year. An observation's region is the region containing its centre. Each split receives
round(N * split_fraction) observations (cumulative rounding, so the counts sum to N), spread evenly
over its K eligible strata: floor(n / K) each, plus one for n mod K strata drawn with `seed`. With
split_fractions = null, all N are spread over all strata, so every split has the same density.
Positions are continuous and uniform within the stratum, and headings are uniform on [0, 360),
drawn from an RNG seeded by (seed, vertex row, vertex col). Sampling never depends on image content.

Images. Reference tiles are exact pixel windows of the mosaic when tile size / tile px = gsd, and
are resampled otherwise. Queries are geographically exact rotated crops of the mosaic: bilinear, one
sample at each output pixel centre, see geometry.rotated_crop. Fully valid images are RGB PNGs.
Partly valid tiles are RGBA PNGs with alpha = validity. Tiles with no valid pixel are not written.
PNG is lossless. No augmentation, noise or normalization is applied.

  python -m datasets.boston_cvgl.generate --root data/Boston_CVGL                      # full dataset
  python -m datasets.boston_cvgl.generate --root data/Boston_CVGL --count 100 --tiles referenced
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from PIL import Image
from rasterio.windows import Window

from .common import (DEFAULT_ROOT, SPLITS, git_revision, load_config, sha256, software_versions,
                     write_json)
from .geometry import Grid, footprint_corners, rotated_crop, transformer, wrap180, xy_to_lonlat
from .preprocess import GDAL_ENV, dest_grid

CHUNK_TILES = 16
PNG_LEVEL = 6
MANIFESTS = ('tiles.csv', 'observations.csv', 'imagery.csv', 'sameyear.csv', 'crossyear.csv',
             'splits.geojson', 'splits_lonlat.geojson')


# ------------------------------------------------------------------------------ grid and partitions
def tile_id(tile_m, left, bottom):
    return f't{tile_m:g}_{left:.0f}_{bottom:.0f}'


def tile_table(cfg, grid):
    tm = cfg['tiles']['size_m']
    n_cols, n_rows = (grid.right - grid.left) / tm, (grid.top - grid.bottom) / tm
    tpx = tm / grid.gsd
    if any(abs(v - round(v)) > 1e-9 for v in (n_cols, n_rows, tpx)):
        raise ValueError('tile size must divide the study area and be a whole number of mosaic pixels')
    n_cols, n_rows, tpx = int(round(n_cols)), int(round(n_rows)), int(round(tpx))
    row, col = np.divmod(np.arange(n_rows * n_cols), n_cols)
    left, top = grid.left + col * tm, grid.top - row * tm
    t = pd.DataFrame(dict(row=row, col=col, left=left, bottom=top - tm, right=left + tm, top=top,
                          center_e=left + tm / 2, center_n=top - tm / 2))
    t.insert(0, 'tile_id', [tile_id(tm, a, b) for a, b in zip(t.left, t.bottom)])
    t['center_lon'], t['center_lat'] = xy_to_lonlat(t.center_e.values, t.center_n.values, cfg['crs'])
    t['px_row0'], t['px_col0'] = row * tpx, col * tpx
    t['px_row1'], t['px_col1'] = t.px_row0 + tpx, t.px_col0 + tpx
    return t, n_rows, n_cols, tpx


def partitions(cfg, grid, n_rows, n_cols):
    """Regions (one split each), buffer zones and cores, as shapely polygons in the projected CRS."""
    p, tm = cfg['partitions'], cfg['tiles']['size_m']
    R, W, assign = p['region_tiles'], p['buffer_m'], p['regions']
    if (len(assign), len(assign[0])) != (n_rows / R, n_cols / R):
        raise ValueError(f'partitions.regions must be a {n_rows // R} x {n_cols // R} grid')
    regions = []
    for rr, line in enumerate(assign):
        for cc, split in enumerate(line):
            if split not in SPLITS:
                raise ValueError(f'unknown split {split!r}')
            l, t = grid.left + cc * R * tm, grid.top - rr * R * tm
            regions.append(dict(region_id=f'r{rr}c{cc}', split=split, rr=rr, cc=cc,
                                region=shapely.box(l, t - R * tm, l + R * tm, t)))
    for reg in regions:
        others = shapely.union_all([o['region'] for o in regions if o['split'] != reg['split']])
        buf = shapely.Polygon()
        if W > 0 and not others.is_empty:
            buf = shapely.intersection(reg['region'], others.buffer(W, join_style='mitre'))
            buf = shapely.Polygon() if buf.area == 0 else buf
        reg['buffer'], reg['core'] = buf, reg['region'].difference(buf)
    return regions


def tile_validity(root, years, tiles, n_rows, n_cols, tpx):
    """Valid-pixel fraction of every tile in every year, from the mosaic masks (read in strips)."""
    out = {}
    for y in years:
        frac = np.zeros((n_rows, n_cols))
        with rasterio.Env(**GDAL_ENV), rasterio.open(Path(root) / 'mosaics' / f'{y}.tif') as src:
            for r in range(n_rows):
                m = src.read_masks(1, window=Window(0, r * tpx, n_cols * tpx, tpx)) > 0
                frac[r] = m.reshape(tpx, n_cols, tpx).mean((0, 2))
        out[y] = frac
    return out


def eligible_strata(cfg, grid, regions, valid, n_rows, n_cols):
    """Interior vertices whose observation envelope and 2 x 2 block lie in the cores of one split and
    are valid in all years."""
    tm, R = cfg['tiles']['size_m'], cfg['partitions']['region_tiles']
    fw, fh = cfg['observations']['footprint_m']
    half = max(tm / 2 + math.hypot(fw, fh) / 2, tm)            # envelope vs 2 x 2 block
    vr, vc = np.meshgrid(np.arange(1, n_rows), np.arange(1, n_cols), indexing='ij')
    vr, vc = vr.ravel(), vc.ravel()
    ve, vn = grid.left + vc * tm, grid.top - vr * tm
    boxes = shapely.box(ve - half, vn - half, ve + half, vn + half)
    reg_idx = np.minimum(vr // R, n_rows // R - 1) * (n_cols // R) + np.minimum(vc // R, n_cols // R - 1)
    split_core = {s: shapely.union_all([r['core'] for r in regions if r['split'] == s]) for s in SPLITS}
    split = np.array([regions[i]['split'] for i in reg_idx])
    ok = shapely.covers(np.array([split_core[s] for s in split], dtype=object), boxes)
    b = cfg['observations'].get('bounds')
    if b:
        ok &= shapely.covers(shapely.box(b['left'], b['bottom'], b['right'], b['top']), boxes)
    k = math.ceil(half / tm)
    all_valid = np.logical_and.reduce([v >= 1.0 for v in valid.values()])
    pad = np.pad(all_valid, k, constant_values=False)
    for i in np.flatnonzero(ok):
        r, c = vr[i] + k, vc[i] + k                                # vertex = top-left corner of tile (r, c)
        ok[i] = pad[r - k:r + k, c - k:c + k].all()
    return pd.DataFrame(dict(vr=vr[ok], vc=vc[ok], e=ve[ok], n=vn[ok], split=split[ok]))


def region_index(cfg, grid, e, n):
    """Index into partitions() of the region containing each point (edges go to the south/east region)."""
    span = cfg['partitions']['region_tiles'] * cfg['tiles']['size_m']
    n_r, n_c = len(cfg['partitions']['regions']), len(cfg['partitions']['regions'][0])
    rr = np.clip(np.floor((grid.top - np.asarray(n)) / span).astype(int), 0, n_r - 1)
    cc = np.clip(np.floor((np.asarray(e) - grid.left) / span).astype(int), 0, n_c - 1)
    return rr * n_c + cc


def sample_observations(cfg, grid, strata, regions):
    o, tm = cfg['observations'], cfg['tiles']['size_m']
    N, seed, fr = o['count'], o['seed'], o.get('split_fractions')
    if fr:
        cum = np.rint(N * np.cumsum([fr[s] for s in SPLITS]) / sum(fr.values())).astype(int)
        groups = [(n, np.flatnonzero(strata.split.values == s)) for s, n in zip(SPLITS, np.diff(cum, prepend=0))]
    else:
        groups = [(N, np.arange(len(strata)))]
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(strata), int)
    for n, idx in groups:
        if n and not len(idx):
            raise RuntimeError('a split has no eligible strata: check coverage, partitions and footprint size')
        base, rem = divmod(n, max(len(idx), 1))
        counts[idx] = base
        counts[rng.choice(idx, rem, replace=False)] += 1
    rows = []
    for s, n in zip(strata.itertuples(), counts):
        if n == 0:
            continue
        rng = np.random.default_rng([seed, int(s.vr), int(s.vc)])
        d = rng.uniform(-tm / 2, tm / 2, (n, 2))
        hd = rng.uniform(0.0, 360.0, n)
        for k in range(n):
            rows.append((s.e + d[k, 0], s.n + d[k, 1], hd[k], f'v{s.vr:03d}_{s.vc:03d}', k, int(s.vr), int(s.vc)))
    df = pd.DataFrame(rows, columns=['easting', 'northing', 'heading_deg', 'stratum_id', 'stratum_sample',
                                     '_vr', '_vc'])
    ri = region_index(cfg, grid, df.easting.values, df.northing.values)
    df['region_id'] = [regions[i]['region_id'] for i in ri]
    df['split'] = [regions[i]['split'] for i in ri]
    df.insert(0, 'obs_id', [f'o{i:06d}' for i in range(len(df))])
    df['lon'], df['lat'] = xy_to_lonlat(df.easting.values, df.northing.values, cfg['crs'])
    df['heading_cos'], df['heading_sin'] = np.cos(np.radians(df.heading_deg)), np.sin(np.radians(df.heading_deg))
    fw, fh = o['footprint_m']
    df['footprint_w_m'], df['footprint_h_m'] = float(fw), float(fh)
    c = footprint_corners(df.easting.values, df.northing.values, df.heading_deg.values, fw, fh)
    for j, name in enumerate(('tl', 'tr', 'br', 'bl')):
        df[f'{name}_e'], df[f'{name}_n'] = c[:, j, 0], c[:, j, 1]
    df['seed'] = seed
    cols = ['obs_id', 'region_id', 'split', 'easting', 'northing', 'lat', 'lon', 'heading_deg',
            'heading_cos', 'heading_sin', 'footprint_w_m', 'footprint_h_m',
            'tl_e', 'tl_n', 'tr_e', 'tr_n', 'br_e', 'br_n', 'bl_e', 'bl_n',
            'stratum_id', 'stratum_sample', 'seed']
    return df[cols], df[['_vr', '_vc']].to_numpy()


# ------------------------------------------------------------------------------ images
def save_png(path, rgb, ok):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = rgb if ok.all() else np.dstack([rgb, np.where(ok, 255, 0).astype(np.uint8)])
    Image.fromarray(img).save(path, compress_level=PNG_LEVEL)


def chunk_task(a):
    """Materialize the tiles and observations of one chunk for one year."""
    root, year, grid, tiles, obs, tile_px, obs_px, obs_m, write_obs = a
    if not len(tiles) and not len(obs):
        return []
    tm = tiles.right.iloc[0] - tiles.left.iloc[0] if len(tiles) else None
    margin = math.hypot(*obs_m) / 2 + 2 * grid.gsd          # rotated footprint + bilinear support
    lb = [tiles[['left', 'bottom']].min().to_numpy()] if len(tiles) else []
    rt = [tiles[['right', 'top']].max().to_numpy()] if len(tiles) else []
    if len(obs):
        lb.append(obs[['easting', 'northing']].min().to_numpy() - margin)
        rt.append(obs[['easting', 'northing']].max().to_numpy() + margin)
    (l, b), (r, t) = np.min(lb, 0), np.max(rt, 0)
    r0, c0, r1, c1 = grid.window(l, b, r, t)
    win = Window(c0, r0, c1 - c0, r1 - r0)
    with rasterio.Env(**GDAL_ENV), rasterio.open(Path(root) / 'mosaics' / f'{year}.tif') as src:
        img = np.ascontiguousarray(np.moveaxis(src.read(window=win, boundless=True, fill_value=0), 0, -1))
        valid = src.read_masks(1, window=win, boundless=True) > 0
    sub = grid.subgrid(r0, c0, r1 - r0, c1 - c0)
    out = []
    native = tile_px * grid.gsd == tm
    for tl in tiles.itertuples():
        if native:
            rr, cc = tl.px_row0 - r0, tl.px_col0 - c0
            rgb, ok = img[rr:rr + tile_px, cc:cc + tile_px], valid[rr:rr + tile_px, cc:cc + tile_px]
        else:
            rgb, ok = rotated_crop(img, valid, sub, tl.center_e, tl.center_n, 0.0, tm, tm, tile_px, tile_px,
                                   max(1, round(tm / tile_px / grid.gsd)))
        f = float(ok.mean())
        path = f'tiles/{year}/{tl.tile_id}.png' if f > 0 and tl.write else ''
        if path:
            save_png(Path(root) / path, rgb, ok)
        out.append(('tile', tl.tile_id, year, path, tile_px, tile_px, tm / tile_px, f,
                    'pixel window' if native else 'bilinear'))
    ss = max(1, round(obs_m[0] / obs_px[0] / grid.gsd))
    for o in obs.itertuples():
        rgb, ok = rotated_crop(img, valid, sub, o.easting, o.northing, o.heading_deg, obs_m[0], obs_m[1],
                               obs_px[0], obs_px[1], ss)
        f = float(ok.mean())
        path = f'queries/{year}/{o.obs_id}.png' if write_obs and f > 0 else ''
        if path:
            save_png(Path(root) / path, rgb, ok)
        out.append(('observation', o.obs_id, year, path, obs_px[0], obs_px[1], obs_m[0] / obs_px[0], f,
                    'bilinear rotated' if ss == 1 else f'bilinear rotated, {ss}x{ss} supersampled'))
    return out


def materialize(root, cfg, grid, tiles, obs, years, write_tiles, write_queries, jobs):
    tm, o = cfg['tiles']['size_m'], cfg['observations']
    tiles = tiles.assign(write=write_tiles, _ch=(tiles.row // CHUNK_TILES) * 10_000 + tiles.col // CHUNK_TILES)
    oc = np.floor((obs.easting - grid.left) / tm).astype(int) // CHUNK_TILES
    orr = np.floor((grid.top - obs.northing) / tm).astype(int) // CHUNK_TILES
    obs = obs.assign(_ch=orr * 10_000 + oc)
    chunks = sorted(set(tiles._ch) | set(obs._ch))
    tg, og = dict(list(tiles.groupby('_ch'))), dict(list(obs.groupby('_ch')))
    empty_t, empty_o = tiles.iloc[:0], obs.iloc[:0]
    args = [(str(root), y, grid, tg.get(ch, empty_t), og.get(ch, empty_o), cfg['tiles']['size_px'],
             tuple(o['size_px']), tuple(o['footprint_m']), write_queries and y in o['query_years'])
            for y in years for ch in chunks]
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for k, res in enumerate(pool.map(chunk_task, args, chunksize=1)):
            rows += res
            print(f'\r  images: chunk {k + 1}/{len(args)}', end='', flush=True)
    print()
    im = pd.DataFrame(rows, columns=['entity_type', 'entity_id', 'year', 'path', 'width_px', 'height_px',
                                     'gsd_m', 'valid_fraction', 'method'])
    im['materialized'] = im.path != ''
    im['source'] = [f'mosaics/{y}.tif' for y in im.year]
    return im.sort_values(['entity_type', 'year', 'entity_id'], ascending=[False, True, True]).reset_index(drop=True)


# ------------------------------------------------------------------------------ manifests
def benchmark_table(cfg, obs, vrc, tiles, imagery, key):
    """Bearing-UAV-compatible nominal 2 x 2 block rows for one benchmark configuration."""
    bc, tm = cfg['benchmarks'][key], cfg['tiles']['size_m']
    ry, qy = bc['reference_year'], bc['query_year']
    tid = tiles.set_index(['row', 'col']).tile_id
    paths = imagery.set_index(['entity_type', 'entity_id', 'year']).path
    vr, vc = vrc[:, 0], vrc[:, 1]
    sa_left, sa_top = cfg['study_area']['left'], cfg['study_area']['top']
    d = pd.DataFrame(dict(obs_id=obs.obs_id, split=obs.split, region_id=obs.region_id,
                          benchmark=bc['name'], reference_year=ry, query_year=qy))
    d['query_path'] = [paths.get(('observation', i, qy), '') for i in obs.obs_id]
    d['block_row'], d['block_col'] = vr - 1, vc - 1
    d['block_left'], d['block_top'] = sa_left + (vc - 1) * tm, sa_top - (vr - 1) * tm
    d['block_center_e'], d['block_center_n'] = sa_left + vc * tm, sa_top - vr * tm
    for p, (dr, dc) in zip(('p1', 'p2', 'p3', 'p4'), ((0, 0), (0, 1), (1, 0), (1, 1))):   # TL TR BL BR
        d[f'{p}_tile'] = [tid[(r, c)] for r, c in zip(vr - 1 + dr, vc - 1 + dc)]
        d[f'{p}_path'] = [paths.get(('tile', t, ry), '') for t in d[f'{p}_tile']]
    unit = tm / 2
    d['x_norm'] = (obs.easting.values - d.block_center_e.values) / unit
    d['y_norm'] = (d.block_center_n.values - obs.northing.values) / unit
    d['x_uccs'], d['y_uccs'] = d.x_norm, -d.y_norm
    d['theta'] = wrap180(obs.heading_deg.values)
    d['x_cosa'], d['y_sina'] = obs.heading_cos.values, obs.heading_sin.values
    ok = (d.query_path != '') & (d[[f'p{i}_path' for i in range(1, 5)]] != '').all(1)
    return d[ok].reset_index(drop=True)


def geojson(regions, crs, cfg, obs, tiles, to_lonlat=False):
    tf = transformer(crs, 'EPSG:4326') if to_lonlat else None

    def geom(g):
        if to_lonlat:
            g = shapely.transform(g.segmentize(16.0), lambda xy: np.column_stack(tf.transform(xy[:, 0], xy[:, 1])))
        return shapely.geometry.mapping(g)

    feats = []
    sa = cfg['study_area']
    feats.append(dict(type='Feature', geometry=geom(shapely.box(sa['left'], sa['bottom'], sa['right'], sa['top'])),
                      properties=dict(kind='study_area')))
    for reg in regions:
        n_obs = int((obs.region_id == reg['region_id']).sum())
        n_tiles = int((tiles.region_id == reg['region_id']).sum())
        for kind in ('region', 'core', 'buffer'):
            g = reg[kind]
            if g.is_empty:
                continue
            props = dict(kind=kind, region_id=reg['region_id'], split=reg['split'],
                         area_m2=round(g.area, 3))
            if kind == 'region':
                props.update(n_observations=n_obs, n_tiles=n_tiles)
            feats.append(dict(type='Feature', geometry=geom(g), properties=props))
    fc = dict(type='FeatureCollection', features=feats)
    if not to_lonlat:
        fc['crs'] = dict(type='name', properties=dict(name=f'urn:ogc:def:crs:{crs.replace(":", "::")}'))
    return fc


def check_persisted_partitions(root, fc, force):
    path = Path(root) / 'manifests' / 'splits.geojson'
    if not path.exists() or force:
        return
    key = lambda c: sorted((f['properties'].get('region_id', ''), f['properties']['kind'],
                            f['properties'].get('split', ''), json.dumps(f['geometry'], sort_keys=True))
                           for f in c['features'])
    if key(json.loads(path.read_text())) != key(json.loads(json.dumps(fc))):
        raise RuntimeError(f'{path} differs from the configured partitions; refusing to change the '
                           'official partitions (use --force, or a new --root, to define new ones)')


def generate(root, cfg, jobs=8, tiles_mode='all', write_images=True, force=False):
    t0 = time.time()
    root = Path(root)
    years = cfg['years']
    grid = dest_grid(cfg)
    for y in years:                                    # all mosaics must share the grid exactly
        with rasterio.open(root / 'mosaics' / f'{y}.tif') as s:
            if (s.crs.to_string() != rasterio.crs.CRS.from_user_input(cfg['crs']).to_string()
                    or not np.allclose(tuple(s.transform)[:6], (grid.gsd, 0, grid.left, 0, -grid.gsd, grid.top))
                    or (s.width, s.height) != (grid.width, grid.height)):
                raise ValueError(f'mosaics/{y}.tif does not match the configured grid; rerun preprocess.py')

    tiles, n_rows, n_cols, tpx = tile_table(cfg, grid)
    regions = partitions(cfg, grid, n_rows, n_cols)
    reg_of_tile = region_index(cfg, grid, tiles.center_e.values, tiles.center_n.values)
    tiles['region_id'] = [regions[i]['region_id'] for i in reg_of_tile]
    tiles['split'] = [regions[i]['split'] for i in reg_of_tile]
    boxes = shapely.box(tiles.left, tiles.bottom, tiles.right, tiles.top)
    tiles['zone'] = np.where(shapely.covers(np.array([regions[i]['core'] for i in reg_of_tile], dtype=object),
                                            boxes), 'core', 'buffer')
    valid = tile_validity(root, years, tiles, n_rows, n_cols, tpx)
    strata = eligible_strata(cfg, grid, regions, valid, n_rows, n_cols)
    obs, vrc = sample_observations(cfg, grid, strata, regions)
    print(f'  {len(tiles)} tiles, {len(strata)} eligible strata, {len(obs)} observations')

    fc = geojson(regions, cfg['crs'], cfg, obs, tiles)
    check_persisted_partitions(root, fc, force)

    if tiles_mode == 'all':
        write_tiles = np.ones(len(tiles), bool)
    elif tiles_mode == 'referenced':
        ref = {(r + dr, c + dc) for r, c in vrc - 1 for dr in (0, 1) for dc in (0, 1)}
        write_tiles = np.array([(r, c) in ref for r, c in zip(tiles.row, tiles.col)])
    else:
        write_tiles = np.zeros(len(tiles), bool)
    write_tiles &= write_images
    imagery = materialize(root, cfg, grid, tiles, obs, years, write_tiles, write_images, jobs)

    man = root / 'manifests'
    man.mkdir(parents=True, exist_ok=True)
    tiles.to_csv(man / 'tiles.csv', index=False)
    obs.to_csv(man / 'observations.csv', index=False)
    imagery.to_csv(man / 'imagery.csv', index=False)
    bench = {k: benchmark_table(cfg, obs, vrc, tiles, imagery, k) for k in ('sameyear', 'crossyear')}
    for k, d in bench.items():
        d.to_csv(man / f'{k}.csv', index=False)
    write_json(man / 'splits.geojson', fc)
    write_json(man / 'splits_lonlat.geojson', geojson(regions, cfg['crs'], cfg, obs, tiles, to_lonlat=True))
    write_json(root / 'config.json', cfg)

    split_stats = {}
    for s in SPLITS:
        regs = [r for r in regions if r['split'] == s]
        split_stats[s] = dict(
            n_regions=len(regs), region_area_km2=round(sum(r['region'].area for r in regs) / 1e6, 4),
            core_area_km2=round(sum(r['core'].area for r in regs) / 1e6, 4),
            n_strata=int((strata.split == s).sum()),
            n_observations=int((obs.split == s).sum()),
            observation_fraction=round(float((obs.split == s).mean()), 4),
            n_tiles=int((tiles.split == s).sum()), n_core_tiles=int(((tiles.split == s) & (tiles.zone == 'core')).sum()))
    mosaics = {str(y): json.loads((root / 'mosaics' / f'{y}.json').read_text()) for y in years}
    prov_path = root / 'raw' / 'provenance.json'
    meta = dict(
        name=cfg['name'], schema_version=cfg['schema_version'],
        description='Planar geographic observations sampled from aligned MassGIS orthophoto mosaics '
                    '(2019, 2021, 2023) of central Boston. Not real UAV imagery.',
        crs=cfg['crs'], crs_wkt=rasterio.crs.CRS.from_user_input(cfg['crs']).to_wkt(),
        lonlat_crs='EPSG:4326', lonlat_transformation=transformer(cfg['crs'], 'EPSG:4326').description,
        transform=dict(gdal_geotransform=list(grid.transform), width=grid.width, height=grid.height, gsd_m=grid.gsd),
        study_area=dict(projected=dict(cfg['study_area']),
                        lonlat_corners={k: list(xy_to_lonlat(x, y, cfg['crs'])) for k, (x, y) in dict(
                            top_left=(grid.left, grid.top), top_right=(grid.right, grid.top),
                            bottom_right=(grid.right, grid.bottom), bottom_left=(grid.left, grid.bottom)).items()}),
        years=years, query_years=cfg['observations']['query_years'], benchmarks=cfg['benchmarks'],
        conventions=dict(
            projected_axes='x = easting (m), y = northing (m)',
            raster='north-up; E = left + gsd * col, N = top - gsd * row; (col, row) are pixel-EDGE '
                   'coordinates; pixel [r, c] covers [c, c+1) x [r, r+1) and its centre is (c+0.5, r+0.5)',
            image_axes='arrays are [row, col, band]; x right, y down',
            heading='degrees CCW in the y-up map frame from grid east to the query image +x (right) axis; '
                    'image right = (cos h, sin h), image down = (sin h, -cos h) in (E, N); h = 0 is north-up',
            heading_reference='grid east / grid north of EPSG:6491; grid north differs from true north by the '
                              'meridian convergence, 0.25-0.30 degrees in magnitude across the study area',
            footprint_corners='outer corners of the query image: tl, tr, br, bl (image orientation)',
            tile_id='t<size_m>_<left E>_<bottom N> (SW corner in EPSG:6491 metres)',
            benchmark_blocks='p1..p4 = top-left, top-right, bottom-left, bottom-right tiles of the 2 x 2 block '
                             'centred on the tile vertex nearest the observation; x_norm, y_norm = offset from '
                             'the block centre in units of tile_m / 2, y down; x_uccs = x_norm, y_uccs = -y_norm; '
                             'theta = heading wrapped to [-180, 180)'),
        source=json.loads(prov_path.read_text()) if prov_path.exists() else None,
        source_checksums={y: m['sources'] for y, m in mosaics.items()},
        mosaics={y: {k: m[k] for k in ('file', 'sha256', 'valid_fraction', 'rgb_mean', 'rgb_std', 'method',
                                       'source_crs', 'source_res_m')} for y, m in mosaics.items()},
        generation=dict(config=cfg, tiles_materialized=tiles_mode if write_images else 'none',
                        queries_materialized=bool(write_images), png_compress_level=PNG_LEVEL,
                        n_tiles=len(tiles), tile_grid=[n_rows, n_cols], n_eligible_strata=len(strata),
                        n_observations=len(obs), benchmark_rows={k: len(d) for k, d in bench.items()},
                        seconds=round(time.time() - t0, 1)),
        seeds=dict(observations=cfg['observations']['seed'], partition_assignment=cfg['partitions']['assignment_seed']),
        partitions=split_stats,
        software=software_versions(), git=git_revision(),
        manifests={m: sha256(man / m) for m in MANIFESTS})
    write_json(root / 'metadata.json', meta)
    print(f'  done in {meta["generation"]["seconds"]} s; splits: '
          + ', '.join(f'{s} {v["n_observations"]} ({v["observation_fraction"]:.1%})' for s, v in split_stats.items()))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--count', type=int, help='override observations.count')
    ap.add_argument('--seed', type=int, help='override observations.seed')
    ap.add_argument('--tiles', choices=['all', 'referenced', 'none'], default='all',
                    help='which reference tiles to write as PNG (referenced = blocks of the observations)')
    ap.add_argument('--no-images', action='store_true', help='manifests only')
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--force', action='store_true', help='allow partitions that differ from an existing splits.geojson')
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.count is not None:
        cfg['observations']['count'] = a.count
    if a.seed is not None:
        cfg['observations']['seed'] = a.seed
    generate(a.root, cfg, a.jobs, a.tiles, not a.no_images, a.force)


if __name__ == '__main__':
    main()
