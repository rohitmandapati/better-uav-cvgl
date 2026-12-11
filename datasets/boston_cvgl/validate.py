"""Validate a generated Boston-CVGL dataset, measure cross-year alignment, draw the diagnostic figure.

Checks (diagnostics/validation.json; exit code 1 if any fails):
  checksums     manifests (and, unless --no-checksums, mosaics and source files) match metadata.json
  grids         all mosaics share CRS, transform and size, equal to metadata.json
  tiles         unique IDs; bounds, centres and pixel windows consistent with row / col
  observations  footprint corners and lon/lat recomputed from the pose; split = split of its region
  imagery       one row per (entity, year); every materialized file exists; PNG sizes (sample)
  benchmarks    SameYear / CrossYear share observations and geometry; p1..p4 adjacency; x/y_norm
  isolation     footprints and nominal blocks lie in their split's core; distances between splits
  content       sample of PNGs equals the image regenerated from the mosaic, pixel for pixel
Alignment (diagnostics/alignment.csv): phase correlation between years on a regular grid of 128 m
patches. The shift is the displacement of the later year relative to the earlier one, in metres
(east, north). Only patches with a correlation peak >= 0.05 enter the summary.

  python -m datasets.boston_cvgl.validate --root data/Boston_CVGL
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from PIL import Image

from .common import SPLITS, sha256, write_json
from .geometry import footprint_corners, xy_to_lonlat
from .reader import BostonCVGL

SPLIT_COLOR = {'dev': '#2a78d6', 'val': '#eb6834', 'test': '#1baf7a'}   # validated categorical slots 1-3
INK, INK2 = '#1f1f1e', '#5f5e5a'
PEAK_MIN = 0.05


# ------------------------------------------------------------------------------ checks
def validate(root, n_content=100, checksums=True, seed=0):
    root = Path(root)
    ds = BostonCVGL(root)
    meta, rng, rep = ds.meta, np.random.default_rng(seed), {}

    def check(name, ok, **info):
        rep[name] = dict(ok=bool(ok), **info)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(info, default=str)[:300]}")

    bad = [m for m, h in meta['manifests'].items() if sha256(root / 'manifests' / m) != h]
    if checksums:
        bad += [m['file'] for m in meta['mosaics'].values() if sha256(root / m['file']) != m['sha256']]
        src = [s for v in meta['source_checksums'].values() for s in v]
        bad += [s['file'] for s in src if sha256(root / s['file']) != s['sha256']]
    check('checksums', not bad, mismatched=bad, verified_sources=checksums)

    prof = []
    for y in ds.years:
        with rasterio.open(ds.mosaic_path(y)) as s:
            prof.append((s.crs.to_string(), tuple(s.transform)[:6], s.width, s.height))
    gt = meta['transform']['gdal_geotransform']
    want = (meta['crs'], (gt[1], gt[2], gt[0], gt[4], gt[5], gt[3]), meta['transform']['width'], meta['transform']['height'])
    check('grids', all(p == want for p in prof), years=ds.years, grid=want)

    t, g, tm = ds.tiles, ds.grid, ds.tile_m
    tpx = int(round(tm / g.gsd))
    ok = (t.tile_id.is_unique and np.allclose(t.left, g.left + t.col * tm) and np.allclose(t.top, g.top - t.row * tm)
          and np.allclose(t.right - t.left, tm) and np.allclose(t.top - t.bottom, tm)
          and np.allclose(t.center_e, (t.left + t.right) / 2) and (t.px_col0 == t.col * tpx).all()
          and (t.px_row0 == t.row * tpx).all() and (t.px_row1 - t.px_row0 == tpx).all())
    check('tiles', ok, n=len(t), grid=[int(t.row.max()) + 1, int(t.col.max()) + 1])

    o = ds.observations
    c = footprint_corners(o.easting, o.northing, o.heading_deg, o.footprint_w_m, o.footprint_h_m)
    cerr = max(float(np.abs(c[:, j] - o[[f'{k}_e', f'{k}_n']].to_numpy()).max()) for j, k in enumerate(('tl', 'tr', 'br', 'bl')))
    lon, lat = xy_to_lonlat(o.easting.values, o.northing.values, ds.crs)
    lerr = float(max(np.abs(lon - o.lon).max(), np.abs(lat - o.lat).max()))
    reg = {f['properties']['region_id']: (f['properties']['split'], shapely.geometry.shape(f['geometry']))
           for f in ds.splits()['features'] if f['properties']['kind'] == 'region'}
    in_reg = all(shapely.covers(reg[r][1], shapely.points(e, n)) and reg[r][0] == s
                 for r, s, e, n in zip(o.region_id, o.split, o.easting, o.northing))
    hd_ok = np.allclose(np.cos(np.radians(o.heading_deg)), o.heading_cos) and o.obs_id.is_unique
    check('observations', cerr < 1e-6 and lerr < 1e-9 and in_reg and hd_ok, n=len(o), corner_err_m=cerr,
          lonlat_err_deg=lerr, splits=o.split.value_counts().to_dict())

    im = ds.imagery
    n_expect = len(ds.years) * (len(t) + len(o))
    mat = im[im.materialized]
    missing = [p for p in mat.path if not (root / p).is_file()]
    samp = mat.sample(min(len(mat), 2000), random_state=seed)
    wrong = [p for p, w, h in zip(samp.path, samp.width_px, samp.height_px) if Image.open(root / p).size != (w, h)]
    obs_valid = im[im.entity_type == 'observation'].valid_fraction.min() if len(o) else 1.0
    on_disk = {p.relative_to(root).as_posix() for d in ('tiles', 'queries') for p in (root / d).rglob('*.png')}
    stale = sorted(on_disk - set(mat.path))
    check('imagery', len(im) == n_expect and not im.duplicated(['entity_type', 'entity_id', 'year']).any()
          and not missing and not wrong and not stale and obs_valid == 1.0, rows=len(im),
          materialized=int(len(mat)), missing=missing[:10], wrong_size=wrong[:10],
          unreferenced_files=len(stale), min_observation_valid_fraction=float(obs_valid))

    sy, cy = ds.benchmark('sameyear'), ds.benchmark('crossyear')
    geo = ['obs_id', 'split', 'block_row', 'block_col', 'p1_tile', 'p2_tile', 'p3_tile', 'p4_tile',
           'x_norm', 'y_norm', 'theta', 'x_cosa', 'y_sina']
    tl = t.set_index('tile_id')
    p = {k: tl.loc[sy[f'{k}_tile']] for k in ('p1', 'p2', 'p3', 'p4')}
    adj = ((p['p2'].left.values == p['p1'].right.values).all() and (p['p3'].top.values == p['p1'].bottom.values).all()
           and (p['p4'].left.values == p['p1'].right.values).all() and (p['p4'].top.values == p['p1'].bottom.values).all())
    ob = o.set_index('obs_id').loc[sy.obs_id]
    xn = (ob.easting.values - p['p1'].right.values) / (tm / 2)
    yn = (p['p1'].bottom.values - ob.northing.values) / (tm / 2)
    yrs = ((sy.reference_year == meta['benchmarks']['sameyear']['reference_year']).all()
           and (sy.query_year == meta['benchmarks']['sameyear']['query_year']).all()
           and (cy.reference_year == meta['benchmarks']['crossyear']['reference_year']).all()
           and (cy.query_year == meta['benchmarks']['crossyear']['query_year']).all())
    check('benchmarks', sy[geo].equals(cy[geo]) and adj and yrs and np.allclose(xn, sy.x_norm)
          and np.allclose(yn, sy.y_norm) and float(np.abs(sy[['x_norm', 'y_norm']]).max().max()) <= 1 + 1e-12,
          rows={'sameyear': len(sy), 'crossyear': len(cy)}, observations=len(o))

    cores, parts = {}, {}
    for f in ds.splits()['features']:
        if f['properties']['kind'] == 'core':
            cores.setdefault(f['properties']['split'], []).append(shapely.geometry.shape(f['geometry']))
    inside = True
    for s, grp in sy.groupby('split'):
        fp = ds.footprints(o.set_index('obs_id').loc[grp.obs_id].reset_index())
        bl = shapely.box(grp.block_left, grp.block_top - 2 * tm, grp.block_left + 2 * tm, grp.block_top)
        core = shapely.union_all(cores[s])
        inside &= bool(shapely.covered_by(fp, core).all() and shapely.covered_by(bl, core).all())
        parts[s] = shapely.union_all(np.concatenate([fp, bl]))
    dist = {f'{a}-{b}': round(parts[a].distance(parts[b]), 3) for a in parts for b in parts if a < b}
    W = meta['generation']['config']['partitions']['buffer_m']
    check('isolation', inside and all(d >= 2 * W - 1e-6 for d in dist.values()),
          min_distance_m=dist, guaranteed_m=2 * W)

    diffs = []
    for e, sub in mat.groupby('entity_type'):
        for r in sub.sample(min(len(sub), n_content), random_state=seed).itertuples():
            a, va = ds.image(e, r.entity_id, r.year)
            if e == 'tile':
                tt = ds.tile(r.entity_id)
                b, vb, _ = ds.window(r.year, tt.left, tt.bottom, tt.right, tt.top)
            else:
                oo = ds.observation(r.entity_id)
                b, vb = ds.crop(r.year, oo.easting, oo.northing, oo.heading_deg, oo.footprint_w_m, oo.footprint_h_m,
                                int(r.width_px), int(r.height_px))
            diffs.append(int(np.abs(a.astype(int) - b).max()) if np.array_equal(va, vb) else 999)
    check('content', not any(diffs), compared=len(diffs), max_abs_diff=max(diffs, default=0))
    return rep


# ------------------------------------------------------------------------------ alignment
def phase_shift(a, b):
    """Sub-pixel (dy, dx, peak) such that b ~ a moved by (dy, dx) pixels (down, right)."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    A, B = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    R = B * np.conj(A)
    r = np.fft.ifft2(R / (np.abs(R) + 1e-12)).real
    py, px = np.unravel_index(np.argmax(r), r.shape)

    def sub(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d

    dy = py + sub(r[(py - 1) % h, px], r[py, px], r[(py + 1) % h, px])
    dx = px + sub(r[py, (px - 1) % w], r[py, px], r[py, (px + 1) % w])
    return (dy - h if dy > h / 2 else dy), (dx - w if dx > w / 2 else dx), float(r[py, px])


def alignment(ds, pairs=None, step_m=512.0, patch_m=128.0):
    pairs = pairs or [(a, b) for i, a in enumerate(ds.years) for b in ds.years[i + 1:]]
    g = ds.grid
    rows = []
    for e in np.arange(g.left + step_m / 2, g.right, step_m):
        for n in np.arange(g.bottom + step_m / 2, g.top, step_m):
            img = {}
            for y in {y for p in pairs for y in p}:
                rgb, ok, _ = ds.window(y, e - patch_m / 2, n - patch_m / 2, e + patch_m / 2, n + patch_m / 2)
                img[y] = (rgb.astype(np.float64).mean(2), ok.all())
            for a, b in pairs:
                if not (img[a][1] and img[b][1]):
                    continue
                dy, dx, pk = phase_shift(img[a][0], img[b][0])
                rows.append(dict(pair=f'{a}->{b}', easting=e, northing=n, shift_e_m=dx * g.gsd,
                                 shift_n_m=-dy * g.gsd, peak=pk))
    df = pd.DataFrame(rows)
    summ = {}
    for pr, d in df.groupby('pair'):
        c = d[d.peak >= PEAK_MIN]
        mag = np.hypot(c.shift_e_m, c.shift_n_m)
        summ[pr] = dict(patches=len(d), confident=len(c), median_shift_e_m=round(float(c.shift_e_m.median()), 3),
                        median_shift_n_m=round(float(c.shift_n_m.median()), 3),
                        median_abs_m=round(float(mag.median()), 3), p90_abs_m=round(float(mag.quantile(0.9)), 3),
                        max_abs_m=round(float(mag.max()), 3), frac_within_1m=round(float((mag < 1).mean()), 3),
                        frac_within_2m=round(float((mag < 2).mean()), 3))
    return df, summ


# ------------------------------------------------------------------------------ figure
def figure(ds, out, obs_id=None, n_footprints=400, seed=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, PathPatch, Polygon, Rectangle
    from matplotlib.path import Path as MPath

    def poly_patch(poly, tf, **kw):
        """PathPatch of a shapely polygon including its holes."""
        poly = shapely.geometry.polygon.orient(poly, 1.0)
        verts, codes = [], []
        for ring in [poly.exterior, *poly.interiors]:
            xy = tf(np.asarray(ring.coords))
            verts += list(xy)
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
        return PathPatch(MPath(verts, codes), **kw)

    plt.rcParams.update({'font.size': 8, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.edgecolor': '#c9c8c2', 'axes.titlesize': 9})
    g, tm, km = ds.grid, ds.tile_m, 1000.0
    halo = [pe.Stroke(linewidth=3.2, foreground='white'), pe.Normal()]
    dark = [pe.Stroke(linewidth=2.6, foreground='black', alpha=0.7), pe.Normal()]
    sy, cy, o = ds.benchmark('sameyear'), ds.benchmark('crossyear'), ds.observations
    if obs_id is None:
        obs_id = sy.obs_id.iloc[len(sy) // 2]
    ob, rs, rc = ds.observation(obs_id), sy.set_index('obs_id').loc[obs_id], cy.set_index('obs_id').loc[obs_id]

    fig = plt.figure(figsize=(17, 6.9), layout='constrained')
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.3])
    ax = left.subplots()
    with rasterio.open(ds.mosaic_path(2021)) as s:
        n = 1536
        thumb = np.moveaxis(s.read(out_shape=(3, n, n), resampling=rasterio.enums.Resampling.average), 0, -1)
    X = lambda e: (np.asarray(e) - g.left) / km
    Y = lambda nn: (np.asarray(nn) - g.bottom) / km
    ax.imshow(thumb, extent=(0, (g.right - g.left) / km, 0, (g.top - g.bottom) / km))
    for f in ds.splits()['features']:
        pr, geom = f['properties'], shapely.geometry.shape(f['geometry'])
        to_km = lambda xy: np.column_stack([X(xy[:, 0]), Y(xy[:, 1])])
        for poly in getattr(geom, 'geoms', [geom]):
            if pr['kind'] == 'buffer':
                ax.add_patch(poly_patch(poly, to_km, facecolor=(0, 0, 0, 0.45), edgecolor='none'))
            elif pr['kind'] == 'region':
                ax.add_patch(poly_patch(poly, to_km, fill=False, edgecolor=SPLIT_COLOR[pr['split']], lw=1.8,
                                        path_effects=halo))
                cx, cy_ = poly.centroid.x, poly.centroid.y
                ax.text(X(cx), Y(cy_), f"{pr['split']}\n{pr['region_id']}", ha='center', va='center', fontsize=8,
                        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))
    pick = o.sample(min(n_footprints, len(o)), random_state=seed)
    for r in pick.itertuples():
        c = np.array([[getattr(r, f'{k}_e'), getattr(r, f'{k}_n')] for k in ('tl', 'tr', 'br', 'bl')])
        ax.add_patch(Polygon(np.column_stack([X(c[:, 0]), Y(c[:, 1])]), closed=True, fill=False,
                             edgecolor=SPLIT_COLOR[r.split], lw=0.6))
    zoom = 512.0
    ze, zn = ob.easting - zoom / 2, ob.northing - zoom / 2
    ax.add_patch(Rectangle((X(ze), Y(zn)), zoom / km, zoom / km, fill=False, edgecolor='white', lw=1.2, ls='--'))
    ax.set_xlabel(f'km east of study-area SW corner (EPSG:6491 E {g.left:.0f} m)')
    ax.set_ylabel(f'km north (N {g.bottom:.0f} m)')
    ax.set_title(f'a  Study area (2021, grid north up), partitions, {len(pick)} of {len(o)} query footprints', loc='left')
    ax.legend(handles=[Patch(fc='none', ec=SPLIT_COLOR[s], lw=1.8, label=f'{s} region') for s in SPLITS]
              + [Patch(fc=(0, 0, 0, 0.45), label=f"buffer ({ds.config['partitions']['buffer_m']} m)"),
                 Line2D([], [], color='white', ls='--', path_effects=dark, label='panel b extent')],
              loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=5, fontsize=7, frameon=False)

    axs = right.subplots(2, 4)
    # b: zoom with tile grid and footprints
    a = axs[0, 0]
    rgb, ok, (l, b_, r_, t_) = ds.window(2021, ze, zn, ze + zoom, zn + zoom)
    a.imshow(rgb[::2, ::2], extent=(l, r_, b_, t_))
    for v in np.arange(math.ceil((l - g.left) / tm) * tm + g.left, r_, tm):
        a.axvline(v, color='white', lw=0.4, alpha=0.7)
    for v in np.arange(math.ceil((b_ - g.bottom) / tm) * tm + g.bottom, t_, tm):
        a.axhline(v, color='white', lw=0.4, alpha=0.7)
    near = o[(o.easting.between(l, r_)) & (o.northing.between(b_, t_))]
    for r in near.itertuples():
        c = np.array([[getattr(r, f'{k}_e'), getattr(r, f'{k}_n')] for k in ('tl', 'tr', 'br', 'bl')])
        a.add_patch(Polygon(c, closed=True, fill=False, edgecolor=SPLIT_COLOR[r.split], lw=0.9, path_effects=halo))
        a.annotate('', xy=(r.easting + 24 * r.heading_cos, r.northing + 24 * r.heading_sin), xytext=(r.easting, r.northing),
                   arrowprops=dict(arrowstyle='->', color='white', lw=1, path_effects=dark))
    a.add_patch(Rectangle((rs.block_left, rs.block_top - 2 * tm), 2 * tm, 2 * tm, fill=False, ec='white', lw=1.2, ls='--',
                          path_effects=dark))
    a.set_xlim(l, r_), a.set_ylim(b_, t_), a.set_xticks([]), a.set_yticks([])
    a.set_title(f'b  {tm:g} m tiles, footprints, +x arrow', loc='left')
    # c: one observation in three years
    for k, y in enumerate(ds.years):
        q, _ = ds.crop(y, ob.easting, ob.northing, ob.heading_deg, ob.footprint_w_m, ob.footprint_h_m)
        axs[0, k + 1].imshow(q)
        axs[0, k + 1].set_title(('c  same pose, ' if k == 0 else '') + str(y), loc='left')

    def block_panel(a, row, year, title):
        ids = [[row.p1_tile, row.p2_tile], [row.p3_tile, row.p4_tile]]
        img, _ = ds.stitch(ids, year)
        a.imshow(img)
        px = lambda e, n: ((e - row.block_left) / g.gsd, (row.block_top - n) / g.gsd)
        c = np.array([px(ob[f'{k}_e'], ob[f'{k}_n']) for k in ('tl', 'tr', 'br', 'bl')])
        a.add_patch(Polygon(c, closed=True, fill=False, ec='white', lw=1.4, path_effects=dark))
        x0, y0 = px(ob.easting, ob.northing)
        x1, y1 = px(ob.easting + 24 * ob.heading_cos, ob.northing + 24 * ob.heading_sin)
        a.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color='white', lw=1.4, path_effects=dark))
        npx = img.shape[0] // 2
        a.axhline(npx, color='white', lw=0.6, ls=':'), a.axvline(npx, color='white', lw=0.6, ls=':')
        for lab, (u, v) in zip(('p1', 'p2', 'p3', 'p4'), ((0, 0), (1, 0), (0, 1), (1, 1))):
            a.text(u * npx + 8, v * npx + 24, lab, color='white', fontsize=8, path_effects=dark)
        a.set_title(title, loc='left')

    block_panel(axs[1, 0], rs, rs.reference_year, f'd  Boston-SY reference {rs.reference_year} (2 x 2)')
    axs[1, 1].imshow(ds.image('observation', obs_id, rs.query_year)[0])
    axs[1, 1].set_title(f'SY query {rs.query_year}', loc='left')
    block_panel(axs[1, 2], rc, rc.reference_year, f'e  Boston-CY reference {rc.reference_year} (2 x 2)')
    axs[1, 3].imshow(ds.image('observation', obs_id, rc.query_year)[0])
    axs[1, 3].set_title(f'CY query {rc.query_year}', loc='left')
    for a in axs.ravel()[1:]:
        a.set_xticks([]), a.set_yticks([])
    for a in (axs[0, 1], axs[0, 2], axs[0, 3], axs[1, 1], axs[1, 3]):
        h = a.get_images()[0].get_array().shape[0]
        a.annotate('', xy=(h / 2 + 40, h / 2), xytext=(h / 2, h / 2),
                   arrowprops=dict(arrowstyle='->', color='white', lw=1.4, path_effects=dark))
    right.suptitle(f'{obs_id}: E {ob.easting:.1f}, N {ob.northing:.1f}, heading {ob.heading_deg:.1f} deg CCW from grid east, '
                   f'x_norm {rs.x_norm:+.2f}, y_norm {rs.y_norm:+.2f} (split {ob.split})', fontsize=9, color=INK)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path('data/Boston_CVGL'))
    ap.add_argument('--content', type=int, default=100, help='PNGs per entity type compared with the mosaic')
    ap.add_argument('--no-checksums', action='store_true', help='skip SHA-256 of mosaics and source files')
    ap.add_argument('--no-alignment', action='store_true')
    ap.add_argument('--no-figure', action='store_true')
    ap.add_argument('--obs', help='observation shown in the figure')
    a = ap.parse_args()
    rep = dict(checks=validate(a.root, a.content, not a.no_checksums))
    diag = a.root / 'diagnostics'
    if not a.no_alignment:
        df, summ = alignment(BostonCVGL(a.root))
        diag.mkdir(exist_ok=True)
        df.to_csv(diag / 'alignment.csv', index=False)
        rep['alignment'] = summ
        for k, v in summ.items():
            print(f'  alignment {k}: {v}')
    if not a.no_figure:
        print(f'  figure: {figure(BostonCVGL(a.root), diag / "overview.png", a.obs)}')
    write_json(diag / 'validation.json', rep)
    failed = [k for k, v in rep['checks'].items() if not v['ok']]
    print('FAILED: ' + ', '.join(failed) if failed else 'all checks passed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
