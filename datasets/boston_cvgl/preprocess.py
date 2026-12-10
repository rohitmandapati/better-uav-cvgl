"""Build aligned 8-bit RGB mosaics, one GeoTIFF per year, on the shared EPSG:6491 grid.

Every year gets the same CRS, extent, affine transform, pixel size and pixel lattice (config.json
study_area and gsd_m). The mosaic is computed in chunks of chunk_px x chunk_px destination pixels,
in parallel worker processes. Only the source windows a chunk needs are decoded:

  1. The chunk bounds are projected into the source CRS (densified) and padded by 4 source pixels.
  2. The intersecting source rasters are read into one composite array on their common pixel lattice.
     All sources of one year must share CRS and lattice, as MassGIS tiles do. Where sources overlap,
     the first valid pixel in tile-name order wins.
  3. RGB bands are selected by colour interpretation (red/green/blue), or bands 1-3 if undefined.
     8-bit sources are used unchanged, which is the case for all three MassGIS years. Other integer
     types require --scale MAX, which maps v to round(v * 255 / MAX), clipped, identically for every
     tile of the year. No per-tile or per-image normalization is ever applied.
  4. The composite is warped by GDAL to the destination grid with `average` resampling (area-weighted,
     suited to 0.15 m -> 0.25 m). The validity mask (the GDAL dataset mask, i.e. nodata / alpha /
     internal masks, and the source extent) is warped with `min`. An output pixel is valid only if
     every source pixel contributing to it is valid. Invalid pixels are 0 in RGB and 0 in the mask.
     They are never filled.

Output: mosaics/<year>.tif (tiled, DEFLATE + horizontal predictor, lossless, GDAL internal mask,
average overviews), and mosaics/<year>.json (sources, grid, method, statistics, SHA-256). The source
rasters in raw/ are read in place and never modified.

  python -m datasets.boston_cvgl.preprocess --root data/Boston_CVGL [--years 2019 2021 2023] [--jobs 8]
"""
import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window

from .common import DEFAULT_ROOT, load_config, sha256, software_versions, write_json
from .download import raster_member
from .geometry import Grid

PAD_PX = 4
GDAL_ENV = dict(GDAL_NUM_THREADS='1', OPJ_NUM_THREADS='1', GDAL_TIFF_INTERNAL_MASK='YES',
                GDAL_CACHEMAX=512)


def dest_grid(cfg):
    sa, g = cfg['study_area'], cfg['gsd_m']
    w, h = (sa['right'] - sa['left']) / g, (sa['top'] - sa['bottom']) / g
    if abs(w - round(w)) > 1e-9 or abs(h - round(h)) > 1e-9:
        raise ValueError('study-area size must be a multiple of gsd_m')
    return Grid(float(sa['left']), float(sa['top']), float(g), int(round(w)), int(round(h)))


def load_sources(root, year):
    """Source rasters of one year with GDAL paths; checks the shared CRS and pixel lattice."""
    path = Path(root) / 'raw' / str(year) / 'sources.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run download.py (or --register-local) first')
    df = pd.read_csv(path, keep_default_na=False).sort_values('tile').reset_index(drop=True)
    df['gdal_path'] = [raster_member(Path(root) / f)[0] for f in df.file]
    if df.crs.nunique() != 1 or df.res_x.nunique() != 1 or (df.res_x != df.res_y).any():
        raise ValueError(f'{year}: sources must share one CRS and one square pixel size; '
                         'pre-warp them to a common grid (e.g. gdalwarp -tap)')
    res, x0, y0 = df.res_x[0], df.left[0], df.top[0]
    off = np.concatenate([(df.left - x0) / res, (y0 - df.top) / res])
    if np.abs(off - np.round(off)).max() > 1e-6:
        raise ValueError(f'{year}: sources are not on a common pixel lattice')
    return df


def rgb_indexes(src):
    ci = list(src.colorinterp)
    want = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
    return [ci.index(c) + 1 for c in want] if all(c in ci for c in want) else [1, 2, 3]


def to_uint8(a, scale):
    if a.dtype == np.uint8:
        return a
    if scale is None:
        raise ValueError(f'source dtype {a.dtype}: pass --scale MAX for an explicit 8-bit conversion')
    return np.clip(np.rint(a.astype(np.float64) * (255.0 / scale)), 0, 255).astype(np.uint8)


def chunk_task(args):
    """Warp one destination chunk. Returns (row0, col0, rgb [3, h, w], mask [h, w] uint8 0/255)."""
    grid, crs, src_crs, sources, (row0, col0, h, w), resampling, scale = args
    sub = grid.subgrid(row0, col0, h, w)
    res, x0, y0 = sources[0]['res_x'], sources[0]['left'], sources[0]['top']
    l, b, r, t = transform_bounds(crs, src_crs, *sub.bounds, densify_pts=21)
    c0, c1 = math.floor((l - x0) / res) - PAD_PX, math.ceil((r - x0) / res) + PAD_PX
    r0, r1 = math.floor((y0 - t) / res) - PAD_PX, math.ceil((y0 - b) / res) + PAD_PX
    comp = np.zeros((3, r1 - r0, c1 - c0), np.uint8)
    valid = np.zeros((r1 - r0, c1 - c0), bool)
    with rasterio.Env(**GDAL_ENV):
        for s in sources:
            so_c, so_r = round((s['left'] - x0) / res), round((y0 - s['top']) / res)
            ic0, ic1 = max(c0, so_c), min(c1, so_c + s['width'])
            ir0, ir1 = max(r0, so_r), min(r1, so_r + s['height'])
            if ic0 >= ic1 or ir0 >= ir1:
                continue
            win = Window(ic0 - so_c, ir0 - so_r, ic1 - ic0, ir1 - ir0)
            with rasterio.open(s['gdal_path']) as src:
                idx = rgb_indexes(src)
                data = to_uint8(src.read(idx, window=win), scale)
                ok = (src.read_masks(idx, window=win) > 0).all(0)
            sl = (slice(ir0 - r0, ir1 - r0), slice(ic0 - c0, ic1 - c0))
            take = ok & ~valid[sl]
            comp[(slice(None),) + sl][:, take] = data[:, take]
            valid[sl] |= take
        rgb = np.zeros((3, h, w), np.uint8)
        mask = np.zeros((h, w), np.uint8)
        if valid.any():
            src_tf = Affine(res, 0, x0 + c0 * res, 0, -res, y0 - r0 * res)
            dst_tf = Affine(grid.gsd, 0, sub.left, 0, -grid.gsd, sub.top)
            kw = dict(src_transform=src_tf, src_crs=src_crs, dst_transform=dst_tf, dst_crs=crs)
            reproject(comp, rgb, resampling=Resampling[resampling], **kw)
            reproject(valid.astype(np.uint8) * 255, mask, resampling=Resampling.min, **kw)
            mask = np.where(mask == 255, 255, 0).astype(np.uint8)
            rgb[:, mask == 0] = 0
    return row0, col0, rgb, mask


def build_mosaic(root, cfg, year, jobs=8, scale=None):
    root = Path(root)
    t0 = time.time()
    grid, crs = dest_grid(cfg), cfg['crs']
    src_df = load_sources(root, year)
    src_crs = src_df.crs[0]
    sources = src_df.to_dict('records')
    mc = cfg['mosaic']
    n = mc['chunk_px']
    chunks = [(r, c, min(n, grid.height - r), min(n, grid.width - c))
              for r in range(0, grid.height, n) for c in range(0, grid.width, n)]
    out = root / 'mosaics' / f'{year}.tif'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    profile = dict(driver='GTiff', dtype='uint8', count=3, width=grid.width, height=grid.height,
                   crs=crs, transform=Affine(grid.gsd, 0, grid.left, 0, -grid.gsd, grid.top),
                   tiled=True, blockxsize=mc['block_px'], blockysize=mc['block_px'],
                   compress='deflate', predictor=2, zlevel=6, photometric='RGB', interleave='pixel',
                   BIGTIFF='IF_SAFER', NUM_THREADS='4')
    n_valid, sums, sq = 0, np.zeros(3), np.zeros(3)
    with rasterio.Env(**GDAL_ENV), rasterio.open(tmp, 'w', **profile) as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
        args = [(grid, crs, src_crs, sources, ch, mc['resampling'], scale) for ch in chunks]
        with ProcessPoolExecutor(jobs) as pool:
            for k, (r, c, rgb, mask) in enumerate(pool.map(chunk_task, args)):
                win = Window(c, r, rgb.shape[2], rgb.shape[1])
                dst.write(rgb, window=win)
                dst.write_mask(mask, window=win)
                v = mask > 0
                n_valid += int(v.sum())
                px = rgb[:, v].astype(np.float64)
                sums += px.sum(1)
                sq += (px ** 2).sum(1)
                print(f'\r  {year}: chunk {k + 1}/{len(chunks)}', end='', flush=True)
        print()
    with rasterio.Env(**GDAL_ENV), rasterio.open(tmp, 'r+') as dst:
        dst.build_overviews(mc['overviews'], Resampling.average)
        dst.update_tags(ns='rio_overview', resampling='average')
        dst.update_tags(YEAR=str(year), DATASET=cfg['name'])
    tmp.replace(out)
    mean = sums / max(n_valid, 1)
    info = dict(year=year, file=out.relative_to(root).as_posix(), sha256=sha256(out),
                crs=crs, transform=list(grid.transform), width=grid.width, height=grid.height,
                gsd_m=grid.gsd, bounds=list(grid.bounds),
                valid_fraction=n_valid / (grid.width * grid.height),
                rgb_mean=mean.round(3).tolist(),
                rgb_std=np.sqrt(sq / max(n_valid, 1) - mean ** 2).round(3).tolist(),
                method=dict(resampling=mc['resampling'], mask_resampling='min',
                            bit_depth=('8-bit sources used unchanged' if scale is None
                                       else f'round(v * 255 / {scale}), clipped'),
                            band_selection='colour interpretation red/green/blue (else bands 1-3)',
                            overlap_rule='first valid pixel in tile-name order',
                            pad_source_px=PAD_PX, chunk_px=n),
                source_crs=src_crs, source_res_m=float(src_df.res_x[0]),
                sources=src_df[['tile', 'file', 'sha256']].to_dict('records'),
                seconds=round(time.time() - t0, 1), software=software_versions())
    write_json(out.with_suffix('.json'), info)
    print(f'  {year}: {out} valid {info["valid_fraction"]:.4f} in {info["seconds"]} s')
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--years', type=int, nargs='+')
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--scale', type=float, help='MAX for non-8-bit sources (v * 255 / MAX)')
    a = ap.parse_args()
    cfg = load_config(a.config)
    for y in a.years or cfg['years']:
        build_mosaic(a.root, cfg, y, a.jobs, a.scale)


if __name__ == '__main__':
    main()
