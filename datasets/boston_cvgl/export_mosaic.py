"""Export mosaics as uncompressed .npy arrays for memory-mapped window reads without rasterio.

The model environment (.venv) has PyTorch but no rasterio, and compressed GeoTIFF windows are slow to
read at random. An exported mosaic is opened with np.load(path, mmap_mode='r'): only the touched pages
are read, and all DataLoader workers share them through the OS page cache.

    .venv-boston/bin/python -m datasets.boston_cvgl.export_mosaic --years 2019 2021

Writes <out>/<year>.npy (uint8 [H, W, 3], lossless, 1.8 GB per year) and <out>/<year>.json (mosaic
SHA-256 from metadata.json, valid pixel count). The dataset directory itself is not modified. A year
whose sidecar already matches the mosaic is skipped.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import DEFAULT_ROOT, write_json
from .reader import BostonCVGL

DEFAULT_OUT = Path('data/Boston_CVGL_npy')
STRIP = 1024                                      # rows per read; a multiple of the 512 px GeoTIFF blocks


def export(root, year, out):
    ds = BostonCVGL(root)
    g, dst, side = ds.grid, Path(out) / f'{year}.npy', Path(out) / f'{year}.json'
    want = dict(year=year, mosaic_sha256=ds.meta['mosaics'][str(year)]['sha256'], shape=[g.height, g.width, 3])
    if dst.exists() and side.exists():
        have = json.loads(side.read_text())
        if all(have.get(k) == v for k, v in want.items()):
            print(f'{dst}: up to date')
            return
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.partial.npy')
    a = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=(g.height, g.width, 3))
    valid = 0
    for r0 in range(0, g.height, STRIP):
        r1 = min(r0 + STRIP, g.height)
        (left, top), (right, bottom) = g.colrow_to_xy(0, r0), g.colrow_to_xy(g.width, r1)
        rgb, ok, _ = ds.window(year, float(left), float(bottom), float(right), float(top))
        a[r0:r1] = rgb
        valid += int(ok.sum())
    a.flush()
    del a
    tmp.replace(dst)
    write_json(side, dict(want, valid_pixels=valid, valid_fraction=valid / (g.height * g.width)))
    print(f'{dst}: valid fraction {valid / (g.height * g.width):.6f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--years', type=int, nargs='+', default=[2019, 2021], help='reference years of the benchmarks')
    a = ap.parse_args()
    for y in a.years:
        export(a.root, y, a.out)


if __name__ == '__main__':
    main()
