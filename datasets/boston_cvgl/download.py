"""Download the MassGIS orthophoto tiles that intersect the study area, or register local copies.

MassGIS distributes each statewide survey as 1500 m x 1500 m JPEG 2000 tiles (8-bit RGB + NIR,
15 cm, NAD83(2011) / UTM zone 18N or 19N), one zip per tile, on a public S3 bucket. Tiles lie on a
global 1500 m UTM grid. Each is named by the U.S. National Grid coordinates of its south-west corner,
e.g. 19TCG270890 = zone 19, band T, 100 km square CG, E +27.0 km, N +89.0 km. This module computes the
names of the tiles that intersect the study area (plus a margin) and downloads only those.

Downloads go to <name>.zip.part and are renamed only after the size matches the server's
Content-Length and every zip member passes its CRC check. Interrupted downloads resume with HTTP Range
requests. Existing verified files are skipped. The original zips are kept unmodified, and the
rasters are read in place through GDAL's /vsizip/.

Outputs, per year: raw/<year>/<tile>.zip, raw/<year>/sources.csv (URL, SHA-256, raster header) and
raw/<year>/urls.txt (for manual download with `wget -i`). raw/provenance.json holds the use
limitation and credit text copied from the tiles' own metadata.

  python -m datasets.boston_cvgl.download --root data/Boston_CVGL                    # all years
  python -m datasets.boston_cvgl.download --root data/Boston_CVGL --dry-run          # URLs only
  python -m datasets.boston_cvgl.download --root data/Boston_CVGL --register-local   # files placed by hand
"""
import argparse
import html
import math
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import rasterio
import requests

from .common import DEFAULT_ROOT, load_config, sha256, write_json
from .geometry import transformer, xy_to_lonlat

COLS = ('ABCDEFGH', 'JKLMNPQR', 'STUVWXYZ')     # USNG 100 km column letters, by zone % 3
ROWS = 'ABCDEFGHJKLMNPQRSTUV'                   # USNG 100 km row letters (cycle of 20)
BANDS = 'CDEFGHJKLMNPQRSTUVWX'                  # latitude bands from 80 S, 8 degrees each
UTM_EPSG = {18: 6347, 19: 6348}                 # NAD83(2011) / UTM zone 18N, 19N
RASTER_EXT = ('.jp2', '.tif', '.tiff')
USER_AGENT = 'Boston-CVGL-downloader/1.0 (python-requests)'


# ------------------------------------------------------------------------------ tile selection
def usng_name(zone, band, e, n):
    """USNG name of the 1500 m MassGIS tile whose south-west corner is UTM (e, n)."""
    col = COLS[(zone - 1) % 3][int(e // 100_000) - 1]
    row = ROWS[(int(n // 100_000) + (5 if zone % 2 == 0 else 0)) % 20]
    return f'{zone}{band}{col}{row}{int(e % 100_000) // 100:03d}{int(n % 100_000) // 100:03d}'


def source_tiles(cfg):
    """Source tiles (name, UTM bounds) intersecting the study area plus margin."""
    sa, src = cfg['study_area'], cfg['source']
    m, size = src['margin_m'], src['tile_m']
    lons, lats = xy_to_lonlat([sa['left'] - m, sa['right'] + m], [sa['bottom'] - m, sa['top'] + m])
    zones = {int((lon + 180) // 6) + 1 for lon in lons}
    if len(zones) != 1:
        raise ValueError(f'study area crosses UTM zones {sorted(zones)}; split it or extend source_tiles()')
    zone = zones.pop()
    band = BANDS[int((sum(lats) / 2 + 80) // 8)]
    epsg = UTM_EPSG[zone]
    l, b, r, t = transformer(cfg['crs'], f'EPSG:{epsg}').transform_bounds(
        sa['left'] - m, sa['bottom'] - m, sa['right'] + m, sa['top'] + m, densify_pts=64)
    out = []
    for n in range(math.floor(b / size) * size, math.ceil(t / size) * size, size):
        for e in range(math.floor(l / size) * size, math.ceil(r / size) * size, size):
            out.append(dict(tile=usng_name(zone, band, e, n), utm_epsg=epsg,
                            utm_left=e, utm_bottom=n, utm_right=e + size, utm_top=n + size))
    return out


# ------------------------------------------------------------------------------ files
def raster_member(path):
    """GDAL path of the raster in a zip (or the file itself) and the member name."""
    path = Path(path).resolve()
    if path.suffix.lower() != '.zip':
        return str(path), ''
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(RASTER_EXT)]
    if len(names) != 1:
        raise ValueError(f'{path}: expected one raster member, found {names}')
    return f'/vsizip/{path}/{names[0]}', names[0]


def zip_ok(path):
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def describe(path):
    """Raster header fields recorded in sources.csv."""
    gdal_path, member = raster_member(path)
    with rasterio.open(gdal_path) as s:
        epsg = s.crs.to_epsg() if s.crs else None
        return dict(member=member, crs=f'EPSG:{epsg}' if epsg else (s.crs.to_wkt() if s.crs else ''),
                    left=s.bounds.left, bottom=s.bounds.bottom, right=s.bounds.right, top=s.bounds.top,
                    res_x=s.res[0], res_y=s.res[1], width=s.width, height=s.height, count=s.count,
                    dtype=s.dtypes[0], nodata=s.nodata,
                    bands='/'.join(c.name for c in s.colorinterp))


def xml_provenance(path):
    """Title, credit, use limitation etc. from the ArcGIS metadata XML shipped in a tile zip."""
    if Path(path).suffix.lower() != '.zip':
        return {}
    with zipfile.ZipFile(path) as z:
        xml = [n for n in z.namelist() if n.lower().endswith('.xml') and not n.endswith('.aux.xml')]
        if not xml:
            return {}
        text = z.read(xml[0]).decode('utf-8', 'replace')
    clean = lambda s: re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', html.unescape(s))).strip()
    out = {}
    for key, tag in [('title', 'resTitle'), ('credit', 'idCredit'), ('use_limitation', 'useLimit'),
                     ('abstract', 'idAbs'), ('publication_date', 'pubDate')]:
        m = re.search(rf'<{tag}[^>]*>(.*?)</{tag}>', text, flags=re.S)
        if m:
            out[key] = clean(m.group(1))
    return out


def fetch(session, url, dest, retries=4):
    """Download url to dest atomically. Returns 'exists', 'downloaded' or 'missing' (HTTP 404)."""
    head = session.head(url, timeout=60, allow_redirects=True)
    if head.status_code == 404:
        return 'missing'
    head.raise_for_status()
    size = int(head.headers['Content-Length'])
    if dest.exists() and dest.stat().st_size == size and zip_ok(dest):
        return 'exists'
    part = dest.with_name(dest.name + '.part')
    error = None
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:                         # complete but failed verification, or oversized
            part.unlink()
            have = 0
        try:
            with session.get(url, headers={'Range': f'bytes={have}-'} if have else {},
                             stream=True, timeout=60) as r:
                r.raise_for_status()
                if have and r.status_code != 206:          # range ignored: restart
                    have = 0
                with open(part, 'ab' if have else 'wb') as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if part.stat().st_size == size and zip_ok(part):
                part.replace(dest)
                return 'downloaded'
        except requests.RequestException as e:
            error = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f'{url}: download failed after {retries} attempts ({error})')


# ------------------------------------------------------------------------------ main steps
def write_sources(root, year, rows):
    df = pd.DataFrame(rows).sort_values('tile').reset_index(drop=True)
    df.to_csv(root / 'raw' / str(year) / 'sources.csv', index=False)
    return df


def register(root, year, path, url, origin):
    path = Path(path)
    return dict(year=year, tile=path.name.split('.')[0], url=url,
                file=path.resolve().relative_to(Path(root).resolve()).as_posix(),
                size_bytes=path.stat().st_size,
                sha256=sha256(path), origin=origin,
                registered_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), **describe(path))


def download(root, cfg, years, jobs=4, dry_run=False):
    root = Path(root)
    tiles = source_tiles(cfg)
    base = cfg['source']['base_url']
    jobs_list = []
    for y in years:
        d = root / 'raw' / str(y)
        d.mkdir(parents=True, exist_ok=True)
        urls = [f"{base}{cfg['source']['prefixes'][str(y)]}{t['tile']}.zip" for t in tiles]
        (d / 'urls.txt').write_text('\n'.join(urls) + '\n')
        jobs_list += [(y, t, u, d / f"{t['tile']}.zip") for t, u in zip(tiles, urls)]
    print(f'{len(tiles)} source tiles per year intersect the study area (+{cfg["source"]["margin_m"]} m)')
    if dry_run:
        print('\n'.join(u for _, _, u, _ in jobs_list))
        return None

    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as pool:
        status = list(pool.map(lambda j: fetch(session, j[2], j[3]), jobs_list))
    print(f'download: {pd.Series(status).value_counts().to_dict()} in {time.time() - t0:.0f} s')

    prov = {}
    for y in years:
        rows = [register(root, y, dest, url, 'massgis-s3')
                for (yy, _, url, dest), st in zip(jobs_list, status) if yy == y and st != 'missing']
        missing = [t['tile'] for (yy, t, _, _), st in zip(jobs_list, status) if yy == y and st == 'missing']
        write_sources(root, y, rows)
        prov[str(y)] = dict(page=cfg['source']['pages'][str(y)],
                            bucket_prefix=base + cfg['source']['prefixes'][str(y)],
                            n_tiles=len(rows), missing_tiles=missing,
                            **(xml_provenance(root / rows[0]['file']) if rows else {}))
    write_json(root / 'raw' / 'provenance.json', dict(provider=cfg['source']['provider'], years=prov))
    return prov


def register_local(root, cfg, years):
    """Record rasters placed by hand in raw/<year>/ (zips as distributed, or .jp2/.tif files)."""
    root = Path(root)
    prov = {}
    for y in years:
        d = root / 'raw' / str(y)
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in ('.zip',) + RASTER_EXT)
        if not files:
            raise FileNotFoundError(f'no .zip/.jp2/.tif files in {d}')
        rows = [register(root, y, p, '', 'local') for p in files]
        write_sources(root, y, rows)
        prov[str(y)] = dict(page=cfg['source']['pages'].get(str(y), ''), n_tiles=len(rows),
                            missing_tiles=[], **xml_provenance(files[0]))
        print(f'{y}: registered {len(rows)} local rasters')
    write_json(root / 'raw' / 'provenance.json', dict(provider=cfg['source']['provider'], years=prov))
    return prov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--years', type=int, nargs='+')
    ap.add_argument('--jobs', type=int, default=4, help='parallel downloads')
    ap.add_argument('--dry-run', action='store_true', help='write urls.txt and print URLs only')
    ap.add_argument('--register-local', action='store_true', help='use rasters already in raw/<year>/')
    a = ap.parse_args()
    cfg = load_config(a.config)
    years = a.years or cfg['years']
    if a.register_local:
        register_local(a.root, cfg, years)
    else:
        download(a.root, cfg, years, a.jobs, a.dry_run)


if __name__ == '__main__':
    main()
