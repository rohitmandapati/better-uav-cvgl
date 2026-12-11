"""Reader for Boston-CVGL. Returns NumPy arrays, pandas tables and shapely geometry only.

    from datasets.boston_cvgl import BostonCVGL
    ds = BostonCVGL('data/Boston_CVGL')
    o = ds.observation('o000123')                              # pandas Series (pose, footprint, split)
    q, ok = ds.image('observation', 'o000123', 2023)           # uint8 [256, 256, 3], bool [256, 256]
    q19, ok = ds.crop(2019, o.easting, o.northing, o.heading_deg)    # any year, pose, size, resolution
    rgb, ok, bounds = ds.window(2021, left, bottom, right, top)       # axis-aligned raster window
    ids = ds.neighborhood(o.easting, o.northing, 3, 3)          # 3 x 3 tile IDs around the position
    blk, ok = ds.stitch(ids, 2021)                              # the 3 x 3 tiles as one image
    sy = ds.benchmark('sameyear')                               # Boston-SY manifest

Validity: every image comes with a boolean mask. Pixels outside the study area, or without valid
source imagery in that year, are False and 0 in RGB. Requests that fall partly or wholly outside the
data return masks that are partly or wholly False; they do not raise. Malformed requests raise
ValueError (unknown year, non-positive size, unknown ID).

A reader holds open rasterio datasets: create one reader per worker process.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from PIL import Image
from rasterio.windows import Window

from .geometry import (Grid, footprint_corners, footprint_polygon, lonlat_to_xy, overlap_ratio,
                       rotated_crop, xy_to_lonlat)

__all__ = ['BostonCVGL', 'footprint_polygon', 'overlap_ratio']


class BostonCVGL:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text())
        self.config = self.meta['generation']['config']
        self.crs = self.meta['crs']
        t = self.meta['transform']
        gt = t['gdal_geotransform']
        self.grid = Grid(gt[0], gt[3], t['gsd_m'], t['width'], t['height'])
        self.years = list(self.meta['years'])
        self.tile_m = self.config['tiles']['size_m']
        self.tile_px = self.config['tiles']['size_px']
        self._tables, self._src, self._cache = {}, {}, {}

    # -------------------------------------------------------------------------- tables
    def table(self, name):
        """A manifest (tiles, observations, imagery, sameyear, crossyear) as a DataFrame."""
        if name not in self._tables:
            self._tables[name] = pd.read_csv(self.root / 'manifests' / f'{name}.csv',
                                             float_precision='round_trip', keep_default_na=False)
        return self._tables[name]

    @property
    def tiles(self):
        return self.table('tiles')

    @property
    def observations(self):
        return self.table('observations')

    @property
    def imagery(self):
        return self.table('imagery')

    def benchmark(self, name):
        if name not in ('sameyear', 'crossyear'):
            raise ValueError(f'unknown benchmark {name!r}')
        return self.table(name)

    def splits(self, lonlat=False):
        """Partition polygons as GeoJSON (projected EPSG:6491, or RFC 7946 lon/lat)."""
        f = 'splits_lonlat.geojson' if lonlat else 'splits.geojson'
        return json.loads((self.root / 'manifests' / f).read_text())

    def _row(self, name, key, value):
        t = self.table(name)
        if name not in self._cache:
            self._cache[name] = pd.Index(t[key])
        i = self._cache[name].get_indexer([value])[0]
        if i < 0:
            raise ValueError(f'unknown {key} {value!r}')
        return t.iloc[i]

    def tile(self, tile_id):
        return self._row('tiles', 'tile_id', tile_id)

    def observation(self, obs_id):
        return self._row('observations', 'obs_id', obs_id)

    # -------------------------------------------------------------------------- coordinates
    def to_lonlat(self, x, y):
        return xy_to_lonlat(x, y, self.crs)

    def from_lonlat(self, lon, lat):
        return lonlat_to_xy(lon, lat, self.crs)

    def to_pixel(self, x, y):
        """Projected (E, N) -> mosaic pixel-edge coordinates (col, row); pixel centres at +0.5."""
        return self.grid.xy_to_colrow(x, y)

    def from_pixel(self, col, row):
        return self.grid.colrow_to_xy(col, row)

    # -------------------------------------------------------------------------- raster access
    def mosaic_path(self, year):
        if year not in self.years:
            raise ValueError(f'year {year} not in {self.years}')
        return self.root / 'mosaics' / f'{year}.tif'

    def _read(self, year, r0, c0, r1, c1):
        if year not in self._src:
            self._src[year] = rasterio.open(self.mosaic_path(year))
        s, win = self._src[year], Window(c0, r0, c1 - c0, r1 - r0)
        rgb = np.moveaxis(s.read(window=win, boundless=True, fill_value=0), 0, -1)
        ok = s.read_masks(1, window=win, boundless=True) > 0
        rgb[~ok] = 0
        return np.ascontiguousarray(rgb), ok

    def window(self, year, left, bottom, right, top):
        """Axis-aligned window at mosaic resolution, snapped outward to whole pixels.
        Returns (rgb [H, W, 3] uint8, valid [H, W] bool, (left, bottom, right, top) actually read)."""
        if not (right > left and top > bottom):
            raise ValueError('empty bounds')
        r0, c0, r1, c1 = self.grid.window(left, bottom, right, top)
        rgb, ok = self._read(year, r0, c0, r1, c1)
        (l, t), (r, b) = self.grid.colrow_to_xy(c0, r0), self.grid.colrow_to_xy(c1, r1)
        return rgb, ok, (float(l), float(b), float(r), float(t))

    def crop(self, year, x, y, heading_deg=0.0, width_m=None, height_m=None, out_w=None, out_h=None,
             supersample=None):
        """Rotated crop with any centre (E, N), heading, ground size and output size (bilinear).
        Defaults: the benchmark observation geometry (64 x 64 m, 256 x 256 px)."""
        fw, fh = self.config['observations']['footprint_m']
        pw, ph = self.config['observations']['size_px']
        width_m, height_m = width_m or fw, height_m or fh
        out_w, out_h = out_w or pw, out_h or ph
        if min(width_m, height_m, out_w, out_h) <= 0:
            raise ValueError('sizes must be positive')
        if supersample is None:
            supersample = max(1, round(width_m / out_w / self.grid.gsd))
        m = math.hypot(width_m, height_m) / 2 + 2 * self.grid.gsd
        r0, c0, r1, c1 = self.grid.window(x - m, y - m, x + m, y + m)
        img, ok = self._read(year, r0, c0, r1, c1)
        return rotated_crop(img, ok, self.grid.subgrid(r0, c0, r1 - r0, c1 - c0), x, y, heading_deg,
                            width_m, height_m, out_w, out_h, supersample)

    def image(self, entity_type, entity_id, year):
        """Image of a tile or observation: the PNG if materialized, else regenerated from the mosaic
        with the same procedure. Returns (rgb uint8 [H, W, 3], valid bool [H, W])."""
        im = self.imagery
        if 'imagery' not in self._cache:
            self._cache['imagery'] = pd.MultiIndex.from_arrays([im.entity_type, im.entity_id, im.year])
        i = self._cache['imagery'].get_indexer([(entity_type, entity_id, year)])[0]
        if i < 0:
            raise ValueError(f'no imagery row for {(entity_type, entity_id, year)}')
        path = im.path.iloc[i]
        if path:
            a = np.asarray(Image.open(self.root / path))
            if a.shape[2] == 4:
                return np.ascontiguousarray(a[..., :3]), a[..., 3] > 0
            return a, np.ones(a.shape[:2], bool)
        if entity_type == 'tile':
            t = self.tile(entity_id)
            if self.tile_px * self.grid.gsd == self.tile_m:
                rgb, ok, _ = self.window(year, t.left, t.bottom, t.right, t.top)
                return rgb, ok
            return self.crop(year, t.center_e, t.center_n, 0.0, self.tile_m, self.tile_m,
                             self.tile_px, self.tile_px)
        o = self.observation(entity_id)
        return self.crop(year, o.easting, o.northing, o.heading_deg, o.footprint_w_m, o.footprint_h_m,
                         int(im.width_px.iloc[i]), int(im.height_px.iloc[i]))

    # -------------------------------------------------------------------------- geometry queries
    def footprint(self, obs_id):
        o = self.observation(obs_id)
        return shapely.Polygon([(o[f'{c}_e'], o[f'{c}_n']) for c in ('tl', 'tr', 'br', 'bl')])

    def footprints(self, obs=None):
        """Footprint polygons (array) for a DataFrame of observations (default: all)."""
        o = self.observations if obs is None else obs
        c = footprint_corners(o.easting.values, o.northing.values, o.heading_deg.values,
                              o.footprint_w_m.values, o.footprint_h_m.values)
        return shapely.polygons(c)

    def tile_boxes(self):
        t = self.tiles
        return shapely.box(t.left.values, t.bottom.values, t.right.values, t.top.values)

    def tiles_in(self, geom, predicate='intersects'):
        """IDs of tiles whose square satisfies `predicate` (intersects / within / covered_by) w.r.t. geom."""
        hit = getattr(shapely, predicate)(self.tile_boxes(), geom)
        return self.tiles.tile_id[hit].tolist()

    def select(self, geom, predicate='within'):
        """IDs of observations whose footprint satisfies `predicate` w.r.t. geom (e.g. a custom split)."""
        hit = getattr(shapely, predicate)(self.footprints(), geom)
        return self.observations.obs_id[hit].tolist()

    def neighborhood(self, x, y, n_cols=2, n_rows=2):
        """[n_rows, n_cols] tile IDs (north-up, row-major) centred on (x, y): on the nearest tile vertex
        for an even size, on the containing tile for an odd size. None marks tiles outside the grid.
        neighborhood(x, y, 2, 2) is the Bearing-UAV nominal block (p1 p2 / p3 p4)."""
        g, tm = self.grid, self.tile_m
        fc, fr = (x - g.left) / tm, (g.top - y) / tm
        c0 = int(round(fc)) - n_cols // 2 if n_cols % 2 == 0 else int(math.floor(fc)) - n_cols // 2
        r0 = int(round(fr)) - n_rows // 2 if n_rows % 2 == 0 else int(math.floor(fr)) - n_rows // 2
        if 'rc' not in self._cache:
            t = self.tiles
            self._cache['rc'] = dict(zip(zip(t.row, t.col), t.tile_id))
        rc = self._cache['rc']
        return np.array([[rc.get((r, c)) for c in range(c0, c0 + n_cols)] for r in range(r0, r0 + n_rows)],
                        dtype=object)

    def stitch(self, tile_ids, year):
        """Stitch a contiguous [rows, cols] grid of tile IDs, as returned by neighborhood(), into one
        image read from the mosaic. None entries (outside the tile grid) and pixels without data are
        invalid. Returns (rgb, valid)."""
        if self.tile_px * self.grid.gsd != self.tile_m:
            raise NotImplementedError('stitch() needs tiles at mosaic resolution')
        ids = np.asarray(tile_ids, dtype=object)
        known = [(r, c, self.tile(i)) for (r, c), i in np.ndenumerate(ids) if i is not None]
        if not known:
            raise ValueError('no tiles')
        r, c, t = known[0]
        left, top = t.left - c * self.tile_m, t.top + r * self.tile_m
        rows, cols = ids.shape
        for r, c, t in known:
            if not (np.isclose(t.left, left + c * self.tile_m) and np.isclose(t.top, top - r * self.tile_m)):
                raise ValueError('tile_ids are not a contiguous grid')
        rgb, ok, _ = self.window(year, left, top - rows * self.tile_m, left + cols * self.tile_m, top)
        return rgb, ok
