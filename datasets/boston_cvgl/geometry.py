"""Geometric primitives for Boston-CVGL. NumPy, pyproj and shapely only.

Conventions (also recorded in metadata.json)
  Projected CRS   EPSG:6491, NAD83(2011) / Massachusetts Mainland, metres. x = easting E, y = northing N.
  Raster grid     north-up, square pixels of `gsd` metres:  E = left + gsd * col,  N = top - gsd * row,
                  where (col, row) are continuous pixel-EDGE coordinates. Pixel [r, c] covers
                  col in [c, c + 1) and row in [r, r + 1); its centre is (c + 0.5, r + 0.5). This is the
                  GDAL / rasterio convention. Image arrays are [row, col], with x to the right and y down.
  Heading theta   degrees, counter-clockwise in the y-up map frame, from grid east to the query image's
                  +x (right) axis. In (E, N), image right = (cos t, sin t) and image down = (sin t, -cos t).
                  theta = 0 gives a north-up image, identical to a reference-tile crop. theta = 90 points
                  image right at grid north: the map appears rotated 90 degrees clockwise. This is the
                  Bearing-UAV convention (naver/runners/visnav.py, crop_target_patch).
  Footprint       the corners are the OUTER corners of the query image, in the order top-left,
                  top-right, bottom-right, bottom-left (image orientation).
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyproj
import shapely

CRS = 'EPSG:6491'
LONLAT = 'EPSG:4326'
_SNAP = 1e-6            # sample coordinates this close to a pixel centre are snapped onto it


# ------------------------------------------------------------------------------ coordinates
@lru_cache(maxsize=None)
def transformer(src, dst):
    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


def xy_to_lonlat(x, y, crs=CRS):
    """Projected (E, N) -> (lon, lat) in EPSG:4326, using PROJ's default transformation."""
    return transformer(crs, LONLAT).transform(x, y)


def lonlat_to_xy(lon, lat, crs=CRS):
    return transformer(LONLAT, crs).transform(lon, lat)


@dataclass(frozen=True)
class Grid:
    """North-up raster grid: top-left corner (left, top), pixel size gsd (m), width x height pixels."""
    left: float
    top: float
    gsd: float
    width: int
    height: int

    @property
    def right(self):
        return self.left + self.gsd * self.width

    @property
    def bottom(self):
        return self.top - self.gsd * self.height

    @property
    def bounds(self):
        return self.left, self.bottom, self.right, self.top

    @property
    def transform(self):
        """GDAL geotransform (x0, dx, rx, y0, ry, dy)."""
        return self.left, self.gsd, 0.0, self.top, 0.0, -self.gsd

    def xy_to_colrow(self, x, y):
        """(E, N) -> continuous pixel-edge coordinates (col, row)."""
        return (np.asarray(x) - self.left) / self.gsd, (self.top - np.asarray(y)) / self.gsd

    def colrow_to_xy(self, col, row):
        """Continuous pixel-edge coordinates (col, row) -> (E, N). Pixel centres are at +0.5."""
        return self.left + self.gsd * np.asarray(col), self.top - self.gsd * np.asarray(row)

    def window(self, left, bottom, right, top):
        """Smallest integer pixel window (row0, col0, row1, col1) containing the bounds. It may
        extend outside the grid. Bounds that fall on pixel edges (within 1e-6 px) are not widened."""
        c0, r0 = self.xy_to_colrow(left, top)
        c1, r1 = self.xy_to_colrow(right, bottom)
        f = lambda v: int(math.floor(v + _SNAP))
        c = lambda v: int(math.ceil(v - _SNAP))
        return f(r0), f(c0), c(r1), c(c1)

    def subgrid(self, row0, col0, height, width):
        x, y = self.colrow_to_xy(col0, row0)
        return Grid(float(x), float(y), self.gsd, int(width), int(height))


# ------------------------------------------------------------------------------ footprints
def heading_axes(heading_deg):
    """Unit vectors (E, N) of the image's right and down axes."""
    t = np.radians(heading_deg)
    c, s = np.cos(t), np.sin(t)
    return np.stack([c, s], -1), np.stack([s, -c], -1)


def footprint_corners(x, y, heading_deg, width_m, height_m):
    """Outer corners (E, N) of the observation image: [..., 4, 2] in order TL, TR, BR, BL."""
    right, down = heading_axes(heading_deg)
    centre = np.stack(np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)), -1)
    hw = np.asarray(width_m, float)[..., None] / 2
    hh = np.asarray(height_m, float)[..., None] / 2
    return np.stack([centre - hw * right - hh * down, centre + hw * right - hh * down,
                     centre + hw * right + hh * down, centre - hw * right + hh * down], -2)


def footprint_polygon(x, y, heading_deg, width_m, height_m):
    return shapely.Polygon(footprint_corners(x, y, heading_deg, width_m, height_m))


def overlap_ratio(a, b):
    """Exact area(a & b) / area(a) for shapely polygons."""
    return float(shapely.area(shapely.intersection(a, b)) / shapely.area(a))


# ------------------------------------------------------------------------------ sampling
def sample_coordinates(grid, x, y, heading_deg, width_m, height_m, out_w, out_h, supersample=1):
    """Pixel-edge coordinates (col, row) in `grid` of the centres of an out_h x out_w image with
    footprint centre (x, y), heading and size. With supersample = s, every output pixel gets s x s
    evenly spaced sub-samples, and the arrays have shape [out_h * s, out_w * s]."""
    s = int(supersample)
    u = ((np.arange(out_w * s) + 0.5) / (out_w * s) - 0.5) * width_m      # metres along image right
    v = ((np.arange(out_h * s) + 0.5) / (out_h * s) - 0.5) * height_m     # metres along image down
    (rx, ry), (dx, dy) = heading_axes(heading_deg)
    e = x + u[None, :] * rx + v[:, None] * dx
    n = y + u[None, :] * ry + v[:, None] * dy
    return grid.xy_to_colrow(e, n)


def bilinear(img, valid, col, row):
    """Bilinear interpolation of img [H, W, C] (or [H, W]) at pixel-edge coordinates (col, row).

    Returns (values float32 [..., C], ok bool). A sample is valid only if every pixel with
    non-zero weight lies inside the array and is valid. Invalid samples are 0. A sample on a pixel
    centre (within 1e-6 px) uses only that pixel, so integer-aligned sampling copies pixels exactly.
    """
    h, w = img.shape[:2]
    fc, fr = np.asarray(col, np.float64) - 0.5, np.asarray(row, np.float64) - 0.5   # centre coordinates
    c0, r0 = np.floor(fc + _SNAP), np.floor(fr + _SNAP)
    ac, ar = fc - c0, fr - r0
    ac[np.abs(ac) < _SNAP] = 0
    ar[np.abs(ar) < _SNAP] = 0
    c0, r0 = c0.astype(np.int64), r0.astype(np.int64)
    out = np.zeros(fc.shape + img.shape[2:], np.float32)
    ok = np.ones(fc.shape, bool)
    for dr, wr in ((0, 1 - ar), (1, ar)):
        for dc, wc in ((0, 1 - ac), (1, ac)):
            wgt = wr * wc
            used = wgt > 0
            rr, cc = r0 + dr, c0 + dc
            inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            rr, cc = np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)
            ok &= ~used | (inside & valid[rr, cc])
            wv = wgt.astype(np.float32)
            out += (wv[..., None] if img.ndim == 3 else wv) * img[rr, cc]
    out[~ok] = 0
    return out, ok


def rotated_crop(img, valid, grid, x, y, heading_deg, width_m, height_m, out_w, out_h, supersample=1):
    """Geographically exact rotated crop from an array described by `grid` (bilinear).

    Returns (uint8 [out_h, out_w, C], valid bool [out_h, out_w]). With supersample = s, every output
    pixel is the mean of s x s bilinear sub-samples (use it when the output GSD is coarser than the
    raster GSD). An output pixel is valid only if all its sub-samples are valid.
    """
    s = int(supersample)
    col, row = sample_coordinates(grid, x, y, heading_deg, width_m, height_m, out_w, out_h, s)
    val, ok = bilinear(img, valid, col, row)
    if s > 1:
        val = val.reshape(out_h, s, out_w, s, *val.shape[2:]).mean((1, 3))
        ok = ok.reshape(out_h, s, out_w, s).all((1, 3))
    out = np.clip(np.rint(val), 0, 255).astype(np.uint8)
    out[~ok] = 0
    return out, ok


# ------------------------------------------------------------------------------ benchmark blocks
def nominal_block(x, y, origin_left, origin_top, tile_m):
    """Bearing-UAV nominal 2 x 2 reference block of a position.

    The block is centred on the tile-grid vertex nearest to (x, y), so the position lies in the
    block's central tile_m x tile_m region. Returns (col0, row0, x_norm, y_norm): the grid column and
    row of the block's top-left tile, and the position relative to the block centre in units of
    tile_m / 2 (32 m by default), x right and y DOWN, both in [-1, 1].
    """
    vc = np.rint((np.asarray(x) - origin_left) / tile_m).astype(np.int64)
    vr = np.rint((origin_top - np.asarray(y)) / tile_m).astype(np.int64)
    unit = tile_m / 2
    x_norm = (np.asarray(x) - (origin_left + vc * tile_m)) / unit
    y_norm = ((origin_top - vr * tile_m) - np.asarray(y)) / unit
    return vc - 1, vr - 1, x_norm, y_norm


def wrap180(deg):
    """Degrees -> [-180, 180)."""
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0
