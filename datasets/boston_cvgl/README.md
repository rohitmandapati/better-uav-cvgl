# Boston-CVGL

Boston-CVGL is a reproducible geographic localization dataset built from public MassGIS aerial
orthophotography of central Boston for 2019, 2021 and 2023. It supplies aligned georeferenced mosaics for all
three years, a fixed grid of geographic reference tiles, 20,000 planar query observations with exact
pose and footprint, geographically separated partitions, and two benchmark configurations:

| Benchmark | Reference tiles | Queries | What changes between reference and query |
|---|---|---|---|
| **Boston-SY** (SameYear) | 2021 | 2021 | nothing except heading and position: one survey |
| **Boston-CY** (CrossYear) | 2019 | 2023 | acquisition date: season, illumination, shadows, construction, vehicles, building lean |

Both benchmarks use the same observation IDs, positions, headings, footprints and reference
neighbourhoods. Only the imagery year differs. They play the roles of Bearing-UAV's S-S and U-S
settings, with one difference: Boston-CY introduces temporal appearance change, not a change of
viewpoint.

The canonical data are not tied to any architecture. Geographic entities (tiles, observations) are
stored apart from their images and from the benchmark pairings. Every image can be regenerated
from the mosaics with the reader. The Bearing-UAV-style 2 x 2 reference blocks exist only in the two
benchmark manifests.

## What the dataset is and is not

Boston-CVGL observations are **synthetic planar observations**: rotated, north-referenced crops of
orthophotos. They test three different things, and only the first two:

1. **Controlled planar geographic generalization.** The partitions are geographically disjoint, so a
   model is evaluated on neighbourhoods it never saw (both benchmarks).
2. **Temporal imagery generalization.** Queries and references come from independent surveys taken
   two or four years apart (Boston-CY).
3. **UAV-to-satellite viewpoint generalization (not covered).** No observation is a real UAV image,
   an oblique view or a 3D rendering. No camera altitude, focal length, lens model or flight log
   exists, and none is fabricated. Results on Boston-CVGL say nothing direct about oblique or
   perspective UAV imagery.

## Source imagery and attribution

All imagery comes from MassGIS (Bureau of Geographic Information, Commonwealth of Massachusetts),
from its public download bucket. The `*_15cm_jp2` folders hold one zip per 1500 m x 1500 m tile, named by
the U.S. National Grid coordinates of its south-west corner.

| Year | Dataset page | Title / credit (from the tile metadata) | Season | Distributed format |
|---|---|---|---|---|
| 2019 | [MassGIS 2019](https://www.mass.gov/info-details/massgis-data-2019-aerial-imagery) | *2019 USGS Massachusetts Orthoimagery*. U.S. Geological Survey, Quantum Spatial, Inc., MassGIS | spring 2019 | JPEG 2000, 8-bit RGB + NIR, 15 cm, NAD83(2011) / UTM 19N (EPSG:6348) |
| 2021 | [MassGIS 2021](https://www.mass.gov/info-details/massgis-data-2021-aerial-imagery) | *2021 Aerial Imagery*. MassGIS | spring 2021 (leaf-off) | same |
| 2023 | [MassGIS 2023](https://www.mass.gov/info-details/massgis-data-2023-aerial-imagery) | *Massachusetts 2023 Aerial Ortho Imagery*. NV5 Geospatial, MassGIS | spring 2023 | same |

Bucket: `https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/images/coq{2019,2021,2023}_15cm_jp2/`.
The downloader uses the bucket directly; the mass.gov pages answered HTTP 403 to automated requests when this pipeline was built.

Cite MassGIS as the data source, plus USGS for 2019. The verbatim use limitations, credits and abstracts
are copied into `raw/provenance.json` and `metadata.json` (see *Licensing*).

## Geographic extent

| | Value |
|---|---|
| Projected CRS | EPSG:6491, NAD83(2011) / Massachusetts Mainland, metres. Its projection is the same as EPSG:26986, but on the NAD83(2011) datum of the source imagery, so no datum shift is applied. |
| Bounds (E, N) | left 231104, bottom 896384, right 237248, top 902528 (6144 m x 6144 m, 37.7 km²) |
| Corners (lon, lat) | NW (−71.12235, 42.37264), NE (−71.04776, 42.37237), SE (−71.04815, 42.31705), SW (−71.12268, 42.31732) |
| Content | Back Bay, Fenway–Kenmore, Longwood, South End, Roxbury, Beacon Hill, downtown and the Financial District, Brookline (Coolidge Corner), and Cambridge south of about 42.37° N (MIT, Cambridgeport), plus the Charles River basin, Fort Point Channel and a sliver of the inner harbour. The area is mostly urban, not water-dominated. |
| Mosaics | 24576 x 24576 px per year at 0.25 m, all valid (valid fraction 1.0000 in all three years) |

The bounds are multiples of 64 m, so the 64 m tile lattice is global in EPSG:6491. A larger study
area would reuse the same tile IDs.

## Conventions

| Item | Convention |
|---|---|
| Axes | x = easting, y = northing (metres, EPSG:6491). Lon/lat (EPSG:4326, PROJ default transformation recorded in `metadata.json`) are for indexing and maps; projected coordinates are authoritative. |
| Raster | North-up. `E = left + gsd·col`, `N = top − gsd·row`, where (col, row) are **pixel-edge** coordinates. Pixel `[r, c]` covers `[c, c+1) × [r, r+1)` and its centre is `(c+0.5, r+0.5)` (GDAL/rasterio). Arrays are `[row, col, band]`, x right, y down. |
| Heading θ | Degrees, counter-clockwise in the y-up map frame, from **grid east** to the query image's **+x (right)** axis. In (E, N), image right = (cos θ, sin θ) and image down = (sin θ, −cos θ). θ = 0 is north-up; θ = 90 shows the map rotated 90° clockwise. Grid north differs from true north by the meridian convergence (0.25–0.30° here). |
| Footprint | `tl, tr, br, bl` = (E, N) of the query image's **outer** top-left, top-right, bottom-right, bottom-left corners. The observation centre is the footprint's geometric centre. |
| Tile ID | `t<size_m>_<left E>_<bottom N>`, e.g. `t64_231424_902400`: the SW corner in metres. IDs refer to places, not years. |
| Benchmark block | `p1, p2, p3, p4` = top-left, top-right, bottom-left, bottom-right tiles of the 2 x 2 block centred on the tile vertex nearest the observation. `x_norm, y_norm` = offset from the block centre in units of 32 m, y down, in [−1, 1]. `x_uccs = x_norm`, `y_uccs = −y_norm`, `theta` = heading in [−180, 180), `x_cosa = cos θ`, `y_sina = sin θ`. These match the Bearing-UAV metadata columns. |

The heading convention was checked against Bearing-UAV's own `crop_target_patch`
(`external/bearinguav/naver/runners/visnav.py`) on random images and 12 headings. The mean absolute
difference was 0.06 grey levels, from cv2's fixed-point interpolation. With the heading sign flipped
it was about 31. One difference: upstream rotates about a pixel centre and then crops an even-sized
window, so its crop centre is half a pixel (0.125 m) off the rotation centre. Boston-CVGL crops are
centred exactly on the recorded position.

## Layout and schema

```text
data/Boston_CVGL/
  raw/<year>/<USNG>.zip        original MassGIS zips (JPEG 2000 + metadata XML), never modified
  raw/<year>/sources.csv       URL, SHA-256, raster header per source tile;  raw/<year>/urls.txt
  raw/provenance.json          use limitation, credit, abstract per year (verbatim from tile XML)
  mosaics/<year>.tif           aligned RGB mosaic + GDAL internal validity mask + overviews
  mosaics/<year>.json          sources, method, grid, statistics, SHA-256
  tiles/<year>/<tile_id>.png   reference tiles, 256 x 256, all three years
  queries/<year>/<obs_id>.png  query images, 256 x 256, 2021 and 2023
  manifests/observations.csv   tiles.csv   imagery.csv   sameyear.csv   crossyear.csv
  manifests/splits.geojson     partitions in EPSG:6491 (authoritative);  splits_lonlat.geojson (RFC 7946)
  metadata.json                schema, CRS, transform, conventions, provenance, checksums, config, versions, git
  config.json                  exact generation configuration
  diagnostics/                 validation.json, alignment.csv, overview.png
```

All paths in manifests are relative to the dataset root, so the root can be moved or renamed.

**observations.csv** (one row per geographic observation, independent of year): `obs_id`,
`region_id`, `split`, `easting`, `northing`, `lat`, `lon`, `heading_deg` [0, 360), `heading_cos`,
`heading_sin`, `footprint_w_m`, `footprint_h_m`, `tl_e … bl_n` (4 corners), `stratum_id` (`v<row>_<col>`
of the grid vertex), `stratum_sample`, `seed`.

**tiles.csv** (one row per geographic tile): `tile_id`, `row`, `col`, `left`, `bottom`, `right`,
`top`, `center_e`, `center_n`, `center_lon`, `center_lat`, `px_row0`, `px_col0`, `px_row1`,
`px_col1` (mosaic pixel window, end-exclusive), `region_id`, `split`, `zone` (`core` or `buffer`).

**imagery.csv** (one row per (entity, year), materialized or not): `entity_type` (`tile` /
`observation`), `entity_id`, `year`, `path` (empty if not materialized), `width_px`, `height_px`,
`gsd_m`, `valid_fraction`, `method` (`pixel window` / `bilinear rotated`), `materialized`, `source`.

**sameyear.csv / crossyear.csv** (derived benchmark manifests): `obs_id`, `split`, `region_id`,
`benchmark`, `reference_year`, `query_year`, `query_path`, `block_row`, `block_col`, `block_left`,
`block_top`, `block_center_e`, `block_center_n`, `p1_tile … p4_tile`, `p1_path … p4_path`,
`x_norm`, `y_norm`, `x_uccs`, `y_uccs`, `theta`, `x_cosa`, `y_sina`.

Read CSVs with `float_precision='round_trip'` (the reader does this) to keep every digit.

## How the data are made

**Mosaics** (`preprocess.py`). For every year, the tiles that intersect the study area are read in
place from their zips, decoded in chunks (never a full mosaic in memory) and warped by GDAL to the
shared 0.25 m EPSG:6491 grid. Resampling is `average` (area-weighted), suited to 0.15 → 0.25 m. Bands are chosen by
colour interpretation (red, green, blue), and the NIR band is dropped. The sources are already 8-bit,
so values are used unchanged: no per-year, per-tile or per-image normalization is applied. 16-bit
sources would need an explicit fixed `--scale`. The validity mask (source extent plus GDAL
nodata/alpha mask) is warped with `min`, so a mosaic pixel is valid only if every source pixel
contributing to it is valid. Invalid pixels stay 0 and masked, and are never filled. Mosaics are
tiled 512 x 512 GeoTIFFs, DEFLATE with predictor (lossless), with an internal mask and average
overviews.

**Reference tiles** (`generate.py`) are exact pixel windows of the mosaic (64 m = 256 px), in the
same grid for every year. Tiles with partial validity are written as RGBA, with alpha = validity.

**Observations.** 20,000 by default (`seed` 20260512). A *stratum* is the 64 m x 64 m square centred
on an interior tile-grid vertex. Eligible strata are those whose worst-case observation envelope (any
position in the stratum, any heading: ±77.25 m) and 2 x 2 block lie inside the cores of a single split,
with valid imagery in all three years. That gives 7,279 strata. Each split gets its share of
observations (20 / 20 / 60 %), spread evenly over its strata. Positions are continuous and uniform
within the stratum, and headings are uniform on [0°, 360°). Queries are geographically exact rotated
crops: bilinear interpolation at each output pixel centre, never a padded undersized crop. Each crop
corresponds exactly to the recorded pose and footprint. The 2021 and 2023 queries share one geometry.
2019 queries are not materialized but can be produced with `BostonCVGL.crop`. No augmentation, noise,
blur or perspective change is applied.

## Geographic partitions

The study area is split into a 4 x 4 grid of 1536 m regions (24 x 24 tiles). Each region belongs to
one split. The assignment was drawn once with seed 0 (3 dev, 3 val, 10 test) and is fixed in
`config.json`:

```text
          west                       east
north  [ val   test  dev   dev  ]
       [ val   test  test  test ]
       [ test  test  val   dev  ]
south  [ test  test  test  test ]
```

A 64 m buffer is removed from each region along every edge (and corner) it shares with a region of
another split. What remains is the region's *core*. Every official observation footprint, and its
2 x 2 nominal block, lies inside the cores of its own split. Footprints and blocks of different
splits are therefore at least 128 m apart (2 x buffer); `validate.py` reports the measured minimum
(256 m in the 100-observation smoke run). Same-split
neighbours share their cores, so sampling crosses those boundaries. `splits.geojson` stores the study
area and every region, core and buffer polygon, with `split`, `region_id`, area and counts.

| Split | Regions | Region area | Core area | Eligible strata | Observations (default) |
|---|---|---|---|---|---|
| dev | 3 | 7.08 km² | 6.50 km² | 1,260 | 4,000 (20 %) |
| val | 3 | 7.08 km² | 6.41 km² | 1,241 | 4,000 (20 %) |
| test | 10 | 23.59 km² | 22.50 km² | 4,778 | 12,000 (60 %) |

Because dev and val get exactly 20 % each, their sampling density is about 25 % higher than test's
(about 3.2 against 2.5 observations per stratum). Set `split_fractions` to `null` in the config to
get equal density instead (about 17 / 17 / 66 %). The same partitions serve every year and both
benchmarks. `generate.py` refuses to overwrite an existing `splits.geojson` that differs from the
config.

**Other partitions or protocols.** Leave the official files untouched and select with your own
polygons. `BostonCVGL.select(polygon)` returns the observations whose footprints lie inside a
polygon, and `tiles_in(polygon)` returns the matching tiles. Protocols that use larger neighbourhoods
or shifted blocks must check isolation against the published core polygons themselves: the 128 m
guarantee covers only the nominal 2 x 2 blocks.

## Reproduction

The dataset tools need no PyTorch. Use a separate environment:

```bash
cd better-uav-cvgl
uv venv --python 3.10 .venv-boston          # or: python3 -m venv .venv-boston
VIRTUAL_ENV=.venv-boston uv pip install -r datasets/boston_cvgl/requirements.txt   # or: .venv-boston/bin/pip install -r ...
PY=.venv-boston/bin/python

$PY -m datasets.boston_cvgl.download   --root data/Boston_CVGL               # 75 zips, 1.33 GB (22 s here)
$PY -m datasets.boston_cvgl.preprocess --root data/Boston_CVGL --jobs 8      # 3 mosaics, 5.4 GB (~2.7 min/year here)
$PY -m datasets.boston_cvgl.generate   --root data/Boston_CVGL --jobs 8      # manifests + 67,648 PNGs
$PY -m datasets.boston_cvgl.validate   --root data/Boston_CVGL               # checks, alignment, figure
$PY -m pytest datasets/boston_cvgl/tests -q                                  # synthetic tests, ~12 s
```

Smoke test: `generate --count 100 --tiles referenced` writes 100 observations and only the tiles their
blocks use. Delete `tiles/`, `queries/` and `manifests/` before regenerating with a different count.
The validator fails on PNGs that no manifest references.

**Manual download.** If the bucket is unreachable, `download --dry-run` writes
`raw/<year>/urls.txt`. Fetch those zips by any means (e.g. `wget -i raw/2021/urls.txt -P raw/2021`,
or from the links on the MassGIS pages). Put them, unchanged, in `raw/<year>/`, then run
`download --register-local`. It records SHA-256 and raster headers the same way. Other rasters
(`.jp2`/`.tif`) work too if all sources of a year share one CRS and pixel lattice.

**Storage** (measured on the smoke run; tile and query sizes extrapolated): raw zips 1.33 GB, mosaics 5.41 GB (with
overviews), tiles 27,648 PNGs × ~102 KB ≈ 2.8 GB, queries 40,000 PNGs × ~100 KB ≈ 4.0 GB, manifests
≈ 50 MB. Total about **13.6 GB**.

## Reader

```python
from datasets.boston_cvgl import BostonCVGL, footprint_polygon, overlap_ratio

ds = BostonCVGL('data/Boston_CVGL')
o = ds.observation('o000123')                                     # pose, footprint, split
q, ok = ds.image('observation', 'o000123', 2023)                  # uint8 [256,256,3], valid mask
q19, ok = ds.crop(2019, o.easting, o.northing, o.heading_deg)     # any year, pose, size, resolution
big, ok = ds.crop(2021, o.easting, o.northing, 30.0, width_m=128, height_m=96, out_w=256, out_h=192)
rgb, ok, bounds = ds.window(2021, 232000, 898000, 232300.5, 898150)   # snapped outward to pixels
ids = ds.neighborhood(o.easting, o.northing, 3, 3)                # 3 x 3 tile IDs; None outside
img, ok = ds.stitch(ids, 2019)                                    # [768, 768, 3]
col, row = ds.to_pixel(o.easting, o.northing); lon, lat = ds.to_lonlat(o.easting, o.northing)
ratio = overlap_ratio(ds.footprint('o000123'), ds.tile_boxes()[0])   # exact polygon overlap
sy, cy = ds.benchmark('sameyear'), ds.benchmark('crossyear')
```

Every image comes with a boolean validity mask. Requests partly or wholly outside the data return
`False` there and 0 in RGB; they do not raise. Malformed requests (unknown year or ID, non-positive
size) raise `ValueError`. For coarser outputs, `crop` averages `supersample`² bilinear sub-samples
per pixel (chosen automatically). The reader holds open rasterio handles, so create one per worker
process.

## Validation and diagnostics

`validate.py` checks: checksums of manifests, mosaics and sources; identical mosaic grids; tile grid
consistency; footprint corners and lon/lat recomputed from the pose; one imagery row per (entity, year)
with existing files and no unreferenced PNGs; identical SY/CY geometry and p1..p4 adjacency; split
isolation; and pixel-exact equality between sampled PNGs and images regenerated from the mosaics. All
checks pass on the 100-observation real-data smoke run.

**Cross-year alignment.** The shared grid gives identical *sampling* across years, but the surveys are
independent orthorectifications. Phase correlation on 144 patches (128 m, on a 512 m grid) gives:

| Pair | Patches with peak ≥ 0.05 | Median shift E, N (m) | Median abs. shift | Within 1 m | Within 2 m | P90 |
|---|---|---|---|---|---|---|
| 2019 → 2021 | 92 | −0.02, −0.01 | 0.58 m | 57 % | 74 % | 3.2 m |
| 2021 → 2023 | 106 | −0.16, −0.14 | 0.30 m | 87 % | 91 % | 1.6 m |
| 2019 → 2023 | 67 | −0.25, −0.08 | 1.02 m | 49 % | 69 % | 4.0 m |

There is no global offset: the median shifts are 0.25 m or less, i.e. within one 0.25 m pixel.
Locally, 2019 differs from the later surveys by about 1–4 m. Tall buildings lean in different directions in each survey
(the imagery is not true-ortho), and this is visible in the overview figure. The 5–7 % of patches with
shifts above 5 m have weak correlation peaks (0.05–0.09). These are most likely false matches over
water, shadow or real change. Boston-CY therefore mixes appearance change with metre-level local
misregistration. This is part of the temporal problem and should be reported as such.

`diagnostics/overview.png` shows the study area and partitions, the tile grid with sample footprints
and headings, one observation in all three years, and a complete Boston-SY and Boston-CY example.

## Licensing and redistribution

The use-limitation field of the tile metadata reads: 2019 and 2023, *"None. However, users should be
aware that temporal changes may have occurred … Acknowledgement of the organization providing these
data to the public would be appreciated"*; 2021, *"No restrictions apply to these data. … Acknowledgement
of MassGIS would be appreciated"*. This repository publishes only code, configuration and
documentation. It does not upload or redistribute imagery: every user downloads the sources from
MassGIS and regenerates the dataset. Before redistributing derived images, read the current terms
on the MassGIS pages. Credit MassGIS (and USGS for 2019), and do not imply endorsement.

## Known limitations

- Observations are planar crops of orthophotos (see *What the dataset is and is not*).
- The distributed tiles are 8-bit JPEG 2000 files that MassGIS made from the delivered GeoTIFFs,
  which MassGIS describes as 16-bit. We do not assume this compression is lossless. Compression artefacts and per-survey colour
  balancing are inherited.
- The orthophotos are not true-ortho. Building lean differs between surveys, which causes local
  cross-year displacement of 1–4 m around tall buildings (see the alignment table).
- Heading is relative to grid north of EPSG:6491. Lon/lat use PROJ's default NAD83(2011) → WGS 84
  transformation and are accurate to about the metre level. Use projected coordinates for geometry.
- Water (Charles River, harbour) and other low-texture areas are sampled like any other area and may
  be inherently ambiguous.
- Each benchmark observation's block is the one its stratum vertex defines. A position exactly on a
  stratum edge (|x_norm| = 1) is a measure-zero tie.
- The official partitions are a seeded random assignment of 16 regions. Region-level variation is
  large, so report results per split and per region where possible.
