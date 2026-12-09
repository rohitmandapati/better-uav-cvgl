"""CPU tests for the shifted-block dataset (ood/shift_geometry.py, ood/shift_dataset.py) and the
eval_shift.py refactor.

Run from better-uav-cvgl/:   python -m pytest ood/tests -q

Synthetic tests build a small data root: two 4096 px city images whose pixel values encode the
pixel position (R = column // 16, G = row // 16, B = constant per city; stored losslessly) and
one constant-colour UAV image per metadata row. Real-data tests use data/Bearing_UAV_90K and are
skipped when it is absent. legacy_test1.py is a frozen copy of the original Test 1 code.
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

OOD = Path(__file__).resolve().parents[1]
REPO = OOD.parent
sys.path[:0] = [str(OOD), str(Path(__file__).resolve().parent)]
import legacy_test1 as legacy  # noqa: E402
import shift_dataset as sd  # noqa: E402
import shift_geometry as geo  # noqa: E402
from shift_geometry import BLOCK, CITY_PX, DIRS8, RSI, TILE, UNIT, label, overlap_ratio  # noqa: E402

REAL_DATA = REPO / 'data' / 'Bearing_UAV_90K'
REAL_META = REAL_DATA / 'c4m_254k_96bc_b15_s100_v3d' / 'metadata' / 'metadata.csv'
needs_real = pytest.mark.skipif(not REAL_META.exists(), reason='Bearing-UAV-90K not found')
N_SYNTH = 400
CITY_DIR = {'34bc': 'citya', '36bc': 'cityb'}
B_CHANNEL = {'34bc': 200, '36bc': 100}
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


# ---------------------------------------------------------------------------------- fixtures
def synth_metadata(n=N_SYNTH, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        city = ('34bc', '36bc')[i % 2]
        bx, by = int(rng.integers(0, 15)), int(rng.integers(0, 15))
        theta = float(rng.uniform(-180, 180))
        sat = f'./Bearing_UAV_90K/{CITY_DIR[city]}/sat_254k_{city}_b15_s100'
        rows.append(dict(block_x=bx, block_y=by, x_norm=float(rng.uniform(-1, 1)),
                         y_norm=float(rng.uniform(-1, 1)), theta=theta,
                         x_cosa=math.cos(math.radians(theta)), y_sina=math.sin(math.radians(theta)),
                         **{f'p{k + 1}_path': f'{sat}/block_{bx}_{by}_base_{t}.jpg'
                            for k, t in enumerate(['00', '10', '01', '11'])},
                         target_path=f'./Bearing_UAV_90K/{CITY_DIR[city]}/uav_254k_{city}_b15_s100/'
                                     f'blk_{bx}_{by}_s_{i:03d}_v3d.jpg'))
    return pd.DataFrame(rows)


def city_pattern(city):
    img = np.empty((CITY_PX, CITY_PX, 3), np.uint8)
    img[..., 0] = (np.arange(CITY_PX) // 16)[None, :]
    img[..., 1] = (np.arange(CITY_PX) // 16)[:, None]
    img[..., 2] = B_CHANNEL[city]
    return img


def uav_color(i):
    return np.array([i % 256, i // 256, 50], np.uint8)


@pytest.fixture(scope='module')
def synth(tmp_path_factory):
    """(data_root, metadata) with lossless images (PNG bytes under the .jpg names PIL reads)."""
    root = tmp_path_factory.mktemp('synth') / 'Bearing_UAV_90K'
    (root / 'city_rsi').mkdir(parents=True)
    for city in CITY_DIR:
        Image.fromarray(city_pattern(city)).save(root / 'city_rsi' / f'{RSI[city]}.jpg', format='PNG',
                                                 compress_level=1)
    df = synth_metadata()
    for i, p in enumerate(df.target_path):
        path = root.parent / p[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.tile(uav_color(i), (256, 256, 1))).save(path, format='PNG')
    return str(root), df


@pytest.fixture(scope='module')
def train_manifest(synth):
    return sd.training_manifest(synth[1], sd.SamplingConfig(seed=3))


@pytest.fixture(scope='module')
def transform():
    return sd.upstream_transform()


def unnormalize(t):
    """[3, H, W] normalized tensor -> uint8 [H, W, 3] (inverse of transform_pipeline3)."""
    x = t.permute(1, 2, 0).numpy() * STD + MEAN
    return np.round(x * 255).astype(np.uint8)


def row_obj(**kw):
    return pd.Series(dict(dict(block_x=5, block_y=5, x_norm=0.0, y_norm=0.0, theta=0.0), **kw))


# ---------------------------------------------------------------------------------- geometry
def test_unshifted_block_recovers_original_position(synth):
    df = synth[1]
    for i in range(50):
        r = df.iloc[i]
        rec = geo.shift_record(r, int(r.block_x) * TILE, int(r.block_y) * TILE)
        assert rec['x_new'] == pytest.approx(r.x_norm, abs=1e-12)
        assert rec['y_new'] == pytest.approx(r.y_norm, abs=1e-12)
        assert rec['shift_x_m'] == rec['shift_y_m'] == 0 and rec['case'] == 1


def test_known_shifts_change_normalized_coordinates():
    # (block_x, block_y, shifted block origin, expected change of (x', y') in units)
    cases = [(5, 5, geo.shifted_origin(5, 5, 32.0, 0.0), (-1, 0)),          # 32 m = 128 px = 1 unit east
             (5, 5, geo.shifted_origin(5, 5, 32.0, math.pi / 2), (0, -1)),  # y points down (south)
             (5, 5, geo.shifted_origin(5, 5, 64.0, math.pi), (2, 0)),
             (5, 5, geo.grid_origin(5, 5, 1, 1, 0), (-2, 0)),               # one tile = 2 units
             (5, 5, geo.grid_origin(5, 5, 1, 0, 1), (0, -2)),
             (5, 5, geo.grid_origin(5, 5, 2, -1, -1), (4, 4)),
             (14, 5, geo.grid_origin(14, 5, 1, 1, 0), (2, 0)),              # reflected at the right edge
             (5, 0, geo.shifted_origin(5, 0, 32.0, -math.pi / 2), (0, -1))]  # reflected at the top edge
    for bx, by, (nx, ny), (dx, dy) in cases:
        rec = geo.shift_record(row_obj(block_x=bx, block_y=by, x_norm=0.3, y_norm=-0.4), nx, ny)
        assert rec['x_new'] == pytest.approx(0.3 + dx, abs=1e-9), (bx, by, nx, ny)
        assert rec['y_new'] == pytest.approx(-0.4 + dy, abs=1e-9), (bx, by, nx, ny)
    assert geo.shifted_origin(5, 5, 32.0, 0.0) == (5 * TILE + 128, 5 * TILE)


def test_grid_origins_stay_on_tile_grid():
    for bx in range(15):
        for by in range(15):
            for k in (1, 2, 3):
                for dx, dy in DIRS8:
                    nx, ny = geo.grid_origin(bx, by, k, dx, dy)
                    assert nx % TILE == 0 and ny % TILE == 0 and geo.valid_origin(nx, ny)


def test_continuous_origins_stay_inside_city_image():
    phis = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for bx in range(15):
        for by in range(15):
            for d in geo.DEFAULT_D:
                for phi in phis:
                    assert geo.valid_origin(*geo.shifted_origin(bx, by, d, phi))


def test_known_examples_cover_all_four_cases():
    assert label(0.0, 0.0, 0.0)[0] == 1
    assert label(1.5, 0.0, 0.0)[0] == 2
    assert label(2.5, 0.0, 0.0)[0] == 3
    assert label(3.5, 0.0, 0.0)[0] == 4
    assert label(0.0, -3.5, 30.0)[0] == 4
    assert label(-2.2, 2.2, 0.0)[0] == 3


def test_boundary_conventions_match_label():
    assert label(1.0, -1.0, 0.0)[0] == 1                      # training region is closed
    assert label(1.0 + 1e-9, 0.0, 0.0)[0] == 2
    assert label(2.0, 0.0, 0.0)[:2] == (2, True)              # block edge |x'| = 2 is inside
    assert label(-2.0, 2.0, 0.0)[:2] == (2, True)
    assert label(2.0 + 1e-9, 0.0, 0.0)[:2] == (3, False)
    # the same edge reached through block geometry: block one tile left of the original
    rec = geo.shift_record(row_obj(), 4 * TILE, 5 * TILE)
    assert rec['x_new'] == 2.0 and rec['case'] == 2 and rec['inside']


def test_overlap_ratio_known_values():
    assert overlap_ratio(0, 0, 0) == 1.0
    assert overlap_ratio(0, 0, 37) == 1.0                     # rotated footprint inside the block
    assert overlap_ratio(2, 0, 0) == pytest.approx(21 / 41)   # half the footprint (41-point grid)
    assert overlap_ratio(2, 0, 90) == overlap_ratio(2, 0, 0)  # square: 90 deg rotation symmetric
    assert overlap_ratio(3, 0, 0) == pytest.approx(1 / 41)    # touching edge column -> Case 3
    assert label(3.0, 0, 0)[0] == 3 and label(3.0 + 1e-9, 0, 0)[0] == 4
    assert label(3.2, 0, 0)[0] == 4 and label(3.2, 0, 45)[0] == 3   # rotation reaches the block
    ov = overlap_ratio(0.9, 0.9, 45)                          # Case 1 with partial overlap
    assert label(0.9, 0.9, 45)[0] == 1 and 0 < ov < 1
    rng = np.random.default_rng(0)
    for x, y, t in zip(rng.uniform(-6, 6, 500), rng.uniform(-6, 6, 500), rng.uniform(-180, 180, 500)):
        assert 0 <= overlap_ratio(x, y, t) <= 1


def test_manifest_labels_are_computed_not_assumed(train_manifest):
    P, _ = train_manifest
    for r in P.itertuples():
        case, inside, ov, dist = label(r.x_new, r.y_new, r.theta)
        assert (case, inside, ov) == (r.case, r.inside, r.overlap)
    c1 = P[P.case == 1]
    assert (c1.overlap < 1).any() and (c1.overlap > 0.5).all()
    assert (P.inside == (P.case <= 2)).all()
    assert P.overlap.between(0, 1).all() and (P.overlap[P.case == 4] == 0).all()


# ---------------------------------------------------------------------------------- images
def test_tile_order_rgb_and_uav_patch(synth, train_manifest):
    data, df = synth
    P, _ = train_manifest
    ds = sd.ShiftedBlockDataset(P, data)
    for i in range(0, len(P), 37):
        item = ds[i]
        nx, ny = int(P.origin_x[i]), int(P.origin_y[i])
        city = P.city[i]
        for k, (tx, ty) in enumerate([(nx, ny), (nx + TILE, ny), (nx, ny + TILE), (nx + TILE, ny + TILE)]):
            px = unnormalize(item['patches'][k])
            assert px.shape == (TILE, TILE, 3)
            assert (px[..., 0] == ((tx + np.arange(TILE)) // 16)[None, :]).all()     # R = column
            assert (px[..., 1] == ((ty + np.arange(TILE)) // 16)[:, None]).all()     # G = row
            assert (px[..., 2] == B_CHANNEL[city]).all()                             # RGB, not BGR
        uav = unnormalize(item['patches'][4])
        assert (uav == uav_color(int(P.row[i]))).all()                               # UAV = patch 5


def test_item_shapes_and_dtypes(synth, train_manifest):
    P, _ = train_manifest
    item = sd.ShiftedBlockDataset(P, synth[0])[5]
    spec = {'patches': ((5, 3, 256, 256), torch.float32), 'position': ((2,), torch.float32),
            'heading': ((2,), torch.float32), 'inside': ((), torch.float32), 'overlap': ((), torch.float32),
            'case': ((), torch.int64), 'row': ((), torch.int64), 'index': ((), torch.int64)}
    assert {k: (tuple(v.shape), v.dtype) for k, v in item.items()} == spec
    r = P.iloc[5]
    assert item['position'].tolist() == pytest.approx([r.x_new, r.y_new], abs=1e-6)
    assert item['heading'].tolist() == pytest.approx([r.cos_t, r.sin_t], abs=1e-6)
    assert item['inside'].item() == float(r.case <= 2) and item['case'].item() == r.case
    assert item['row'].item() == r.row and item['index'].item() == 5


def test_upstream_normalization(synth, train_manifest, transform):
    P, _ = train_manifest
    ds = sd.ShiftedBlockDataset(P, synth[0])
    assert [t.__class__.__name__ for t in ds.transform.transforms] == ['ToTensor', 'Normalize']
    assert ds.transform.transforms[1].mean == list(MEAN) and ds.transform.transforms[1].std == list(STD)
    i = 11
    nx, ny = int(P.origin_x[i]), int(P.origin_y[i])
    crop = city_pattern(P.city[i])[ny + TILE:ny + BLOCK, nx:nx + TILE]                  # p3
    assert torch.equal(ds[i]['patches'][2], transform(Image.fromarray(crop)))


def test_invalid_origins_are_rejected(synth, train_manifest):
    P, _ = train_manifest
    bad = P.head(3).copy()
    bad.loc[1, 'origin_x'] = CITY_PX - BLOCK + 1
    with pytest.raises(ValueError, match='outside the city image'):
        sd.ShiftedBlockDataset(bad, synth[0])
    bad = P.head(3).copy()
    bad.loc[0, 'inside'] = not bad.loc[0, 'inside']
    with pytest.raises(ValueError, match='inside'):
        sd.check_labels(bad)


# ---------------------------------------------------------------------------------- sampling
def test_real_split_sizes_and_isolation():
    parts = {s: set(geo.split_indices(90000, s)) for s in ('train', 'val', 'test')}
    assert [len(parts[s]) for s in ('train', 'val', 'test')] == [76500, 4500, 9000]
    assert not (parts['train'] & parts['val'] or parts['train'] & parts['test'] or parts['val'] & parts['test'])
    assert set.union(*parts.values()) == set(range(90000))


def test_training_and_validation_manifests_respect_split(synth, train_manifest):
    df = synth[1]
    P, info = train_manifest
    train, val, test = (set(geo.split_indices(len(df), s)) for s in ('train', 'val', 'test'))
    assert set(P.row) <= train and info['n_split_rows'] == len(train)
    V = sd.evaluation_manifest(df, 'val')
    assert set(V.row) == val and not set(V.row) & (train | test)
    sd.check_split(P, len(df), 'train')
    with pytest.raises(ValueError, match='not in the val split'):
        sd.check_split(P, len(df), 'val')
    with pytest.raises(ValueError):
        sd.evaluation_manifest(df, 'train')


def test_sampling_is_deterministic(synth, train_manifest):
    df = synth[1]
    P, _ = train_manifest
    pd.testing.assert_frame_equal(sd.training_manifest(df, sd.SamplingConfig(seed=3))[0], P)
    other_seed = sd.training_manifest(df, sd.SamplingConfig(seed=4))[0]
    other_epoch = sd.training_manifest(df, sd.SamplingConfig(seed=3), epoch=1)[0]
    for Q in (other_seed, other_epoch):
        assert not Q[['row', 'origin_x', 'origin_y']].equals(P[['row', 'origin_x', 'origin_y']])


def test_requested_distribution_is_realized(synth):
    df = synth[1]
    for cfg in (sd.SamplingConfig(seed=1), sd.SamplingConfig(seed=1, pairs=1000, case_probs=(0.1, 0.2, 0.3, 0.4),
                                                             unshifted_frac=0.3, grid_frac=0.7)):
        P, info = sd.training_manifest(df, cfg)
        n = len(P)
        want = sd.requested_slots(n, cfg)
        got = P.groupby(['case', 'kind']).size()
        assert all(got.get(s, 0) == m for s, m in want.items()) and got.sum() == n
        assert n == (cfg.pairs or len(geo.split_indices(len(df), 'train')))
        assert np.allclose(P.case.value_counts(normalize=True).sort_index(), cfg.case_probs, atol=1 / n)
        assert {k: v for k, v in info['requested'].items() if v} == info['realized']


def test_unshifted_examples_are_preserved(train_manifest):
    P, _ = train_manifest
    U = P[P.kind == 'unshifted']
    assert len(U) == sd.requested_slots(len(P), sd.SamplingConfig())[(1, 'unshifted')] > 0
    assert (U.origin_x == U.block_x * TILE).all() and (U.origin_y == U.block_y * TILE).all()
    # Test 1's formula recovers the metadata position up to float rounding (~1e-14 units)
    assert np.allclose(U.x_new, U.x_orig, rtol=0, atol=1e-12) and np.allclose(U.y_new, U.y_orig, rtol=0, atol=1e-12)
    assert (U.case == 1).all()
    S = P[P.kind != 'unshifted']
    assert ((S.shift_x_m != 0) | (S.shift_y_m != 0)).all()                    # really shifted
    G = P[P.kind == 'grid']
    assert (G.origin_x % TILE == 0).all() and (G.origin_y % TILE == 0).all() and (G.case > 1).all()
    assert set(P.case[P.kind == 'continuous']) == {1, 2, 3, 4}


def test_no_invalid_origins_even_for_large_shifts(synth):
    cfg = sd.SamplingConfig(seed=0, pairs=200, shift_range_m=(0.0, 3000.0), grid_tiles=(1, 6, 12))
    P, _ = sd.training_manifest(synth[1], cfg)
    assert all(geo.valid_origin(x, y) for x, y in zip(P.origin_x, P.origin_y))


def test_unreachable_case_raises_instead_of_looping(synth):
    cfg = sd.SamplingConfig(pairs=20, case_probs=(0, 0, 0, 1), grid_frac=0.0, shift_range_m=(0.0, 8.0),
                            max_tries=20, max_redraws=3)
    with pytest.raises(RuntimeError, match='Case 4'):
        sd.training_manifest(synth[1], cfg)
    with pytest.raises(ValueError):
        sd.SamplingConfig(case_probs=(0.5, 0.5, 0.5, 0.0))


def test_loader_output_independent_of_worker_count(synth, train_manifest):
    P, _ = train_manifest
    ds = sd.ShiftedBlockDataset(P.head(24), synth[0])
    runs = []
    for workers in (0, 2):
        batches = list(DataLoader(ds, batch_size=5, num_workers=workers))
        runs.append({k: torch.cat([b[k] for b in batches]) for k in batches[0]})
    assert all(torch.equal(runs[0][k], runs[1][k]) for k in runs[0])
    assert runs[0]['index'].tolist() == list(range(24))


def test_dataloader_batch_structure(synth, train_manifest):
    P, _ = train_manifest
    batch = next(iter(DataLoader(sd.ShiftedBlockDataset(P, synth[0]), batch_size=4, shuffle=True,
                                 generator=torch.Generator().manual_seed(0))))
    assert batch['patches'].shape == (4, 5, 3, 256, 256) and batch['patches'].dtype == torch.float32
    assert batch['position'].shape == batch['heading'].shape == (4, 2)
    for k, dt in (('inside', torch.float32), ('overlap', torch.float32), ('case', torch.int64),
                  ('row', torch.int64), ('index', torch.int64)):
        assert batch[k].shape == (4,) and batch[k].dtype == dt


def test_manifest_round_trip(tmp_path, train_manifest, synth):
    P, info = train_manifest
    path = str(tmp_path / 'train.csv.gz')
    side = sd.save_manifest(P, path, info)
    pd.testing.assert_frame_equal(sd.load_manifest(path), P, check_exact=True)
    meta = pd.read_json(side, typ='series')
    assert meta['config']['seed'] == 3 and meta['n_rows'] == len(P) and meta['split'] == 'train'


# ---------------------------------------------------------------------------------- Test 1 compatibility
@pytest.mark.parametrize('grid', [False, True])
def test_plan_matches_original_test1(synth, grid):
    df = synth[1]
    idx = geo.split_indices(len(df), 'test')
    new = geo.plan(df, idx, geo.DEFAULT_D, 0, grid=grid, tiles=[0, 1, 2, 3])
    old = legacy.plan(df, idx, legacy.DEFAULT_D, 0, grid=grid, tiles=[0, 1, 2, 3])
    pd.testing.assert_frame_equal(new, old, check_exact=True)


@pytest.mark.parametrize('grid', [False, True])
def test_eval_inputs_match_original_shiftset(synth, transform, grid):
    data, df = synth
    P = geo.plan(df, geo.split_indices(len(df), 'test')[:6], geo.DEFAULT_D, 0, grid=grid, tiles=[0, 1, 2, 3])
    n_d = 4 if grid else len(geo.DEFAULT_D)
    old = legacy.legacy_shift_items(P, type('A', (), {'data': data}), n_d, sd.upstream_transform)
    new = sd.ShiftGroups(sd.ShiftedBlockDataset(P, data, transform=transform), n_d)
    assert len(new) == len(old) == 6
    for k in range(len(old)):
        assert torch.equal(new[k], old[k])


def test_eval_shift_interface_unchanged():
    import eval_shift
    for name in ('TILE', 'BLOCK', 'UNIT', 'M_PER_PX', 'M_PER_UNIT', 'CITY_PX', 'RSI', 'DEFAULT_D', 'DIRS8',
                 'N_BLOCKS', 'split_indices', 'city_of', 'shifted_origin', 'overlap_ratio', 'label',
                 'grid_origin', 'plan'):
        assert getattr(eval_shift, name) is getattr(geo, name)
    old_argv = sys.argv
    try:
        sys.argv = ['eval_shift.py']
        args = vars(eval_shift.parse_args())
    finally:
        sys.argv = old_argv
    assert args == dict(data='data/Bearing_UAV_90K', dset='c4m_254k_96bc_b15_s100_v3d', bearing='external/bearinguav',
                        weights='external/bearinguav/Bearing_UAV/cross_view/best_model.pth', d=geo.DEFAULT_D,
                        seed=0, split='test', limit=0, batch=4, workers=4, out='outputs/test1', dry_run=False,
                        grid=False, tiles=[0, 1, 2, 3], extended='', precision='run')


# ---------------------------------------------------------------------------------- real data
@pytest.fixture(scope='module')
def real_df():
    return pd.read_csv(REAL_META)


@needs_real
@pytest.mark.parametrize('grid,counts', [(False, [21795, 21813, 23757, 31635]),
                                         (True, [9000, 3416, 6097, 17487])])
def test_real_test_plan_reproduces_test1(real_df, grid, counts):
    """Counts from the committed outputs/test1/analysis*/summary.txt."""
    idx = geo.split_indices(len(real_df), 'test')
    new = geo.plan(real_df, idx, geo.DEFAULT_D, 0, grid=grid, tiles=[0, 1, 2, 3])
    pd.testing.assert_frame_equal(new, legacy.plan(real_df, idx, legacy.DEFAULT_D, 0, grid=grid,
                                                   tiles=[0, 1, 2, 3]), check_exact=True)
    assert new.case.value_counts().sort_index().tolist() == counts


@needs_real
def test_real_validation_manifests_match_a1(real_df):
    """A1 (outputs/a1/head/summary.txt): 67500 validation pairs, valid fraction 0.413."""
    V = pd.concat([sd.evaluation_manifest(real_df, 'val', grid=g) for g in (True, False)])
    assert len(V) == 67500 and round((V.case <= 2).mean(), 3) == 0.413
    sd.check_split(V, len(real_df), 'val')


@needs_real
@pytest.mark.parametrize('grid', [False, True])
def test_real_eval_inputs_match_original_shiftset(real_df, transform, grid):
    P = geo.plan(real_df, geo.split_indices(len(real_df), 'test')[:3], geo.DEFAULT_D, 0, grid=grid,
                 tiles=[0, 1, 2, 3])
    n_d = 4 if grid else len(geo.DEFAULT_D)
    data = str(REAL_DATA)
    old = legacy.legacy_shift_items(P, type('A', (), {'data': data}), n_d, sd.upstream_transform)
    new = sd.ShiftGroups(sd.ShiftedBlockDataset(P, data, transform=transform), n_d)
    for k in range(len(old)):
        assert torch.equal(new[k], old[k])


@needs_real
def test_real_training_manifest(real_df):
    P, info = sd.training_manifest(real_df, sd.SamplingConfig(seed=0, pairs=2000))
    sd.check_split(P, len(real_df), 'train')
    assert P.case.value_counts().tolist() == [500] * 4 and info['n_split_rows'] == 76500
    item = sd.ShiftedBlockDataset(P.head(2), str(REAL_DATA))[1]
    assert item['patches'].shape == (5, 3, 256, 256) and torch.isfinite(item['patches']).all()


@needs_real
def test_real_eval_shift_dry_run_cli(tmp_path, real_df):
    """End to end: the refactored CLI writes the original plan for the first test samples."""
    out = tmp_path / 'out'
    subprocess.run([sys.executable, 'ood/eval_shift.py', '--dry-run', '--limit', '5', '--out', str(out)],
                   cwd=REPO, check=True, capture_output=True)
    (csv,) = [f for f in os.listdir(out) if f.endswith('.csv')]
    assert csv.startswith('shift_') and csv.endswith('_dry.csv')
    got = pd.read_csv(out / csv, float_precision='round_trip')     # exact float64 parsing
    want = legacy.plan(real_df, geo.split_indices(len(real_df), 'test')[:5], legacy.DEFAULT_D, 0)
    want = want.drop(columns=['target_path'])
    assert list(got.columns) == list(want.columns)
    pd.testing.assert_frame_equal(got, want.astype(got.dtypes.to_dict()), check_exact=True)
