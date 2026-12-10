"""Real-data smoke test of the shifted-block dataset (ood/shift_dataset.py). CPU only, no model.

Reports for a training manifest: label distribution, example batch shapes and dtypes, DataLoader
throughput and memory (PSS, which counts copy-on-write-shared city images once), the pixel
difference between city-image crops and the original tile files, and a figure with one
representative pair per (case, perturbation kind).

Run from better-uav-cvgl/ after building manifests with shift_dataset.py:
  python ood/check_shift_dataset.py --manifest outputs/shift_dataset/train_seed0_epoch0.csv.gz \
      --out outputs/shift_dataset/smoke
Outputs: <out>/smoke.txt, <out>/fig_examples_by_case.png/.pdf
"""
import argparse, os, time

import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

from analyze_shift import CASE_NAME, INK, INK2, SERIES, save
from shift_dataset import DATA, ShiftedBlockDataset, describe, load_manifest
from shift_geometry import BLOCK, CITY_PX, TILE, UNIT

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
C_BLOCK, C_FOOT = SERIES[0], SERIES[1]
HALO = [pe.withStroke(linewidth=3.2, foreground='white')]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='outputs/shift_dataset/train_seed0_epoch0.csv.gz')
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default='outputs/shift_dataset/smoke')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batches', type=int, default=150, help='timed batches after the first one')
    ap.add_argument('--tile-check', type=int, default=40, help='unshifted pairs compared with the tile files')
    return ap.parse_args()


def pss_mb(procs):
    total = 0
    for p in procs:
        try:
            total += p.memory_full_info().pss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 2 ** 20


def unnormalize(t):
    return np.clip(t.permute(1, 2, 0).numpy() * STD + MEAN, 0, 1)


def footprint_corners(x, y, theta_deg):
    """Corners (units, y down) of the 2x2-unit footprint, same parameterization as
    shift_geometry.overlap_ratio (theta counter-clockwise in a y-up frame)."""
    t = np.radians(theta_deg)
    c, s = np.cos(t), np.sin(t)
    U, V = np.array([-1, 1, 1, -1, -1]), np.array([-1, -1, 1, 1, -1])
    return x + c * U - s * V, y - (s * U + c * V)


def throughput(ds, args):
    me = psutil.Process()
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(0))
    t0 = time.time()
    it = iter(loader)
    first = next(it)
    t_first = time.time() - t0
    t0 = time.time()
    n = 0
    for _ in range(args.batches):
        n += len(next(it)['case'])
    dt = time.time() - t0
    workers = me.children(recursive=True)
    mem = dict(main_pss_mb=pss_mb([me]), workers_pss_mb=pss_mb(workers), n_workers=len(workers),
               main_rss_mb=me.memory_info().rss / 2 ** 20)
    del it
    return first, t_first, n / dt, n, dt, mem


def tile_source_check(P, ds, args, k):
    """Mean |city crop - original tile file| (0-255) on unshifted pairs; tiles decoded with cv2
    as in Bearing-UAV's RSBlockDatasetPA_v3q, UAV images with cv2 vs PIL."""
    import cv2
    from PIL import Image
    U = P.index[P.kind == 'unshifted'][:k]
    root = os.path.dirname(os.path.normpath(args.data))
    tile_diff, uav_diff = [], []
    meta = pd.read_csv(f'{args.data}/c4m_254k_96bc_b15_s100_v3d/metadata/metadata.csv',
                       usecols=['p1_path', 'p2_path', 'p3_path', 'p4_path'])
    for i in U:
        nx, ny = int(P.origin_x[i]), int(P.origin_y[i])
        b = ds.cities[P.city[i]][ny:ny + BLOCK, nx:nx + BLOCK].astype(float)
        crops = [b[:TILE, :TILE], b[:TILE, TILE:], b[TILE:, :TILE], b[TILE:, TILE:]]
        for crop, p in zip(crops, meta.iloc[int(P.row[i])]):
            f = cv2.cvtColor(cv2.imread(os.path.join(root, p[2:])), cv2.COLOR_BGR2RGB).astype(float)
            tile_diff.append(np.abs(crop - f).mean())
        u = os.path.join(root, P.target_path[i][2:])
        uav_cv = cv2.cvtColor(cv2.imread(u), cv2.COLOR_BGR2RGB).astype(int)
        uav_diff.append(np.abs(uav_cv - np.asarray(Image.open(u).convert('RGB'), dtype=int)).max())
    return len(U), np.mean(tile_diff), np.max(tile_diff), np.max(uav_diff)


def pick_examples(P):
    """Per (case, kind): the pair whose overlap is closest to that group's median overlap."""
    out = []
    for (case, kind), g in P.groupby(['case', 'kind']):
        out.append(int((g.overlap - g.overlap.median()).abs().sort_values(kind='stable').index[0]))
    return out


def figure(P, ds, idx, out):
    plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans'})
    kinds_per_case = P.loc[idx].groupby('case').size().max()
    fig, axes = plt.subplots(4, 3 * kinds_per_case, figsize=(2.0 * 3 * kinds_per_case, 8.6))
    for a in axes.flat:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color(INK2); s.set_linewidth(0.6)
    half = 7.5 * UNIT                                         # context half-width in pixels
    for case in (1, 2, 3, 4):
        rows = [i for i in idx if P.case[i] == case]
        for j, i in enumerate(rows):
            r = P.loc[i]
            item = ds[i]
            ax_u, ax_b, ax_c = axes[case - 1, 3 * j:3 * j + 3]
            ax_u.imshow(unnormalize(item['patches'][4]))
            blk = np.vstack([np.hstack([unnormalize(item['patches'][0]), unnormalize(item['patches'][1])]),
                             np.hstack([unnormalize(item['patches'][2]), unnormalize(item['patches'][3])])])
            ax_b.imshow(blk, extent=(-2, 2, 2, -2))
            fx, fy = footprint_corners(r.x_new, r.y_new, r.theta)
            for ax, lim in ((ax_b, 2), (ax_c, half / UNIT)):
                ax.plot(fx, fy, color=C_FOOT, lw=1.6, path_effects=HALO)
                ax.plot([r.x_new], [r.y_new], 'o', ms=4, color=C_FOOT, mec='white', mew=0.8)
                ax.set_xlim(-lim, lim); ax.set_ylim(lim, -lim)
            # context: city image around the block centre, block and training region outlined
            cx, cy = int(r.origin_x) + TILE, int(r.origin_y) + TILE
            city = ds.cities[r.city]
            ctx = np.full((int(2 * half), int(2 * half), 3), 235, np.uint8)
            x0, y0 = int(cx - half), int(cy - half)
            sx, sy = slice(max(x0, 0), min(x0 + int(2 * half), CITY_PX)), slice(max(y0, 0), min(y0 + int(2 * half), CITY_PX))
            ctx[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0] = city[sy, sx]
            lim = half / UNIT
            ax_c.imshow(ctx[::4, ::4], extent=(-lim, lim, lim, -lim))
            ax_c.plot([-2, 2, 2, -2, -2], [-2, -2, 2, 2, -2], color=C_BLOCK, lw=1.6, path_effects=HALO)
            ax_c.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color=C_BLOCK, lw=1.0, ls='--', path_effects=HALO)
            ax_c.plot(fx, fy, color=C_FOOT, lw=1.6, path_effects=HALO)
            shift = np.hypot(r.shift_x_m, r.shift_y_m)
            ax_u.set_title(f'{r.kind}, shift {shift:.0f} m', color=INK, fontsize=7.5, loc='left')
            ax_b.set_title('model input block', color=INK2, fontsize=7.5, loc='left')
            ax_c.set_title(f'overlap {r.overlap:.2f}, ({r.x_new:.2f}, {r.y_new:.2f})', color=INK2,
                           fontsize=7.5, loc='left')
            if j == 0:
                ax_u.set_ylabel(CASE_NAME[case].replace(': ', ':\n'), color=INK, fontsize=8)
    handles = [Line2D([], [], color=C_BLOCK, lw=1.6, label='reference block (128 m)'),
               Line2D([], [], color=C_BLOCK, lw=1.0, ls='--', label='training region (64 m)'),
               Line2D([], [], color=C_FOOT, lw=1.6, marker='o', ms=4, label='true UAV footprint (64 m) and centre')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Training pairs by case: UAV image (patch 5), the 4 reference tiles as fed to the model, '
                 'and their location in the city image (coordinates in units of 32 m)', color=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    save(fig, out, 'fig_examples_by_case')


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    me = psutil.Process()
    pss0 = pss_mb([me])
    P = load_manifest(args.manifest)
    t0 = time.time()
    ds = ShiftedBlockDataset(P, args.data)
    t_build = time.time() - t0
    pss1 = pss_mb([me])
    per_item = {}
    threads = torch.get_num_threads()
    for n in (threads, 1):              # DataLoader workers run with 1 intra-op thread
        torch.set_num_threads(n)
        ds[0]
        t0 = time.time()
        for i in range(1, 51):
            ds[i]
        per_item[n] = (time.time() - t0) / 50
    torch.set_num_threads(threads)

    first, t_first, rate, n, dt, mem = throughput(ds, args)
    k, tile_mean, tile_max, uav_max = tile_source_check(P, ds, args, args.tile_check)
    lines = [describe(P, f'manifest {args.manifest}'),
             '== example batch ==',
             *[f'  {key:9s} {str(tuple(v.shape)):22s} {v.dtype}' for key, v in first.items()],
             f'  case counts in this batch: {torch.bincount(first["case"], minlength=5)[1:].tolist()}',
             '', '== loading ==',
             f'dataset construction (4 city images decoded): {t_build:.1f} s, main-process PSS '
             f'{pss0:.0f} -> {pss1:.0f} MB',
             'single-process __getitem__: ' + ', '.join(f'{1000 * v:.1f} ms/pair with {n} torch threads'
                                                     for n, v in per_item.items()),
             f'DataLoader: batch {args.batch}, {args.workers} workers, pin_memory={torch.cuda.is_available()}, '
             f'first batch {t_first:.1f} s, then {n} pairs in {dt:.1f} s = {rate:.0f} pairs/s',
             f'memory while loading: main PSS {mem["main_pss_mb"]:.0f} MB (RSS {mem["main_rss_mb"]:.0f} MB), '
             f'{mem["n_workers"]} workers PSS total {mem["workers_pss_mb"]:.0f} MB',
             '', '== city-image crops vs original tile files (unshifted pairs) ==',
             f'{k} blocks x 4 tiles: mean |crop - tile file| = {tile_mean:.2f} (max per tile {tile_max:.2f}) on 0-255; '
             f'UAV images, max |cv2 - PIL| = {uav_max}', '']
    idx = pick_examples(P)
    figure(P, ds, idx, args.out)
    lines.append(f'figure: {args.out}/fig_examples_by_case.png (.pdf); manifest rows {idx}')
    with open(f'{args.out}/smoke.txt', 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
