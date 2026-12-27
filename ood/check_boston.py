"""Real-data checks of the Boston-CVGL evaluation (run before the full suite; each takes under a minute or so).

  python ood/check_boston.py figures     # shifted examples with ground truth and case labels -> <out>/check/
  python ood/check_boston.py parity      # eval_boston.py's runner vs the saved Bearing-UAV-90K test CSVs (GPU)
  python ood/check_boston.py convention  # is Boston's heading / position convention the training data's? (GPU)

parity      feeds Bearing-UAV-90K test pairs through predict() / add_predictions() and compares with the
            predictions eval_shift.py saved on SCC (outputs/test1_models).
convention  (1) image statistics: crops of the 90K city images rendered with Boston's convention are
            correlated with the real 90K UAV images, against mirrored / rotated alternatives;
            (2) control: the released model on 90K test positions, real UAV query vs planar rendered query
            (how Boston queries are made); (3) heading errors of the Boston smoke predictions under alternatives.
"""
import argparse
import math
import tempfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Polygon, Rectangle

import boston_shift as bs
from analyze_shift import CASE_NAME, INK, SERIES
from eval_boston import ORIGINAL, add_predictions, load_model, predict
from shift_dataset import ShiftedBlockDataset, ShiftGroups, load_manifest, load_metadata
from shift_geometry import BLOCK, TILE, UNIT


def render(img, cx, cy, cos, sin, size=TILE):
    """Planar crop of img centred at pixel-edge position (cx, cy); image right = (cos, sin) in (east, north)."""
    u = np.arange(size) + 0.5 - size / 2
    U, V = np.meshgrid(u, u)
    x0, y0 = int(cx) - size, int(cy) - size
    sub = np.array(img[max(y0, 0):y0 + 2 * size, max(x0, 0):x0 + 2 * size])
    col, row = cx + U * cos + V * sin - 0.5 - max(x0, 0), cy - U * sin + V * cos - 0.5 - max(y0, 0)
    return cv2.remap(sub, col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------------- figures
def figures(args):
    B, out = bs.Boston(args.root), Path(args.out) / 'check'
    out.mkdir(parents=True, exist_ok=True)
    bs.write_manifests(args.root, f'{args.out}/manifests')
    M = [load_manifest(f'{args.out}/manifests/test_{k}.csv') for k in ('grid', 'continuous')]
    pick = [P[(P.case == c) & (P.kind != 'unshifted')].sample(1, random_state=args.seed + c).iloc[0]
            for c in (1, 2, 3, 4) for P in M if ((P.case == c) & (P.kind != 'unshifted')).any()]
    P = pd.DataFrame(pick).reset_index(drop=True)
    for b in ('SY', 'CY'):
        ry, qy = B.years[b]
        ds = bs.BostonShiftedBlocks(P, b, args.root, args.npy, transform=np.asarray, boston=B)
        fig, axes = plt.subplots(len(P), 4, figsize=(12.5, 3.25 * len(P)))
        for i, r in P.iterrows():
            nom = np.array([r.block_x, r.block_y]) * TILE
            px = np.array([r.origin_x, r.origin_y]) + BLOCK / 2 + np.array([r.x_new, r.y_new]) * UNIT      # from labels
            right, down = np.array([r.cos_t, -r.sin_t]), np.array([r.sin_t, r.cos_t])                       # (col, row)
            foot = np.array([px + 128 * (a * right + d * down) for a, d in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            col = SERIES[r.case - 1]

            ax, half = axes[i, 0], 1000
            c0 = (np.array([r.origin_x, r.origin_y]) + BLOCK / 2 + px) / 2
            x0, y0 = (max(0, int(v) - half) for v in c0)
            sub = np.array(ds.mosaic[y0:y0 + 2 * half, x0:x0 + 2 * half])
            ax.imshow(sub, extent=(x0, x0 + sub.shape[1], y0 + sub.shape[0], y0))
            ax.add_patch(Rectangle(nom, BLOCK, BLOCK, fill=False, ec='white', lw=1.5, ls='--'))
            ax.add_patch(Rectangle((r.origin_x, r.origin_y), BLOCK, BLOCK, fill=False, ec='yellow', lw=2))
            ax.add_patch(Polygon(foot, fill=False, ec='red', lw=1.8))
            ax.annotate('', px + 200 * right, px, arrowprops=dict(arrowstyle='->', color='red', lw=1.8))
            ax.plot(*px, 'o', color='red', ms=4)
            ax.set_title(f'{CASE_NAME[r.case]}\n{r.kind}, {r.obs_id}: shift E {r.shift_x_m:+.0f} m, S {r.shift_y_m:+.0f} m',
                         fontsize=8.5, color=INK, loc='left')

            t = ds.tiles(i)
            ax = axes[i, 1]
            ax.imshow(np.vstack([np.hstack(t[:2]), np.hstack(t[2:])]), extent=(-2, 2, 2, -2))
            ax.axhline(0, color='yellow', lw=1); ax.axvline(0, color='yellow', lw=1)
            for k, (x, y) in enumerate(((-1.85, -1.6), (0.15, -1.6), (-1.85, 0.4), (0.15, 0.4)), 1):
                ax.text(x, y, f'p{k}', color='black', fontsize=9, bbox=dict(fc='yellow', ec='none', pad=1.5))
            f = np.array([[r.x_new, r.y_new]] * 4) + np.array([a * right + d * down for a, d in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            ax.add_patch(Polygon(f, fill=False, ec='red', lw=1.8))
            ax.plot(r.x_new, r.y_new, 'o', color='red', ms=5)
            m = max(2, abs(r.x_new) + 1.5, abs(r.y_new) + 1.5)
            ax.set_xlim(-m, m); ax.set_ylim(m, -m); ax.set_facecolor('#dddddd')
            ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec=col, lw=1.2, ls=':'))
            ax.set_title(f"model input {ry}; target (x', y') = ({r.x_new:.2f}, {r.y_new:.2f})\noverlap {r.overlap:.2f}, "
                         f'inside {bool(r.inside)}', fontsize=8.5, color=INK, loc='left')

            axes[i, 2].imshow(ds.uav(i))
            axes[i, 2].set_title(f'query image {qy}\nheading {r.theta:.1f} deg', fontsize=8.5, color=INK, loc='left')
            axes[i, 3].imshow(render(ds.mosaic, *px, r.cos_t, r.sin_t))
            axes[i, 3].set_title(f'{ry} mosaic rendered from the labels\n(must show the same place and rotation)',
                                 fontsize=8.5, color=INK, loc='left')
            for ax in axes[i]:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'Boston-{b}: yellow = shifted reference block, white dashed = original block, red = true position, '
                     'footprint and heading (image right axis), dotted = Case 1 region', fontsize=9.5, y=1.0)
        fig.tight_layout()
        fig.savefig(out / f'shift_examples_{b}.png', dpi=80, bbox_inches='tight')
        plt.close(fig)
        print(f'saved {out}/shift_examples_{b}.png')


# ---------------------------------------------------------------------------------- parity
def parity(args):
    df = load_metadata()
    for name, run in (('E2', 'E2_cached_9189223_best_model'), ('E9', 'E9_9196968_best_model')):
        ref = pd.read_csv(sorted(Path('outputs/test1_models', run).glob('*_grid.csv'))[-1], nrows=4 * args.n,
                          float_precision='round_trip')
        P = ref.loc[:, :'sin_t'].assign(target_path=df.target_path.iloc[ref.row].to_numpy())
        model, prec, info = load_model(name, f'models/released/{name}/best_model.pth')
        with tempfile.TemporaryDirectory() as tmp:
            raw, stats = predict(model, prec, ShiftGroups(ShiftedBlockDataset(P), 4), 4, 4, f'{tmp}/p', 50, {}, lambda *a, **k: None)
        Q = add_predictions(P, raw, info['arch']['mode'])
        print(f'{name} ({prec}, {len(P)} pairs, {stats["pairs_per_s"]} pairs/s): max |difference| from the saved CSV')
        for c in ref.columns[ref.columns.get_loc('pred_x'):]:
            print(f'   {c:28s} {np.abs(Q[c] - ref[c]).max():.2e}   (saved std {ref[c].std():.2e})')


# ---------------------------------------------------------------------------------- convention
ALT = {'boston (theta CCW, y down)': lambda x, y, t: (x, y, t), 'heading mirrored (-theta)': lambda x, y, t: (x, y, -t),
       'heading + 90': lambda x, y, t: (x, y, t + 90), 'heading + 180': lambda x, y, t: (x, y, t + 180),
       'heading - 90': lambda x, y, t: (x, y, t - 90), 'y mirrored': lambda x, y, t: (x, -y, t)}


class Rendered(torch.utils.data.Dataset):
    """Unshifted 90K blocks whose query is a planar crop of the city image, made like a Boston query."""
    n = 1

    def __init__(self, ds, P):
        self.ds, self.P = ds, P

    def __len__(self):
        return len(self.P)

    def __getitem__(self, i):
        r = self.P.iloc[i]
        q = render(self.ds.cities[r.city], r.origin_x + BLOCK / 2 + r.x_new * UNIT, r.origin_y + BLOCK / 2 + r.y_new * UNIT,
                   r.cos_t, r.sin_t)
        return self.ds.patches(i, self.ds.transform(q))[None]


def convention(args):
    df = load_metadata()
    ref = pd.read_csv(sorted(Path('outputs/test1_models/E2_cached_9189223_best_model').glob('*_grid.csv'))[-1],
                      nrows=4 * args.n, float_precision='round_trip')
    ref = ref[ref.d_m == 0].reset_index(drop=True)
    P = ref.loc[:, :'sin_t'].assign(target_path=df.target_path.iloc[ref.row].to_numpy())
    ds = ShiftedBlockDataset(P)
    gray = lambda a: cv2.GaussianBlur(cv2.cvtColor(np.asarray(a), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 3)[8:-8, 8:-8]
    from PIL import Image
    cc = {k: [] for k in ALT}
    for i, r in P.iterrows():
        u = gray(Image.open(ds.uav_path[i]).convert('RGB').resize((TILE, TILE)))
        for k, f in ALT.items():
            x, y, t = f(r.x_new, r.y_new, r.theta)
            q = gray(render(ds.cities[r.city], r.origin_x + BLOCK / 2 + x * UNIT, r.origin_y + BLOCK / 2 + y * UNIT,
                            math.cos(math.radians(t)), math.sin(math.radians(t))))
            cc[k].append(np.corrcoef(u.ravel(), q.ravel())[0, 1])
    print(f'(1) correlation of real 90K UAV images with renders of the city image ({len(P)} test observations)')
    print(pd.DataFrame({k: dict(median=np.median(v), best_of_all=np.mean(np.argmax(list(cc.values()), 0) == j))
                        for j, (k, v) in enumerate(cc.items())}).T.round(3).to_string())

    model, prec, _ = load_model('original', ORIGINAL)
    print('(2) released model on unshifted 90K test blocks')
    for name, g in (('real UAV query', ShiftGroups(ds, 1)), ('planar rendered query', Rendered(ds, P))):
        with tempfile.TemporaryDirectory() as tmp:
            raw, _ = predict(model, prec, g, 32, 4, f'{tmp}/p', 50, {}, lambda *a, **k: None)
        Q = add_predictions(P, raw, None)
        print(f'   {name:22s} position {Q.pos_err_m.mean():6.2f} m   heading mean {Q.head_err_deg.mean():6.2f}  '
              f'median {Q.head_err_deg.median():6.2f} deg')

    print('(3) Boston smoke predictions, unshifted (val + test): mean / median heading error against alternative targets')
    for b in ('SY', 'CY'):
        for m in ('original', 'E9'):
            fs = [Path(args.out) / b / s / m / 'grid.csv' for s in ('val', 'test')]
            if not all(f.exists() for f in fs):
                continue
            Q = pd.concat([pd.read_csv(f) for f in fs])
            Q = Q[Q.kind == 'unshifted']
            pred = np.degrees(np.arctan2(Q.pred_sin, Q.pred_cos))
            e = {k: np.abs((pred - f(0, 0, Q.theta)[2] + 180) % 360 - 180) for k, f in ALT.items() if 'y mir' not in k}
            print(f'   {b} {m:9s}' + '   '.join(f'{k.split(" (")[0]}: {v.mean():.0f}/{v.median():.0f}' for k, v in e.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('check', choices=['figures', 'parity', 'convention'])
    ap.add_argument('--root', default=bs.ROOT)
    ap.add_argument('--npy', default=bs.NPY)
    ap.add_argument('--out', default='outputs/boston_cvgl/smoke')
    ap.add_argument('--n', type=int, default=300, help='Bearing-UAV-90K observations (parity, convention)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    globals()[a.check](a)
