"""A3: a small cross-view adapter trained on frozen DINOv3 features.

A2 showed frozen DINOv3 similarities match the UAV image to its tile far less often than
Bearing-UAV's cross-view-trained descriptor. Here two small MLPs (one for UAV images, one for
satellite tiles) are trained on top of the frozen embeddings, with an InfoNCE loss, so that a UAV
image lands closest to the tile that contains it. DINOv3 itself is not trained.

Training pairs (train split only): for every UAV image, one 2x2 block placed at a random offset
so that the UAV centre lies inside the block (|x'|, |y'| < 1.9 units); the positive is the tile
p1..p4 that contains the centre. Candidates in the loss are the 4 tiles of every block in the
batch, so the 3 other tiles of the same block are hard negatives. Validation-split UAV images
(blocks placed the same way, fixed seed) pick the best epoch by within-block top-1 accuracy.

Then the A2 evaluation: for each Test 1 / A1 CSV, the adapted similarities replace sim1..sim4
(Bearing-UAV's are kept as bsim1..bsim4), written as <out>/dino_<csv name>, ready for
dino_check.py and coverage_head.py.

Leave-one-city-out (--holdout CITY): the adapter is trained and its epoch chosen on the other
three cities only; the evaluation CSVs keep test pairs of the held-out city and validation pairs
of the other three (the coverage head is fit on those), so the held-out city's maps and UAV
images are never seen by the adapter or the head. (Bearing-UAV itself saw all four cities.)

Run from better-uav-cvgl/ (GPU):
  python ood/dino_adapter.py --model facebook/dinov3-vitl16-pretrain-lvd1689m --out outputs/a3_adapter
Outputs: emb_train.pt (frozen embeddings, reused if present), adapter.pt, train_log.txt,
dino_<csv name> for the 4 evaluation CSVs.
"""
import argparse, math, os, sys
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shift_dataset import DATA, CityImages, evaluation_manifest, load_metadata
from shift_geometry import TILE, BLOCK, UNIT, CITY_PX, split_indices, city_of

SIMS = ['sim1', 'sim2', 'sim3', 'sim4']
OFFSETS = [(0, 0), (TILE, 0), (0, TILE), (TILE, TILE)]   # p1..p4: TL, TR, BL, BR of the block
EVAL = [('test', True, 'outputs/test1/shift_20261119_165201_grid.csv'),
        ('test', False, 'outputs/test1/shift_20261119_151202.csv'),
        ('val', True, 'outputs/a1/shift_20261206_113831_grid_val.csv'),
        ('val', False, 'outputs/a1/shift_20261206_114540_val.csv')]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='facebook/dinov3-vitl16-pretrain-lvd1689m')
    ap.add_argument('--pool', choices=['cls', 'mean'], default='cls')
    ap.add_argument('--out', default='outputs/a3_adapter')
    ap.add_argument('--dim', type=int, default=256, help='adapter output dimension')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--train-batch', type=int, default=512, help='UAV images per training step')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch', type=int, default=128, help='images per DINOv3 forward pass')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--holdout', choices=['34bc', '36bc', '37bc', '38bc'],
                    help='leave this city out of training; evaluate on its test pairs only')
    ap.add_argument('--limit', type=int, default=0, help='first N rows / pairs only (smoke test)')
    return ap.parse_args()


# ---------------------------------------------------------------------------------- data
def make_blocks(df, rows, rng):
    """One block per metadata row, placed at a random offset with the UAV centre inside it.
    Returns UAV paths, the 4 tiles (city, x, y) of each block, and the index (0-3) of the tile
    that contains the UAV centre (p1..p4 = TL, TR, BL, BR; y points down)."""
    r = df.iloc[rows]
    px = (r.block_x.to_numpy() + 1) * TILE + r.x_norm.to_numpy() * UNIT   # UAV centre, city pixels
    py = (r.block_y.to_numpy() + 1) * TILE + r.y_norm.to_numpy() * UNIT
    ox, oy = rng.uniform(-1.9, 1.9, len(rows)), rng.uniform(-1.9, 1.9, len(rows))
    nx = np.clip(np.round(px - TILE - UNIT * ox), 0, CITY_PX - BLOCK).astype(int)
    ny = np.clip(np.round(py - TILE - UNIT * oy), 0, CITY_PX - BLOCK).astype(int)
    x, y = (px - (nx + TILE)) / UNIT, (py - (ny + TILE)) / UNIT           # centre in block units
    assert (np.abs(x) < 2).all() and (np.abs(y) < 2).all()
    target = (x >= 0).astype(int) + 2 * (y >= 0).astype(int)
    root = os.path.dirname(os.path.normpath(DATA))
    uav = [os.path.join(root, p[2:]) for p in r.target_path]               # './Bearing_UAV_90K/...'
    city = [city_of(p) for p in r.p1_path]                                 # as in plan()
    tiles = [[(c, int(a) + dx, int(b) + dy) for c, a, b in zip(city, nx, ny)] for dx, dy in OFFSETS]
    return uav, tiles, target


def frozen_embeddings(model, uav, tiles, args, device):
    """Frozen DINOv3 embeddings: U [N, D] for the UAV images, T [N, 4, D] for tiles p1..p4."""
    from dino_scores import Images, embed
    from torchvision import transforms
    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(args.model)
    t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(proc.image_mean, proc.image_std)])
    items = sorted(set(uav)) + sorted(set(sum(tiles, [])))
    index = {it: i for i, it in enumerate(items)}
    print(f'  embedding {len(set(uav))} UAV images and {len(items) - len(set(uav))} tiles', flush=True)
    cities = CityImages(DATA, sorted({c for c, _, _ in tiles[0]}))
    E = embed(model, Images(items, cities, t), args, device)
    U = E[[index[p] for p in uav]]
    T = np.stack([E[[index[it] for it in tiles[k]]] for k in range(4)], axis=1)
    return torch.from_numpy(U), torch.from_numpy(T)


# ---------------------------------------------------------------------------------- adapter
class Adapter(nn.Module):
    def __init__(self, d_in, d):
        super().__init__()
        self.u = nn.Sequential(nn.Linear(d_in, d_in), nn.GELU(), nn.Linear(d_in, d))
        self.t = nn.Sequential(nn.Linear(d_in, d_in), nn.GELU(), nn.Linear(d_in, d))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def uav(self, x):
        return F.normalize(self.u(x), dim=-1)

    def tile(self, x):
        return F.normalize(self.t(x), dim=-1)


@torch.no_grad()
def within_block_accuracy(ad, U, T, target):
    """Fraction of UAV images whose most similar tile among their own 4 is the true tile."""
    s = torch.einsum('nd,nkd->nk', ad.uav(U), ad.tile(T))
    return (s.argmax(1) == target).float().mean().item()


def train_adapter(U, T, target, Uv, Tv, tv, args, device, log):
    torch.manual_seed(args.seed)
    U, T, target, Uv, Tv, tv = (a.to(device) for a in (U, T, target, Uv, Tv, tv))
    ad = Adapter(U.shape[1], args.dim).to(device)
    opt = torch.optim.AdamW(ad.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(U) / args.train_batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    best, best_state = -1.0, None
    log(f'epoch 0: val within-block top-1 {within_block_accuracy(ad, Uv, Tv, tv):.3f} (untrained)')
    for ep in range(1, args.epochs + 1):
        ad.train()
        perm, total = torch.randperm(len(U), device=device), 0.0
        for b in perm.split(args.train_batch):
            u = ad.uav(U[b])                                         # [B, d]
            t = ad.tile(T[b].reshape(-1, T.shape[2]))                # [4B, d]: tiles of every block
            logits = ad.log_scale.exp().clamp(max=100) * u @ t.T     # [B, 4B]
            label = 4 * torch.arange(len(b), device=device) + target[b]
            loss = F.cross_entropy(logits, label)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(b)
        ad.eval()
        acc = within_block_accuracy(ad, Uv, Tv, tv)
        log(f'epoch {ep}: train loss {total / len(U):.4f}   val within-block top-1 {acc:.3f}')
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in ad.state_dict().items()}
    ad.load_state_dict(best_state)
    log(f'best val within-block top-1 {best:.3f}')
    return ad.eval()


# ---------------------------------------------------------------------------------- main
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(f'{args.out}/train_log.txt', 'a')

    def log(msg):
        print(msg, flush=True); logf.write(msg + '\n'); logf.flush()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    from transformers import AutoModel
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    log(f'model {args.model}, pool {args.pool}, on {device}, held-out city: {args.holdout}')
    df = load_metadata()
    df_city = np.array([city_of(p) for p in df.p1_path])

    cache = f'{args.out}/emb_train.pt'
    if os.path.exists(cache):
        U, T, target, Uv, Tv, tv = torch.load(cache).values()
        log(f'loaded frozen embeddings from {cache}')
    else:
        rng = np.random.default_rng(args.seed)
        rows = split_indices(len(df), 'train')
        vrows = split_indices(len(df), 'val')
        if args.holdout:
            rows = [i for i in rows if df_city[i] != args.holdout]
            vrows = [i for i in vrows if df_city[i] != args.holdout]
        if args.limit:
            rows, vrows = rows[:args.limit], vrows[:args.limit]
        log(f'train UAV images: {len(rows)}   val UAV images: {len(vrows)}')
        uav, tiles, target = make_blocks(df, rows, rng)
        U, T = frozen_embeddings(model, uav, tiles, args, device)
        uav, tiles, tv = make_blocks(df, vrows, np.random.default_rng(args.seed + 1))
        Uv, Tv = frozen_embeddings(model, uav, tiles, args, device)
        target, tv = torch.from_numpy(target), torch.from_numpy(tv)
        torch.save(dict(U=U, T=T, target=target, Uv=Uv, Tv=Tv, tv=tv), cache)
        log(f'saved frozen embeddings to {cache}')
    log(f'frozen DINOv3, val within-block top-1 (raw cosine): '
        f'{(torch.einsum("nd,nkd->nk", Uv, Tv).argmax(1) == tv).float().mean().item():.3f}')

    ad = train_adapter(U, T, target, Uv, Tv, tv, args, device, log)
    torch.save(dict(state=ad.state_dict(), args=vars(args)), f'{args.out}/adapter.pt')

    for split, grid, csv in EVAL:
        P = pd.read_csv(csv)
        M = evaluation_manifest(df, split, grid)
        key = ['row', 'origin_x', 'origin_y', 'case']
        if len(P) != len(M) or not (P[key].to_numpy() == M[key].to_numpy()).all():
            raise SystemExit(f'{csv} does not match the {split} manifest (grid={grid})')
        if args.holdout:      # test: held-out city only; val (coverage-head training): the others
            keep = ((P.city == args.holdout) if split == 'test' else (P.city != args.holdout)).to_numpy()
            P, M = P[keep].reset_index(drop=True), M[keep].reset_index(drop=True)
        if args.limit:
            P, M = P.iloc[:args.limit].copy(), M.iloc[:args.limit]
        log(f'{csv}: {len(P)} pairs')
        root = os.path.dirname(os.path.normpath(DATA))
        uav = [os.path.join(root, p[2:]) for p in M.target_path]
        tiles = [[(c, int(x) + dx, int(y) + dy) for c, x, y in zip(M.city, M.origin_x, M.origin_y)]
                 for dx, dy in OFFSETS]
        U_e, T_e = frozen_embeddings(model, uav, tiles, args, device)
        with torch.no_grad():
            u = torch.cat([ad.uav(x.to(device)).cpu() for x in U_e.split(65536)])
            for k, col in enumerate(SIMS):
                t = torch.cat([ad.tile(x.to(device)).cpu() for x in T_e[:, k].split(65536)])
                P['b' + col] = P[col]
                P[col] = (u * t).sum(1).numpy()
        path = f'{args.out}/dino_{os.path.basename(csv)}'
        P.to_csv(path, index=False)
        log(f'saved {path}\n' + P.groupby('case')[['bsim1', 'sim1']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
