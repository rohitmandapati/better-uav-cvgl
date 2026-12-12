"""A2: DINOv3 similarities between the UAV image and the four tiles, for the Test 1 pairs.

Replaces Bearing-UAV's GLUF descriptor with a frozen DINOv3 embedding (CLS token, or with
--pool mean the mean of the patch tokens) and writes a
copy of an eval_shift.py CSV in which sim1..sim4 are the DINOv3 cosine similarities
(Bearing-UAV's originals are kept as bsim1..bsim4). coverage_head.py then runs unchanged on these
CSVs, so its 'max cosine similarity' row is the DINOv3 max similarity. Position errors
(pos_err_m) and the max softmax are still Bearing-UAV's, so risk is measured on the same
predictions as Test 1.

Pairs are rebuilt with shift_dataset.evaluation_manifest (the same plan() as eval_shift.py) and
checked row by row against the CSV. Each distinct UAV image and tile is embedded once.

Run from better-uav-cvgl/ (GPU):
  python ood/dino_scores.py --split test --grid --csv outputs/test1/shift_20261119_165201_grid.csv
Output: <out>/dino_<csv file name>
"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shift_dataset import DATA, CityImages, evaluation_manifest, load_metadata
from shift_geometry import TILE

SIMS = ['sim1', 'sim2', 'sim3', 'sim4']
OFFSETS = [(0, 0), (TILE, 0), (0, TILE), (TILE, TILE)]   # p1..p4: TL, TR, BL, BR of the block


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='eval_shift.py output (test or val split)')
    ap.add_argument('--split', choices=['val', 'test'], required=True)
    ap.add_argument('--grid', action='store_true', help='the CSV is a grid-aligned run')
    ap.add_argument('--model', default='facebook/dinov3-vitl16-pretrain-sat493m')
    ap.add_argument('--pool', choices=['cls', 'mean'], default='cls',
                    help='image embedding: CLS token, or mean of the patch tokens (registers excluded)')
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='first N pairs only (smoke test)')
    ap.add_argument('--out', default='outputs/a2')
    return ap.parse_args()


class Images(Dataset):
    """Item = a UAV image (file path) or a 256 px tile (city, x, y), as a normalized tensor."""

    def __init__(self, items, cities, transform):
        self.items, self.cities, self.t = items, cities, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if isinstance(it, str):
            img = Image.open(it).convert('RGB')
        else:
            city, x, y = it
            img = Image.fromarray(self.cities[city][y:y + TILE, x:x + TILE])
        return self.t(img)


@torch.no_grad()
def embed(model, ds, args, device):
    out = []
    for x in DataLoader(ds, batch_size=args.batch, num_workers=args.workers):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            z = model(pixel_values=x.to(device)).last_hidden_state   # [CLS, registers, patches]
        if args.pool == 'cls':
            h = z[:, 0]
        else:
            h = z[:, 1 + getattr(model.config, 'num_register_tokens', 0):].float().mean(1)
        out.append(torch.nn.functional.normalize(h.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def main():
    args = parse_args()
    P = pd.read_csv(args.csv)
    M = evaluation_manifest(load_metadata(), args.split, args.grid)
    key = ['row', 'origin_x', 'origin_y', 'case']
    if len(P) != len(M) or not (P[key].to_numpy() == M[key].to_numpy()).all():
        raise SystemExit(f'{args.csv} does not match the {args.split} manifest (grid={args.grid})')
    if args.limit:
        P, M = P.iloc[:args.limit].copy(), M.iloc[:args.limit]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    proc = AutoImageProcessor.from_pretrained(args.model)
    t = transforms.Compose([transforms.ToTensor(),
                            transforms.Normalize(proc.image_mean, proc.image_std)])
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    root = os.path.dirname(os.path.normpath(DATA))
    uav = [os.path.join(root, p[2:]) for p in M.target_path]          # './Bearing_UAV_90K/...'
    tiles = [[(c, int(x) + dx, int(y) + dy) for c, x, y in zip(M.city, M.origin_x, M.origin_y)]
             for dx, dy in OFFSETS]
    items = sorted(set(uav)) + sorted(set(sum(tiles, [])))
    index = {it: i for i, it in enumerate(items)}
    print(f'{len(P)} pairs: {len(set(uav))} UAV images, {len(items) - len(set(uav))} tiles, '
          f'model {args.model}, pool {args.pool}, on {device}')
    E = embed(model, Images(items, CityImages(DATA, sorted(set(M.city))), t), args, device)

    u = E[[index[p] for p in uav]]
    for k, col in enumerate(SIMS):
        P['b' + col] = P[col]
        P[col] = (u * E[[index[it] for it in tiles[k]]]).sum(1)

    os.makedirs(args.out, exist_ok=True)
    path = f'{args.out}/dino_{os.path.basename(args.csv)}'
    P.to_csv(path, index=False)
    print(f'saved {path}')
    print(P.groupby('case')[['bsim1', 'sim1']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
