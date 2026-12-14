"""Leave-one-city-out reference: restrict an A2/A3 output folder to the pairs a --holdout run uses.

Test CSVs keep only the held-out city; validation CSVs (coverage-head training) keep only the
other three, exactly as dino_adapter.py --holdout does, so a model trained on all four cities
can be scored on the same pairs.

Run from better-uav-cvgl/ (CPU, seconds):
  python ood/city_subset.py --city 34bc --src outputs/a3_adapter --out outputs/a3_loco_34bc/ref_allcities
"""
import argparse, os
import pandas as pd

NAMES = ['dino_shift_20261119_165201_grid.csv', 'dino_shift_20261119_151202.csv',          # test
         'dino_shift_20261206_113831_grid_val.csv', 'dino_shift_20261206_114540_val.csv']  # val

ap = argparse.ArgumentParser()
ap.add_argument('--city', required=True, choices=['34bc', '36bc', '37bc', '38bc'])
ap.add_argument('--src', required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
for name in NAMES:
    P = pd.read_csv(f'{args.src}/{name}')
    P = P[P.city != args.city] if name.endswith('_val.csv') else P[P.city == args.city]
    P.to_csv(f'{args.out}/{name}', index=False)
    print(f'{args.out}/{name}: {len(P)} pairs, cities {sorted(P.city.unique())}')
