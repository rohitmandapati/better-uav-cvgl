
import sys

import numpy as np

import pandas as pd



for path in sys.argv[1:]:

    P = pd.read_csv(path)

    P = P[P.case <= 2]

    true = (P.x_new >= 0).astype(int) + 2 * (P.y_new >= 0).astype(int)

    print(f'== {path}   in-block pairs: {len(P)}')

    for name, cols in [('Bearing-UAV (VGG)', ['bsim1', 'bsim2', 'bsim3', 'bsim4']),

                       ('DINOv3', ['sim1', 'sim2', 'sim3', 'sim4'])]:

        best = np.argmax(P[cols].to_numpy(), axis=1)

        hit = best == true.to_numpy()

        by_case = ', '.join(f'Case {c}: {hit[P.case.to_numpy() == c].mean():.1%}' for c in (1, 2))

        print(f'  {name:18s} top-1 tile = true tile: {hit.mean():.1%}   ({by_case})')

