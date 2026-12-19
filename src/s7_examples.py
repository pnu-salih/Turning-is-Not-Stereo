"""S7 example strip for the paper: image I and the six second views used in S7, for one pair of outputs/S7/results.csv.
Titles show the AbsRel of view-1 depth (of I) read from that CSV row, so no model run is needed.

python src/s7_examples.py --key real_chess_6_70_88__nan
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT
from depth_eval import read_rgb
from s7_counterfactual import crop_shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S7', 'results.csv'))
    ap.add_argument('--key', default='real_chess_6_70_88__nan')
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S7', 'examples_paper'))
    a = ap.parse_args()

    r = pd.read_csv(a.results).set_index('key').loc[a.key]
    I = read_rgb(r.scene, int(r.seq), int(r.i))
    osc, oseq, oi = r.other.split('/')
    X = [('$I$ (view 1)', I, None),
         (f'real $J$ ({r.baseline_cm:.0f} cm)', read_rgb(r.scene, int(r.seq), int(r.j)), 'real'),
         ('$I$ itself', I, 'self'),
         ('mirrored $I$', I[:, ::-1], 'mirror'),
         ('zoomed crop of $I$', crop_shift(I), 'crop'),
         ('other scene', read_rgb(osc, int(oseq), int(oi)), 'other'),
         ('grey image', np.full_like(I, 128), 'grey')]

    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7})
    fig, ax = plt.subplots(1, 7, figsize=(7.1, 1.05))
    for k, (t, im, v) in enumerate(X):
        ax[k].imshow(im)
        ax[k].set_xticks([]); ax[k].set_yticks([])
        sub = '' if v is None else f'\nAbsRel {r["absrel_" + v]:.3f}'
        ax[k].set_title(t + sub, pad=2)
        for s in ax[k].spines.values():
            s.set_color('#c0392b' if k == 0 else '0.6')
            s.set_linewidth(1.2 if k == 0 else 0.5)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.70, bottom=0.02, wspace=0.06)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=300)
    print(a.key, r.scene, r.seq, r.i, r.j, f'{r.baseline_cm:.1f} cm', 'other =', r.other,
          {v: round(r['absrel_' + v], 4) for v in ['real', 'self', 'mirror', 'crop', 'other', 'grey']})


if __name__ == '__main__':
    main()
