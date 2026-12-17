"""S7 summary figure: thumbnails of the second views for one pair, then per-variant medians (bootstrap 95% CI) of
AbsRel, view-1 confidence and depth change vs F(I, J).

python src/s7_figure.py --results outputs/S7/results_chess.csv --tag chess
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT
from depth_eval import read_rgb
from s7_counterfactual import VARIANTS, crop_shift

NAMES = dict(real='real J', self='I itself', mirror='mirrored I', crop='zoomed crop of I', other='other room',
             grey='grey image')
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S7', 'results_chess.csv'))
ap.add_argument('--tag', default='chess')
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
d = pd.read_csv(a.results)
rng = np.random.default_rng(a.seed)


def ci(x):
    x = x[np.isfinite(x)]
    b = np.median(rng.choice(x, (2000, len(x))), axis=1)
    return np.median(x), np.percentile(b, 2.5), np.percentile(b, 97.5)


r0 = d.iloc[(d.baseline_cm - 20).abs().argmin()]
I = read_rgb(r0.scene, int(r0.seq), int(r0.i))
osc, oseq, oi = r0.other.split('/')
thumbs = dict(real=read_rgb(r0.scene, int(r0.seq), int(r0.j)), self=I, mirror=I[:, ::-1], crop=crop_shift(I),
              other=read_rgb(osc, int(oseq), int(oi)), grey=np.full_like(I, 128))
fig = plt.figure(figsize=(18, 10), constrained_layout=True)
gs = fig.add_gridspec(2, 7, height_ratios=[1, 1.9])
ax0 = fig.add_subplot(gs[0, 0]); ax0.imshow(cv2.resize(I, (320, 240))); ax0.set_title('Image I (kept)'); ax0.axis('off')
for k, v in enumerate(VARIANTS):
    ax = fig.add_subplot(gs[0, k + 1]); ax.imshow(cv2.resize(thumbs[v], (320, 240)))
    ax.set_title(f'second view: {NAMES[v]}', fontsize=10); ax.axis('off')
rows = []
for c, (metric, title) in enumerate([('absrel', 'Depth error of I (AbsRel)'), ('conf', 'DUSt3R confidence (view 1)'),
                                     ('change', 'Depth change vs real J')]):
    ax = fig.add_subplot(gs[1, c * 2 + (1 if c else 0):c * 2 + 2 + (1 if c else 0)] if c else gs[1, 0:3])
    vs = VARIANTS if metric != 'change' else VARIANTS[1:]
    st = [ci(d[f'{metric}_{v}'].values) for v in vs]
    y = np.arange(len(vs))
    m = np.array(st)
    ax.barh(y, m[:, 0], color=['C0' if v == 'real' else 'C1' if v == 'self' else 'C3' for v in vs], alpha=0.8)
    ax.errorbar(m[:, 0], y, xerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], fmt='none', color='k', capsize=3)
    ax.set_yticks(y); ax.set_yticklabels([NAMES[v] for v in vs]); ax.invert_yaxis()
    ax.set_title(title)
    for k, v in enumerate(vs):
        ax.text(m[k, 2], k, f' {m[k, 0]:.3f}', va='center', fontsize=9)
        rows.append(dict(metric=metric, variant=v, median=m[k, 0], ci_lo=m[k, 1], ci_hi=m[k, 2]))
fig.suptitle(f'S7: what if the second photo carries no real geometry? ({len(d)} pairs, {", ".join(d.scene.unique())}; '
             f'medians, 95% CI)', fontsize=14)

out = os.path.join(ROOT, 'outputs', 'S7')
plt.savefig(os.path.join(out, f's7_summary_{a.tag}.png'), dpi=100)
pd.DataFrame(rows).to_csv(os.path.join(out, f's7_summary_{a.tag}.csv'), index=False, float_format='%.5g')
print(pd.DataFrame(rows).pivot(index='variant', columns='metric', values='median').reindex(VARIANTS).round(4))
