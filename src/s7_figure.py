"""S7 summary figure: thumbnails of the second views for one pair, then per-variant medians (bootstrap 95% CI) of
AbsRel, view-1 confidence and depth change vs F(I, J).

python src/s7_figure.py --results outputs/S7/results_chess.csv --tag chess
--paper: bar charts only (no thumbnails, no title; the paper shows the examples in a separate figure), drawn at
paper size and saved as s7_summary_<tag>_paper.{pdf,png}.
--dup_from outputs/S10/results_5scenes_v2.csv: drop pairs whose two frames are identical (dup_frame, fix_v2.py).
--cluster: bootstrap over moments (scene, seq, i // 30). Also writes s7_table_<tag>.csv (Table 2 numbers, with the
share of pairs worse than F(I,I) and the change of AbsRel relative to F(I,I) with 95% CI).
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

NAMES = dict(real='real J', self='I itself', mirror='mirrored I', crop='zoomed crop of I', other='other scene',
             grey='grey image')
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S7', 'results_chess.csv'))
ap.add_argument('--tag', default='chess')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--paper', action='store_true')
ap.add_argument('--dup_from', default=None)
ap.add_argument('--cluster', action='store_true')
ap.add_argument('--thumbs', default=None, help='paper mode: scene,seq,i,j[,other_key] -> thumbnails of the second views '
                'next to the bars of the left panel (I, J of this pair; other scene from the S7 row --thumb_other)')
ap.add_argument('--thumb_other', default='real_chess_6_70_88__nan')
ap.add_argument('--height', type=float, default=2.3)
a = ap.parse_args()
d = pd.read_csv(a.results)
rng = np.random.default_rng(a.seed)
if a.dup_from:
    v2 = pd.read_csv(a.dup_from)
    dk = set(zip(v2[v2.dup_frame].scene, v2[v2.dup_frame].seq, v2[v2.dup_frame].i, v2[v2.dup_frame].j))
    isdup = np.array([k in dk for k in zip(d.scene, d.seq, d.i, d.j)])
    print('duplicate-frame pairs dropped:', int(isdup.sum()))
    d = d[~isdup].reset_index(drop=True)
MOM = (d.scene.astype(str) + '_' + d.seq.astype(str) + '_' + (d.i // 30).astype(str)).values


def ci(x):
    ok = np.isfinite(x)
    x = x[ok]
    if a.cluster:
        _, inv = np.unique(MOM[ok], return_inverse=True)
        G = [x[inv == k] for k in range(inv.max() + 1)]
        b = np.array([np.median(np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))])) for _ in range(2000)])
    else:
        b = np.median(rng.choice(x, (2000, len(x))), axis=1)
    return np.median(x), np.percentile(b, 2.5), np.percentile(b, 97.5)


r0 = d.iloc[(d.baseline_cm - 20).abs().argmin()]
I = read_rgb(r0.scene, int(r0.seq), int(r0.i))
osc, oseq, oi = r0.other.split('/')
thumbs = dict(real=read_rgb(r0.scene, int(r0.seq), int(r0.j)), self=I, mirror=I[:, ::-1], crop=crop_shift(I),
              other=read_rgb(osc, int(oseq), int(oi)), grey=np.full_like(I, 128))
if a.paper:
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
    fig, axs = plt.subplots(1, 3, figsize=(7.1, a.height), constrained_layout=True)
else:
    fig = plt.figure(figsize=(18, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 7, height_ratios=[1, 1.9])
    ax0 = fig.add_subplot(gs[0, 0]); ax0.imshow(cv2.resize(I, (320, 240))); ax0.set_title('Image I (kept)')
    ax0.axis('off')
    for k, v in enumerate(VARIANTS):
        ax = fig.add_subplot(gs[0, k + 1]); ax.imshow(cv2.resize(thumbs[v], (320, 240)))
        ax.set_title(f'second view: {NAMES[v]}', fontsize=10); ax.axis('off')
rows = []
for c, (metric, title) in enumerate([('absrel', 'Depth error of I (AbsRel)'), ('conf', 'DUSt3R confidence (view 1)'),
                                     ('change', 'Depth change vs real J')]):
    if a.paper:
        ax = axs[c]
    else:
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
        ax.text(m[k, 2], k, f' {m[k, 0]:.2f}' if metric == 'conf' else f' {m[k, 0]:.3f}', va='center',
                fontsize=6.5 if a.paper else 9)
        rows.append(dict(metric=metric, variant=v, median=m[k, 0], ci_lo=m[k, 1], ci_hi=m[k, 2]))
if a.paper:
    for ax in axs:
        ax.set_xlim(0, ax.get_xlim()[1] * 1.22)
    if a.thumbs:
        from matplotlib.offsetbox import OffsetImage, AnnotationBbox
        sc, sq, ti, tj = a.thumbs.split(',')
        TI = read_rgb(sc, int(sq), int(ti))
        ro = d.set_index('key').loc[a.thumb_other] if 'key' in d.columns else r0
        o1, o2, o3 = ro.other.split('/')
        T = dict(real=read_rgb(sc, int(sq), int(tj)), self=TI, mirror=TI[:, ::-1], crop=crop_shift(TI),
                 other=read_rgb(o1, int(o2), int(o3)), grey=np.full_like(TI, 128))
        ax = axs[0]
        ax.tick_params(axis='y', pad=31)
        for k, v in enumerate(VARIANTS):
            ab = AnnotationBbox(OffsetImage(cv2.resize(T[v], (160, 120)), zoom=0.17), (0, k),
                                xycoords=('axes fraction', 'data'), xybox=(-16, 0), boxcoords='offset points',
                                frameon=False, box_alignment=(0.5, 0.5), annotation_clip=False)
            ax.add_artist(ab)
    for ax in axs[1:2]:
        ax.set_yticklabels([])
else:
    fig.suptitle(f'S7: what if the second photo carries no real geometry? ({len(d)} pairs, {", ".join(d.scene.unique())}; '
                 f'medians, 95% CI)', fontsize=14)

out = os.path.join(ROOT, 'outputs', 'S7')
if a.paper:
    for ext in ('pdf', 'png'):
        plt.savefig(os.path.join(out, f's7_summary_{a.tag}_paper.{ext}'), dpi=300)
else:
    plt.savefig(os.path.join(out, f's7_summary_{a.tag}.png'), dpi=100)
pd.DataFrame(rows).to_csv(os.path.join(out, f's7_summary_{a.tag}.csv'), index=False, float_format='%.5g')
print(pd.DataFrame(rows).pivot(index='variant', columns='metric', values='median').reindex(VARIANTS).round(4))
# Table 2 numbers: AbsRel, view-1 confidence, share worse than F(I,I), AbsRel change vs F(I,I) (negative = lower)
tab = []
for v in VARIANTS:
    dlt = (d[f'absrel_{v}'] - d.absrel_self).values
    m, lo, hi = ci(dlt)
    tab.append(dict(variant=v, n=len(d), absrel=d[f'absrel_{v}'].median(), conf=d[f'conf_{v}'].median(),
                    worse_than_I=(dlt > 0).mean(), d_absrel_vs_self=m, d_lo=lo, d_hi=hi,
                    rel_change_ratio_of_medians=d[f'absrel_{v}'].median() / d.absrel_self.median() - 1))
tab = pd.DataFrame(tab)
tab.to_csv(os.path.join(out, f's7_table_{a.tag}.csv'), index=False, float_format='%.5g')
print(tab.round(4).to_string(index=False))
