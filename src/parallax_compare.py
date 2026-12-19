"""Compare 7-Scenes and phone pairs on relative baseline = GT baseline / median GT depth of image I.

python src/parallax_compare.py -> outputs/phone/parallax_compare.{csv,png,pdf}, outputs/phone/depth_I_7scenes.csv (cache)
Reason: the phone desk scene is ~0.7 m away, 7-Scenes ~1.5-3 m, so the same baseline in cm gives more parallax on
the phone. Relative baseline is the quantity that sets parallax.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT

ap = argparse.ArgumentParser()
ap.add_argument('--s4', default=os.path.join(ROOT, 'outputs', 'S4', 'results.csv'))
ap.add_argument('--phone', default=os.path.join(ROOT, 'outputs', 'phone', 'results.csv'))
ap.add_argument('--bins', default='0,0.5,1.5,5,15,100')  # relative baseline, % of median depth
ap.add_argument('--nboot', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--exclude_dup', action='store_true', help='drop 7-Scenes pairs with identical frames (fix_v2.py)')
ap.add_argument('--tag', default='', help='suffix for output files, e.g. _5scenes')
ap.add_argument('--paper', action='store_true', help='7.1 x 2.6 in, 8 pt text, for a full-width paper figure '
                '(saved as parallax_compare<tag>_paper.pdf/png)')
args = ap.parse_args()
out = os.path.join(ROOT, 'outputs', 'phone')
rng = np.random.default_rng(args.seed)
edges = [float(x) for x in args.bins.split(',')]
labels = [f'{a:g}-{b:g}' if b < 100 else f'>{a:g}' for a, b in zip(edges[:-1], edges[1:])]

# 7-Scenes: real pairs without pose jumps (as in S5), median GT depth of I
s4 = pd.read_csv(args.s4)
s4 = s4[(s4.kind == 'real') & (~s4.pose_jump.astype(bool))].copy()
if args.exclude_dup:
    print('7-Scenes duplicate-frame pairs dropped:', int(s4.dup_frame.sum()))
    s4 = s4[~s4.dup_frame.astype(bool)]
cache = os.path.join(out, 'depth_I_7scenes.csv')
dI = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=['scene', 'seq', 'i', 'depth_I'])
fr = s4[['scene', 'seq', 'i']].drop_duplicates().merge(dI, on=['scene', 'seq', 'i'], how='left')
miss = fr[fr.depth_I.isna()]
if len(miss):  # compute only frames not in the cache yet
    from depth_eval import gt_512
    new = miss.assign(depth_I=[float(np.nanmedian(gt_512(r.scene, int(r.seq), int(r.i)))) for r in miss.itertuples()])
    dI = pd.concat([dI, new], ignore_index=True)
    dI.to_csv(cache, index=False)
    print(f'depth cache: added {len(new)} frames')
s4 = s4.merge(dI, on=['scene', 'seq', 'i'], how='left')
s4['moment'] = s4.scene + s4.seq.astype(str) + '_' + (s4.i // 30).astype(str)
s4['data'] = f'7-Scenes ({s4.scene.nunique()} scenes)'

# phone: median high-confidence LiDAR depth of I
ph = pd.read_csv(args.phone)
from phone_data import Recording
recs = {r: Recording(r) for r in ph.rec.unique()}
ph['depth_I'] = [float(np.nanmedian(recs[r.rec].depth512(int(r.i)))) for r in ph.itertuples()]
ph['moment'] = ph.rec + '_' + (ph.i // 30).astype(str)
ph['data'] = 'iPhone LiDAR, ' + ph.scene

cols = ['data', 'moment', 'baseline_cm', 'depth_I', 'gain_I', 'absrel_II', 'absrel_IJ']
df = pd.concat([s4[cols], ph[cols]], ignore_index=True)
df['rel_baseline_pct'] = df.baseline_cm / (df.depth_I * 100) * 100
df['rbin'] = pd.cut(df.rel_baseline_pct, edges, labels=labels, right=False).astype(str)


def cboot(g):
    groups = [x.gain_I.to_numpy() for _, x in g.groupby('moment')]
    bs = [np.median(np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))]))
          for _ in range(args.nboot)]
    return np.percentile(bs, [2.5, 97.5])


rows = []
for (d, b), g in df.groupby(['data', 'rbin']):
    lo, hi = cboot(g)
    rows.append(dict(data=d, rel_baseline=b, n=len(g), moments=g.moment.nunique(), gain=g.gain_I.median(),
                     gain_lo=lo, gain_hi=hi, pct_err=100 * g.gain_I.median() / g.absrel_II.median(),
                     absrel_II=g.absrel_II.median(), baseline_cm=g.baseline_cm.median(), depth_m=g.depth_I.median()))
res = pd.DataFrame(rows)
res['order'] = res.rel_baseline.map({l: k for k, l in enumerate(labels)})
res = res.sort_values(['data', 'order']).drop(columns='order')
res.to_csv(os.path.join(out, f'parallax_compare{args.tag}.csv'), index=False)

if args.paper:
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7) if args.paper else (12, 4.3))
for k, (d, g) in enumerate(res.groupby('data', sort=False)):
    x = np.array([labels.index(b) for b in g.rel_baseline]) + 0.08 * (k - 1)
    ax[0].errorbar(x, g.gain, yerr=[g.gain - g.gain_lo, g.gain_hi - g.gain], marker='osD^'[k], capsize=3, label=d)
    ax[1].plot(x, g.pct_err, marker='osD^'[k], label=d)
for a, t in zip(ax, ['stereo gain (median, 95% CI)' if args.paper else
                     'stereo gain (median, cluster-bootstrap 95% CI)', 'gain as % of single-view error']):
    a.set_xticks(range(len(labels)), labels); a.set_xlabel('relative baseline: baseline / scene depth (%)')
    a.set_ylabel(t); a.axhline(0, color='k', lw=0.8); a.legend(fontsize=7 if args.paper else 8)
ax[0].set_title('A. Gain vs relative baseline'); ax[1].set_title('B. Share of the error removed')
fig.tight_layout()
name = f'parallax_compare{args.tag}' + ('_paper' if args.paper else '')
fig.savefig(os.path.join(out, name + '.png'), dpi=300 if args.paper else 120); fig.savefig(os.path.join(out, name + '.pdf'))
pd.set_option('display.width', 200)
print(df.groupby('data').depth_I.median().round(2).to_string())
print(res.round(4).to_string(index=False))
