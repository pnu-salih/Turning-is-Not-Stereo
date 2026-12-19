"""Paper version of the S8 figure ("Does DUSt3R know?"), drawn at paper size.

A: AUROC per signal with 95% CI, read from the s8_knows.py output (default tau); 0.5 = chance.
B: median view-1 confidence of F(I,J) per baseline bin, for pairs the second view helped vs did not help (gain < tau),
   bootstrap 95% CI.
C: DUSt3R's estimated motion |t|/med(d) vs the GT motion in the same unit, GT baseline / median GT depth of I
   (cached in outputs/phone/depth_I_7scenes.csv, missing frames computed with depth_eval.gt_512), coloured by
   the same label; dashed line = perfect estimate.
Same pair filter as s8_knows.py (--exclude_pose_jump, dropna on the signal columns).

python src/s8_paper_figure.py --results outputs/S10/results_5scenes.csv --auroc outputs/S10/S8/auroc_5scenes.csv
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
LABELS = {'low_conf': 'Confidence, view 1', 'low_conf2': 'Confidence, view 2', 'conf_drop': 'Confidence drop',
          'order_agree': 'Pair-order agreement', 'small_motion': 'Estimated motion',
          'gt_small_baseline': 'GT baseline, cm (ref.)', 'gt_small_rel_baseline': 'GT baseline / depth (ref.)'}
BINS = ['0-1', '1-3', '3-10', '10-30', '>30']
BIN_LAB = ['<1', '1-3', '3-10', '10-30', '>30']
C_HELP, C_LOW = '#1f77b4', '#d62728'

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S10', 'results_5scenes.csv'))
ap.add_argument('--auroc', default=os.path.join(ROOT, 'outputs', 'S10', 'S8', 'auroc_5scenes.csv'))
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--gric', default=None, help='s12_know_extra.py auroc_taus_rel.csv with a classical_HF row: adds a '
                'classical GRIC bar (tau_default, lo, hi) to panel A as a reference')
ap.add_argument('--exclude_dup', action='store_true', help='drop pairs with identical frames (as s8_knows.py)')
ap.add_argument('--cluster', action='store_true', help='panel B: cluster bootstrap over moments (scene, seq, i // 30)')
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S10', 'S8', 's8_5scenes_paper'))
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

au = pd.read_csv(a.auroc)
au = au[au.tau_is_default].set_index('signal')
if a.gric:
    g = pd.read_csv(a.gric).set_index('signal').loc['classical_HF']
    au.loc['gt_gric', ['auroc', 'ci_lo', 'ci_hi']] = [g.tau_default, g.lo, g.hi]
    LABELS['gt_gric'] = 'Classical GRIC, SIFT (ref.)'
    print(f'GRIC AUROC {g.tau_default:.3f} [{g.lo:.3f}, {g.hi:.3f}]')
tau = float(au.tau.dropna().iloc[0])
d = pd.read_csv(a.results)
real = d[(d.kind == 'real') & (d.pose_jump != True)]  # noqa: E712
if a.exclude_dup:
    real = real[~real.dup_frame.astype(bool)]
real = real.dropna(subset=['gain_I', 'conf_IJ', 'conf2_IJ', 'conf_II', 'order_disagree', 't_rel_est'])
low = (real.gain_I < tau).values
assert len(real) == int(au.n.dropna().iloc[0]) and low.sum() == int(au.n_low_gain.dropna().iloc[0]), 'filter differs from s8_knows'
print(f'{len(real)} pairs, tau {tau}, low gain {low.sum()}')

# median GT depth of I (m), same cache as parallax_compare.py
cache = os.path.join(ROOT, 'outputs', 'phone', 'depth_I_7scenes.csv')
dI = pd.read_csv(cache)
fr = real[['scene', 'seq', 'i']].drop_duplicates().merge(dI, on=['scene', 'seq', 'i'], how='left')
miss = fr[fr.depth_I.isna()]
if len(miss):  # compute only frames not in the cache yet
    from depth_eval import gt_512
    new = miss.assign(depth_I=[float(np.nanmedian(gt_512(r.scene, int(r.seq), int(r.i)))) for r in miss.itertuples()])
    dI = pd.concat([dI, new], ignore_index=True)
    dI.to_csv(cache, index=False)
    print(f'depth cache: added {len(new)} frames')
real = real.merge(dI, on=['scene', 'seq', 'i'], how='left', validate='many_to_one')
assert real.depth_I.notna().all() and len(real) == len(low)
real['t_rel_gt'] = real.baseline_cm / 100 / real.depth_I
real['moment'] = real.scene.astype(str) + '_' + real.seq.astype(str) + '_' + (real.i // 30).astype(str)
r_est = real.t_rel_est / real.t_rel_gt
print(f'est/GT motion ratio: median {r_est.median():.2f}, IQR {r_est.quantile(.25):.2f}-{r_est.quantile(.75):.2f}; '
      f'Spearman {real.t_rel_est.corr(real.t_rel_gt, method="spearman"):.2f}')

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5})
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))

# A: AUROC bars
A = ax[0]
order = list(LABELS)
y = np.arange(len(order))[::-1]
for yy, k in zip(y, order):
    r = au.loc[k]
    col = '0.6' if k.startswith('gt_') else (C_LOW if r.auroc < 0.5 else '#2ca02c')
    A.barh(yy, r.auroc - 0.5, left=0.5, color=col, alpha=0.85, height=0.65,
           hatch='///' if k.startswith('gt_') else None, edgecolor='white' if k.startswith('gt_') else None)
    A.errorbar(r.auroc, yy, xerr=[[r.auroc - r.ci_lo], [r.ci_hi - r.auroc]], fmt='none', color='k', capsize=2, lw=0.8)
    A.text(r.ci_hi + 0.015 if r.auroc >= 0.5 else r.ci_lo - 0.015, yy, f'{r.auroc:.2f}', va='center',
           ha='left' if r.auroc >= 0.5 else 'right', fontsize=7)
A.axvline(0.5, color='k', lw=0.8)
A.set_yticks(y); A.set_yticklabels([LABELS[k] for k in order])
A.set_xlim(0.12, 0.95); A.set_xlabel('AUROC (0.5 = chance)')
A.text(0.48, -0.95, 'wrong way', ha='right', fontsize=6.5, color=C_LOW)
A.text(0.52, -0.95, 'detects', ha='left', fontsize=6.5, color='#2ca02c')
A.set_ylim(-1.3, len(order) - 0.5)
A.set_title('A. Which signal finds\nlow-gain pairs?')

# B: confidence per baseline bin, helped vs not
B = ax[1]
x = np.arange(len(BINS))
for grp, col, lab, dx in [(False, C_HELP, 'gain $\\geq\\tau$', -0.08), (True, C_LOW, 'low gain ($G<\\tau$)', 0.08)]:
    med, lo, hi = [], [], []
    for b in BINS:
        sel = (real.bbin.values == b) & (low == grp)
        v = real.conf_IJ.values[sel]
        if a.cluster:
            mom = real.moment.values[sel]
            groups_ = [v[mom == m] for m in np.unique(mom)]
            bs = np.array([np.median(np.concatenate([groups_[k] for k in rng.integers(0, len(groups_), len(groups_))]))
                           for _ in range(1000)])
        else:
            bs = np.median(rng.choice(v, (1000, len(v))), axis=1)
        med.append(np.median(v)); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
        print(f'B {lab:16s} {b:6s} n={len(v):4d} median conf {np.median(v):.2f}')
    med, lo, hi = map(np.array, (med, lo, hi))
    B.errorbar(x + dx, med, yerr=[med - lo, hi - med], color=col, marker='o', ms=3.5, lw=1.2, capsize=2, label=lab)
B.set_xticks(x); B.set_xticklabels(BIN_LAB); B.set_xlabel('GT baseline (cm)')
B.set_ylabel('mean confidence of $F(I,J)$'); B.set_ylim(1.6, 8.4)
B.legend(loc='lower right', frameon=False, fontsize=6.5)
B.set_title('B. Confidence per\nbaseline bin')

# C: estimated motion vs GT baseline
C = ax[2]
for grp, col, lab in [(True, C_LOW, 'low gain ($G<\\tau$)'), (False, C_HELP, 'gain $\\geq\\tau$')]:
    m = low == grp
    C.scatter(real.t_rel_gt.values[m], real.t_rel_est.values[m], s=1.5, color=col, alpha=0.4, lw=0,
              label=lab, rasterized=True)
C.set_xscale('log'); C.set_yscale('log')
pos = real.t_rel_gt > 0  # 2 pairs have GT baseline exactly 0: not drawable on a log axis
print(f'panel C: {(~pos).sum()} pairs with zero GT baseline not shown')
lim = [min(real.t_rel_gt[pos].min(), real.t_rel_est.min()) / 1.5, max(real.t_rel_gt.max(), real.t_rel_est.max()) * 1.5]
C.plot(lim, lim, 'k--', lw=0.8, label='perfect estimate')
C.set_xlim(lim); C.set_ylim(lim)
C.set_xlabel('true motion (% of depth)'); C.set_ylabel('DUSt3R motion (% of depth)')
pct = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v * 100:g}%')
for axis in (C.xaxis, C.yaxis):
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=6)); axis.set_major_formatter(pct)
C.set_xticks([1e-4, 1e-2, 1])
C.legend(loc='upper left', frameon=False, markerscale=5, handlelength=1.0, borderaxespad=0.2,
         fontsize=6.5, labelspacing=0.3)
C.set_title('C. Camera motion: DUSt3R\nvs truth (same unit)')
fig.tight_layout(w_pad=0.8)
for ext in ('pdf', 'png'):
    fig.savefig(f'{a.out}.{ext}', dpi=300)
print('saved', a.out)
