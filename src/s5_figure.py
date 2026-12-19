"""S5: main figure. Stereo gain vs camera baseline (median + bootstrap 95% CI), split by rotation; AbsRel with and
without the second view; confidence; pose errors of DUSt3R vs classical SIFT+E (S6). Synthetic pure-rotation pairs
are drawn as a separate "0 cm" group.

python src/s5_figure.py --results outputs/S4/results.csv --classical outputs/S6/classical.csv --out outputs/S5 --tag all
--paper: same panels and numbers, drawn at paper size (7.1 in wide), no suptitle, saved as main_figure_<tag>_paper.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BINS = ['0-1', '1-3', '3-10', '10-30', '>30']
XL = ['0\n(synth)', '<1', '1-3', '3-10', '10-30', '>30']

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S4', 'results.csv'))
ap.add_argument('--classical', default=os.path.join(ROOT, 'outputs', 'S6', 'classical.csv'))
ap.add_argument('--scenes', nargs='+', default=None)
ap.add_argument('--exclude_pose_jump', action='store_true')
ap.add_argument('--n_boot', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--tag', default='all')
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S5'))
ap.add_argument('--paper', action='store_true')
ap.add_argument('--exclude_dup', action='store_true', help='drop real pairs with identical frames (dup_frame, fix_v2.py)')
ap.add_argument('--cluster', action='store_true',
                help='cluster bootstrap over moments (scene, seq, i // 30): pairs from the same second are not independent')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)
P = a.paper
LFS = 6.3 if P else 9          # legend font size
if P:
    plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8, 'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8,
                         'axes.labelsize': 7.5})

d = pd.read_csv(a.results)
if a.scenes:
    d = d[d.scene.isin(a.scenes)]
if a.exclude_pose_jump:
    d = d[~((d.kind == 'real') & (d.pose_jump == True))]  # noqa: E712
if a.exclude_dup:
    print('duplicate-frame pairs dropped:', int(d.dup_frame.sum()))
    d = d[~d.dup_frame.astype(bool)]
real, syn = d[d.kind == 'real'], d[d.kind == 'synth']
cl = pd.read_csv(a.classical) if os.path.exists(a.classical) else None
if cl is not None:
    keys = set(zip(d.kind, d.scene, d.seq, d.i, d.j, d.axis.fillna(''), d.angle_deg.fillna(-1)))
    cl = cl[[k in keys for k in zip(cl.kind, cl.scene, cl.seq, cl.i, cl.j, cl.axis.fillna(''), cl.angle_deg.fillna(-1))]]


def med_ci(df, col):
    """Median and bootstrap 95% CI of df[col]; with --cluster, resample whole moments (scene, seq, i // 30)."""
    x = np.asarray(df[col], float)
    ok = np.isfinite(x)
    x = x[ok]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    if a.cluster:
        mom = (df.scene.astype(str) + '_' + df.seq.astype(str) + '_' + (df.i // 30).astype(str)).values[ok]
        _, inv = np.unique(mom, return_inverse=True)
        members = [x[inv == k] for k in range(inv.max() + 1)]
        b = np.array([np.median(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]))
                      for _ in range(a.n_boot)])
    else:
        b = np.median(rng.choice(x, (a.n_boot, len(x))), axis=1)
    return np.median(x), np.percentile(b, 2.5), np.percentile(b, 97.5), len(x)


def groups(df, col, dfs=None):
    """Synthetic group first, then baseline bins."""
    sd = dfs if dfs is not None else syn
    out = [med_ci(sd, col) if col in sd else (np.nan,) * 3 + (0,)]
    out += [med_ci(df[df.bbin == b], col) for b in BINS]
    return np.array(out)


def draw(ax, G, x, label, color, marker='o', dx=0.0):
    m, lo, hi = G[:, 0], G[:, 1], G[:, 2]
    ok = np.isfinite(m)
    ax.errorbar(x[ok] + dx, m[ok], yerr=[m[ok] - lo[ok], hi[ok] - m[ok]], fmt=marker + '-', color=color,
                capsize=1.5 if P else 3, label=label, lw=1.0 if P else 1.6, ms=3 if P else 6)


x = np.arange(len(XL))
rows = []
fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.7) if P else (18, 10))

# A: stereo gain
A = ax[0, 0]
G = groups(real, 'gain_I')
draw(A, G, x, 'gain_I (median, 95% CI)', 'C0')
A.axhline(0, color='k', lw=0.8)
for k, (m, lo, hi, n) in enumerate(G):
    if not P:
        A.annotate(f'n={int(n)}',(x[k], lo), textcoords='offset points', xytext=(0, -14), ha='center', fontsize=8)
A.set_title('A. Stereo gain' if P else 'A. Stereo gain = AbsRel F(I,I) - AbsRel F(I,J)')
A.set_ylabel('gain (> 0: $J$ helped)' if P else 'stereo gain (> 0: second view helped)')
rows += [dict(panel='A', group=XL[k].replace('\n', ' '), metric='gain_I', median=g[0], ci_lo=g[1], ci_hi=g[2], n=g[3])
         for k, g in enumerate(G)]

# B: split by rotation
B = ax[0, 1]
rcut = [('rot < 5°', lambda s: s < 5), ('rot 5-20°', lambda s: (s >= 5) & (s < 20)), ('rot ≥ 20°', lambda s: s >= 20)]
for c, (lab, f) in enumerate(rcut):
    sr = real[f(real.rot_deg)]
    ss = syn[f(syn.angle_deg)]
    Gs = groups(sr, 'gain_I', ss)
    draw(B, Gs, x, lab, f'C{c + 1}', dx=(c - 1) * 0.12)
    rows += [dict(panel='B', group=XL[k].replace('\n', ' ') + ' ' + lab, metric='gain_I', median=g[0], ci_lo=g[1],
                  ci_hi=g[2], n=g[3]) for k, g in enumerate(Gs)]
B.axhline(0, color='k', lw=0.8)
B.set_title('B. Gain split by rotation'); B.legend(fontsize=LFS)

# C: AbsRel with / without second view
C = ax[0, 2]
for c, (col, lab) in enumerate([('absrel_II', '$I$ alone' if P else 'F(I,I): I alone'), ('absrel_IJ', '$I$ with $J$' if P else 'F(I,J): I with J')]):
    Gc = groups(real, col)
    draw(C, Gc, x, lab, f'C{c}', dx=(c - 0.5) * 0.1)
    rows += [dict(panel='C', group=XL[k].replace('\n', ' '), metric=col, median=g[0], ci_lo=g[1], ci_hi=g[2], n=g[3])
             for k, g in enumerate(Gc)]
C.set_title('C. Depth error of $I$' if P else 'C. Depth error (AbsRel, median-scaled)'); C.set_ylabel('AbsRel')
C.legend(fontsize=LFS)

# D: confidence
D = ax[1, 0]
for c, (col, lab) in enumerate([('conf_II', '$I$, seen alone' if P else 'mean conf F(I,I)'),
                                ('conf_IJ', '$I$, seen with $J$' if P else 'mean conf F(I,J), view 1'),
                                ('conf2_IJ', '$J$, seen with $I$' if P else 'mean conf F(I,J), view 2')]):
    Gd = groups(real, col)
    draw(D, Gd, x, lab, f'C{c}', dx=(c - 1) * 0.1)
    rows += [dict(panel='D', group=XL[k].replace('\n', ' '), metric=col, median=g[0], ci_lo=g[1], ci_hi=g[2], n=g[3])
             for k, g in enumerate(Gd)]
D.set_title('D. Mean confidence' if P else 'D. Does confidence react to baseline?'); D.set_ylabel('DUSt3R confidence')
D.legend(fontsize=LFS)

# E, F: pose vs classical
for Q, col, title in [(ax[1, 1], 'tdir_err', 'E. Translation-direction error' if P else 'E. Translation-direction error'),
                         (ax[1, 2], 'rot_err', 'F. Rotation error')]:
    Ge = groups(real, col)
    draw(Q, Ge, x, 'DUSt3R + PnP', 'C0', dx=-0.06)
    rows += [dict(panel=title[0], group=XL[k].replace('\n', ' '), metric=col + '_dust3r', median=g[0], ci_lo=g[1],
                  ci_hi=g[2], n=g[3]) for k, g in enumerate(Ge)]
    if cl is not None:
        clr, cls = cl[cl.kind == 'real'], cl[cl.kind == 'synth']
        Gk = groups(clr, col, cls)
        draw(Q, Gk, x, 'SIFT + essential matrix', 'C3', marker='s', dx=0.06)
        rows += [dict(panel=title[0], group=XL[k].replace('\n', ' '), metric=col + '_classical', median=g[0],
                      ci_lo=g[1], ci_hi=g[2], n=g[3]) for k, g in enumerate(Gk)]
        if col == 'rot_err':
            Gh = groups(clr, 'rot_err_H', cls)
            draw(Q, Gh, x, 'SIFT + homography', 'C2', marker='^', dx=0.12)
            rows += [dict(panel='F', group=XL[k].replace('\n', ' '), metric='rot_err_H_classical', median=g[0],
                          ci_lo=g[1], ci_hi=g[2], n=g[3]) for k, g in enumerate(Gh)]
    Q.set_yscale('log'); Q.set_title(title); Q.set_ylabel('degrees (log)')
    Q.legend(fontsize=LFS, loc='lower right' if (P and col == 'rot_err') else None)
    if P:
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        Q.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        Q.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        Q.yaxis.set_minor_formatter(NullFormatter())

for k_, p in enumerate(ax.ravel()):
    p.set_xticks(x); p.set_xticklabels(XL)
    if not P or k_ >= 3:
        p.set_xlabel('camera baseline (cm)')
    p.axvspan(-0.5, 0.5, color='0.9', zorder=0)
    p.grid(axis='y', alpha=0.3)
sc = ', '.join(sorted(d.scene.unique()))
if not P:
  fig.suptitle(f'Turning is not stereo: DUSt3R on 7-Scenes ({sc}); {len(real)} real + {len(syn)} synthetic pairs'
             + ('; pose-jump pairs excluded' if a.exclude_pose_jump else ''), fontsize=14)
plt.tight_layout(rect=(0, 0, 1, 1) if P else (0, 0, 1, 0.96), h_pad=0.6 if P else None)
for ext in ('png', 'pdf'):
    plt.savefig(os.path.join(a.out, f'main_figure_{a.tag}{"_paper" if P else ""}.{ext}'), dpi=300 if P else 110)
t = pd.DataFrame(rows)
t.to_csv(os.path.join(a.out, f'bins_{a.tag}.csv'), index=False, float_format='%.5g')
print(t[t.panel.isin(['A', 'C', 'D'])].pivot_table(index='group', columns='metric', values='median', sort=False)
      .round(4).to_string())
print('saved', os.path.join(a.out, f'main_figure_{a.tag}.png'))
