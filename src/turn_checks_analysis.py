"""Does turning (without moving) help DUSt3R's depth? Analysis of the two extra checks (CSV only, no model).

Real near-pure turns (outputs/check_real_turns/results.csv): gain_I by rotation bin, baseline < 1 cm and 1-2 cm.
CI: cluster bootstrap over "moments" (scene, seq, i // 30), because big turns come from few moments in the videos.
Synthetic black-free turns (outputs/check_clean_synth/results_control.csv): turned view B vs mirrored B.

python src/turn_checks_analysis.py                       (wide working figure, turns.png)
python src/turn_checks_analysis.py --paper               (paper size, 1:1 at full text width: turns_paper.pdf/png)
v2 (2026-12-17): --results outputs/check_real_turns/results_v2.csv --exclude_dup --tag _v2 (corrected GT rotation and
duplicate frames, see fix_v2.py). Panel B gets bootstrap CIs; synth_turns<tag>.csv adds the paired difference
turned - mirrored B (same source frame) with a 95% CI. The dashed reference is computed from the main sweep
(same three scenes, 10-30 cm, no pose jumps / duplicates).
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = os.path.join(ROOT, 'outputs', 'check_real_turns')
ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--results', default=os.path.join(OUT, 'results.csv'))
ap.add_argument('--sweep', default=os.path.join(ROOT, 'outputs', 'S10', 'results_5scenes_v2.csv'))
ap.add_argument('--exclude_dup', action='store_true')
ap.add_argument('--tag', default='')
ap.add_argument('--paper', action='store_true', help='7.1 x 2.6 in, 8 pt text, for a full-width paper figure')
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
if args.paper:
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
FS = dict(figsize=(7.1, 2.7)) if args.paper else dict(figsize=(14, 4.8))
LEG = 7 if args.paper else 8
ANN = 6 if args.paper else 7
RB = ['0-2', '2-5', '5-10', '10-20', '>20']


def cluster_ci(g, col, n=2000):
    g = g.dropna(subset=[col])
    groups = [x[col].values for _, x in g.groupby('moment')]
    if len(groups) < 2:
        return np.median(g[col]), np.nan, np.nan, len(g), len(groups)
    b = [np.median(np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
    return np.median(g[col]), np.percentile(b, 2.5), np.percentile(b, 97.5), len(g), len(groups)


d = pd.read_csv(args.results)
if args.exclude_dup:
    print('duplicate-frame pairs dropped:', int(d.dup_frame.sum()))
    d = d[~d.dup_frame.astype(bool)]
d['moment'] = d.scene + '_' + d.seq.astype(str) + '_' + (d.i // 30).astype(str)
d['rel'] = 100 * d.gain_I / d.absrel_II
rows = []
for bb, gb in d.groupby('bbin'):
    for rb in RB:
        g = gb[gb.rbin == rb]
        if len(g):
            m, lo, hi, n, nm = cluster_ci(g, 'gain_I')
            rows.append(dict(bbin=bb, rbin=rb, n=n, moments=nm, gain=m, ci_lo=lo, ci_hi=hi,
                             rel_pct=g.rel.median(), conf_IJ=g.conf_IJ.median(), conf_II=g.conf_II.median(),
                             rot_err=g.rot_err.median(), absrel_II=g.absrel_II.median()))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, f'by_rotation{args.tag}.csv'), index=False, float_format='%.5g')
print(t.round(4).to_string(index=False))

# trend test inside the tiny-baseline pairs: Spearman of gain vs rotation, with a cluster bootstrap CI
from scipy.stats import spearmanr
for bb, gb in d.groupby('bbin'):
    rho = spearmanr(gb.rot_deg, gb.gain_I).statistic
    mom = gb.moment.unique()
    bs = []
    for _ in range(1000):
        pick = rng.choice(mom, len(mom))
        x = pd.concat([gb[gb.moment == m] for m in pick])
        bs.append(spearmanr(x.rot_deg, x.gain_I).statistic)
    print(f'baseline {bb}: Spearman(rotation, gain) = {rho:+.3f} [{np.percentile(bs, 2.5):+.3f}, '
          f'{np.percentile(bs, 97.5):+.3f}] (cluster bootstrap over {len(mom)} moments)')

s = pd.read_csv(os.path.join(ROOT, 'outputs', 'check_clean_synth', 'results_control.csv'))
s['diff_mir'] = s.gain - s.gain_mirB  # same source frame: paired


def boot_ci(v, n=2000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    b = np.median(rng.choice(v, (n, len(v))), axis=1)
    return np.median(v), np.percentile(b, 2.5), np.percentile(b, 97.5)


st = []
for ang, g in s.groupby('angle_deg'):
    row = dict(angle=ang, n=len(g), n_frames=g[['scene', 'seq', 'i']].drop_duplicates().shape[0],
               absrel_AA=g.absrel_AA.median(), conf_AB_view1=g.conf_AB.median(), conf_AB_view2=g.conf2_AB.median())
    for c in ('gain', 'gain_mirB', 'diff_mir'):
        row[c], row[c + '_lo'], row[c + '_hi'] = boot_ci(g[c])
    row['pct_err'] = 100 * np.median(g.gain / g.absrel_AA)
    st.append(row)
st = pd.DataFrame(st)
st.to_csv(os.path.join(OUT, f'synth_turns{args.tag}.csv'), index=False, float_format='%.5g')
print(st.round(4).to_string(index=False))
print('source frames shared between angles:',
      int(s.groupby(['scene', 'seq', 'i']).angle_deg.nunique().gt(1).sum()))
sw = pd.read_csv(args.sweep)
sw = sw[(sw.kind == 'real') & sw.scene.isin(['chess', 'heads', 'office']) & (sw.pose_jump != True)  # noqa: E712
        & ~sw.dup_frame.astype(bool) & (sw.bbin == '10-30')]
REF = float(sw.gain_I.median())
print(f'reference: median gain of real 10-30 cm pairs, chess/heads/office: {REF:.4f} (n={len(sw)})')
fig, ax = plt.subplots(1, 2, **FS)
for c, bb in enumerate(sorted(d.bbin.unique())):
    tt = t[t.bbin == bb]
    x = np.arange(len(tt)) + (c - 0.5) * 0.15
    ax[0].errorbar(x, tt.gain, yerr=[tt.gain - tt.ci_lo, tt.ci_hi - tt.gain], fmt='o-', capsize=3,
                   label=f'real pairs, moved {bb} cm')
    for xi, r in zip(x, tt.itertuples()):
        if args.paper:  # "pairs/moments" in two rows at the top of the panel, one per series, so they never collide
            ax[0].text(xi + (0.5 - c) * 0.15, 0.965 - 0.06 * c, f'{r.n}/{r.moments}', transform=ax[0].get_xaxis_transform(),
                       ha='center', va='top', fontsize=ANN, color=f'C{c}')
        else:
            ax[0].annotate(f'n={r.n}\n{r.moments} mom.', (xi, r.ci_hi if np.isfinite(r.ci_hi) else r.gain),
                           textcoords='offset points', xytext=(0, 4), ha='center', fontsize=ANN)
ax[0].axhline(0, color='k', lw=0.8)
ax[0].axhline(REF, color='C2', ls='--', lw=1, label='real pairs moved 10-30 cm' if args.paper else 'reference: real pairs moved 10-30 cm (S5)')
ax[0].set_xticks(range(len(RB))); ax[0].set_xticklabels([f'{r}°' for r in RB])
ax[0].set_xlabel('how much the camera turned'); ax[0].set_ylabel('stereo gain (median, 95% CI)')
ax[0].set_title('A. Real pairs moved < 2 cm, turned more and more' if args.paper else
                'A. Real photos: camera (almost) not moved, turned more and more'); ax[0].legend(fontsize=LEG)
for c, (col, mk, dx, lab) in enumerate([('gain', 'o-', -0.4, 'turned B (consistent geometry)'),
                                        ('gain_mirB', 's--', 0.4, 'mirrored B (broken geometry)')]):
    ax[1].errorbar(st.angle + dx, st[col], yerr=[st[col] - st[col + '_lo'], st[col + '_hi'] - st[col]], fmt=mk,
                   capsize=2, ms=3.5 if args.paper else 6, lw=1, label=lab)
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xlabel('synthetic turn (°), no movement' if args.paper else
                 'synthetic turn (degrees, zero movement, no black areas)'); ax[1].set_ylabel('stereo gain (median, 95% CI)')
ax[1].set_title('B. Synthetic black-free turns, 60 pairs per angle'); ax[1].legend(fontsize=LEG, loc='upper left')
if args.paper:
    ax[0].set_ylim(top=0.0245)  # room for the two label rows at the top
    ax[0].set_xlim(-0.6, len(RB) - 0.4)
    ax[1].set_ylim(top=0.0152)
plt.tight_layout()
if args.paper:
    for ext in ('pdf', 'png'):
        plt.savefig(os.path.join(OUT, f'turns{args.tag}_paper.{ext}'), dpi=300)
    print('saved', os.path.join(OUT, f'turns{args.tag}_paper.pdf'))
else:
    plt.savefig(os.path.join(OUT, 'turns.png'), dpi=100)
    print('saved', os.path.join(OUT, 'turns.png'))
