"""Does turning (without moving) help DUSt3R's depth? Analysis of the two extra checks (CSV only, no model).

Real near-pure turns (outputs/check_real_turns/results.csv): gain_I by rotation bin, baseline < 1 cm and 1-2 cm.
CI: cluster bootstrap over "moments" (scene, seq, i // 30), because big turns come from few moments in the videos.
Synthetic black-free turns (outputs/check_clean_synth/results_control.csv): turned view B vs mirrored B.

python src/turn_checks_analysis.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = os.path.join(ROOT, 'outputs', 'check_real_turns')
rng = np.random.default_rng(0)
RB = ['0-2', '2-5', '5-10', '10-20', '>20']


def cluster_ci(g, col, n=2000):
    g = g.dropna(subset=[col])
    groups = [x[col].values for _, x in g.groupby('moment')]
    if len(groups) < 2:
        return np.median(g[col]), np.nan, np.nan, len(g), len(groups)
    b = [np.median(np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
    return np.median(g[col]), np.percentile(b, 2.5), np.percentile(b, 97.5), len(g), len(groups)


d = pd.read_csv(os.path.join(OUT, 'results.csv'))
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
t.to_csv(os.path.join(OUT, 'by_rotation.csv'), index=False, float_format='%.5g')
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
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for c, bb in enumerate(sorted(d.bbin.unique())):
    tt = t[t.bbin == bb]
    x = np.arange(len(tt)) + (c - 0.5) * 0.15
    ax[0].errorbar(x, tt.gain, yerr=[tt.gain - tt.ci_lo, tt.ci_hi - tt.gain], fmt='o-', capsize=3,
                   label=f'real pairs, moved {bb} cm')
    for xi, r in zip(x, tt.itertuples()):
        ax[0].annotate(f'n={r.n}\n{r.moments} mom.', (xi, r.ci_hi if np.isfinite(r.ci_hi) else r.gain),
                       textcoords='offset points', xytext=(0, 4), ha='center', fontsize=7)
ax[0].axhline(0, color='k', lw=0.8)
ax[0].axhline(0.0114, color='C2', ls='--', lw=1, label='reference: real pairs moved 10-30 cm (S5)')
ax[0].set_xticks(range(len(RB))); ax[0].set_xticklabels([f'{r}°' for r in RB])
ax[0].set_xlabel('how much the camera turned'); ax[0].set_ylabel('stereo gain (median, 95% CI)')
ax[0].set_title('A. Real photos: camera (almost) not moved, turned more and more'); ax[0].legend(fontsize=8)
st = []
for a, g in s.groupby('angle_deg'):
    st.append([a] + [np.median(g[c]) for c in ('gain', 'gain_mirB')])
st = np.array(st)
ax[1].plot(st[:, 0], st[:, 1], 'o-', label='turned view B (consistent geometry)')
ax[1].plot(st[:, 0], st[:, 2], 's--', label='B mirrored (same content, broken geometry)')
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xlabel('synthetic turn (degrees, zero movement, no black areas)'); ax[1].set_ylabel('stereo gain (median)')
ax[1].set_title('B. Synthetic black-free turns, 60 pairs per angle'); ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'turns.png'), dpi=100)
print('saved', os.path.join(OUT, 'turns.png'))
