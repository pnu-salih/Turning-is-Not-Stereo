"""Extra explainer figures (reads CSVs only):
  gain_preview.png     S3 first look, redrawn: y-axis zoomed on the bulk; outliers drawn as arrows at the edge.
  gain_all_scatter.png all real pairs: depth error removed by the second view (%), one dot per pair, median per bin.

python src/explainer_figs2.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = os.path.join(ROOT, 'outputs', 'explainer')
rng = np.random.default_rng(0)


def clipped(ax, x, y, lo, hi, **kw):
    """Scatter y clipped to [lo, hi]; points outside drawn as triangles on the edge with their value."""
    x, y = np.asarray(x), np.asarray(y)
    inside = (y >= lo) & (y <= hi)
    ax.scatter(x[inside], y[inside], **kw)
    kw2 = {k: v for k, v in kw.items() if k not in ('marker', 'label')}
    for xi, yi in zip(x[~inside], y[~inside]):
        top = yi > hi
        ax.scatter([xi], [hi if top else lo], marker='^' if top else 'v', **kw2)
        ax.annotate(f'{yi:+.3f}' if abs(yi) < 1 else f'{yi:+.0f}', (xi, hi if top else lo),
                    textcoords='offset points', xytext=(6, -10 if top else 4), fontsize=8)
    return int((~inside).sum())


# 1. S3 first look, zoomed
d = pd.read_csv(os.path.join(ROOT, 'outputs', 'S3', 'test_pairs.csv'))
r, s = d[d.kind == 'real'], d[d.kind == 'synth']
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.axhline(0, color='k', lw=0.8)
n_out = clipped(ax, r.baseline_cm, r.gain_I, -0.03, 0.06, s=40, color='C0', label=f'real chess pairs (n={len(r)})')
clipped(ax, np.full(len(s), 0.25) * np.exp(rng.normal(0, 0.15, len(s))), s.gain_I, -0.03, 0.06, s=40, marker='x',
        color='C1', label=f'synthetic pure rotation, 2–30° (n={len(s)}), drawn drawn at far left = 0 cm')
ax.set_ylim(-0.033, 0.063)
ax.set_xscale('log'); ax.set_xlabel('baseline: how far the camera moved (cm, log scale: 1, 10, 100 equally spaced)')
ax.set_ylabel('stereo gain (> 0: second view helped)')
ax.set_title(f'First look (30 test pairs). Triangle = {n_out} point off the chart, value written')
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'gain_preview.png'), dpi=100); plt.close()

# 2. all real pairs, relative gain
d = pd.read_csv(os.path.join(ROOT, 'outputs', 'S4', 'results.csv'))
real = d[(d.kind == 'real') & (d.pose_jump != True)].dropna(subset=['gain_I'])  # noqa: E712
syn = d[d.kind == 'synth'].dropna(subset=['gain_I'])
pr = 100 * real.gain_I / real.absrel_II
ps = 100 * syn.gain_I / syn.absrel_II
lo, hi = -60, 80
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.axhline(0, color='k', lw=0.8)
ax.scatter(real.baseline_cm, pr.clip(lo, hi), s=6, alpha=0.35, color='C0', label=f'one real pair (n={len(real)})')
xs = 0.002 * np.exp(rng.normal(0, 0.25, len(syn)))
ax.scatter(xs, ps.clip(lo, hi), s=6, alpha=0.35, color='C1', label=f'one synthetic pure turn (n={len(syn)}), drawn at far left = 0 cm')
edges = [0, 1, 3, 10, 30, 1000]
cent, med = [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (real.baseline_cm >= a) & (real.baseline_cm < b)
    cent.append(np.exp(np.log(real.baseline_cm[m]).median())); med.append(pr[m].median())
ax.plot([0.002] + cent, [ps.median()] + med, 'k-o', lw=2, ms=7, label='median of each group')
for c, m in zip([0.002] + cent, [ps.median()] + med):
    ax.annotate(f'{m:.0f}%', (c, m), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=10,
                fontweight='bold')
n_clip = int(((pr < lo) | (pr > hi)).sum() + ((ps < lo) | (ps > hi)).sum())
ax.set_ylim(lo - 3, hi + 3)
ax.axvline(0.006, color='grey', lw=0.8, ls=':')
ax.set_xscale('log'); ax.set_xlabel('how far the camera moved (cm, log scale)')
ax.set_ylabel('depth error removed by the 2nd photo (%)')
ax.set_title(f'Every pair, 3 rooms. Above 0: the 2nd photo helped. ({n_clip} pairs beyond the chart drawn on its edge)')
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'gain_all_scatter.png'), dpi=100); plt.close()
print('medians %:', round(ps.median(), 1), [round(m, 1) for m in med], 'clipped', n_clip)
