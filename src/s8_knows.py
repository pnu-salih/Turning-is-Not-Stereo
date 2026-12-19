"""S8: does DUSt3R know when the second view adds nothing?

Label: a real pair is "low gain" if gain_I < tau. Default tau = 95th percentile of gain_I on the synthetic
pure-rotation pairs (a gain that a pair with zero baseline reaches by chance); also reported for fixed tau.
Signals (oriented so that a higher score should mean "low gain"; AUROC 0.5 = no information, < 0.5 = the
opposite direction):
  low_conf        = -conf_IJ                      mean view-1 confidence of F(I,J)
  low_conf2       = -conf2_IJ                     mean view-2 confidence of F(I,J)
  conf_drop       = conf_II - conf_IJ             confidence lost by adding J
  order_agree     = -order_disagree               (I,J) vs (J,I) agree after similarity alignment
  small_motion    = -t_rel_est                    DUSt3R's own estimated camera translation / median depth
  (references, not available to DUSt3R) gt_small_baseline = -baseline_cm,
  gt_small_rel_baseline = -baseline / median GT depth of I (same unit as small_motion)
AUROC with bootstrap 95% CI (2000 resamples, seed 0); --cluster resamples whole moments (scene, seq, i // 30).
Also: AUROC per scene, within baseline bins, and with a relative label (gain < --rel_frac x AbsRel F(I,I)).

python src/s8_knows.py --results outputs/S4/results.csv --tag all
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SIGNALS = {
    'low_conf': ('mean confidence F(I,J), view 1 (low)', lambda d: -d.conf_IJ),
    'low_conf2': ('mean confidence F(I,J), view 2 (low)', lambda d: -d.conf2_IJ),
    'conf_drop': ('confidence drop vs F(I,I)', lambda d: d.conf_II - d.conf_IJ),
    'order_agree': ('pair-order agreement (low disagreement)', lambda d: -d.order_disagree),
    'small_motion': ("DUSt3R's own estimated motion (small)", lambda d: -d.t_rel_est),
    'gt_small_baseline': ('GT baseline (small) [reference]', lambda d: -d.baseline_cm),
    'gt_small_rel_baseline': ('GT baseline / depth (small) [reference]', lambda d: -d.baseline_cm / d.depth_I),
}

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S4', 'results.csv'))
ap.add_argument('--tau', type=float, default=None)
ap.add_argument('--extra_taus', default='0.005,0.01,0.02')
ap.add_argument('--exclude_pose_jump', action='store_true')
ap.add_argument('--exclude_dup', action='store_true', help='drop pairs with identical frames (dup_frame, fix_v2.py)')
ap.add_argument('--cluster', action='store_true', help='cluster bootstrap over moments (scene, seq, i // 30)')
ap.add_argument('--rel_frac', type=float, default=0.10, help='relative label: gain < rel_frac * AbsRel F(I,I)')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--tag', default='all')
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S8'))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)

d = pd.read_csv(a.results)
syn = d[d.kind == 'synth']
real = d[d.kind == 'real'].copy()
if a.exclude_pose_jump:
    real = real[real.pose_jump != True]  # noqa: E712
if a.exclude_dup:
    print('duplicate-frame pairs dropped:', int(real.dup_frame.sum()))
    real = real[~real.dup_frame.astype(bool)]
real = real.dropna(subset=['gain_I', 'conf_IJ', 'conf2_IJ', 'conf_II', 'order_disagree', 't_rel_est'])
# median GT depth of I (m), cache shared with parallax_compare.py
cache = os.path.join(ROOT, 'outputs', 'phone', 'depth_I_7scenes.csv')
dI = pd.read_csv(cache)
miss = real[['scene', 'seq', 'i']].drop_duplicates().merge(dI, on=['scene', 'seq', 'i'], how='left')
miss = miss[miss.depth_I.isna()]
if len(miss):
    from depth_eval import gt_512
    dI = pd.concat([dI, miss.assign(depth_I=[float(np.nanmedian(gt_512(r.scene, int(r.seq), int(r.i))))
                                             for r in miss.itertuples()])], ignore_index=True)
    dI.to_csv(cache, index=False)
    print(f'depth cache: added {len(miss)} frames')
n0 = len(real)
real = real.merge(dI, on=['scene', 'seq', 'i'], how='left', validate='many_to_one')
assert len(real) == n0 and real.depth_I.notna().all()
MOM = (real.scene.astype(str) + '_' + real.seq.astype(str) + '_' + (real.i // 30).astype(str)).values
tau = a.tau if a.tau is not None else float(np.percentile(syn.gain_I.dropna(), 95))
print(f'{len(real)} real pairs ({", ".join(sorted(real.scene.unique()))}); tau = {tau:.4f} '
      f'({"given" if a.tau is not None else "95th pct of synthetic gain, n=%d" % syn.gain_I.notna().sum()})')


_, INV = np.unique(MOM, return_inverse=True)
MEMBERS = [np.where(INV == k)[0] for k in range(INV.max() + 1)]


def auroc(y, s):
    s = np.asarray(s, float); y = np.asarray(y, int)
    base = roc_auc_score(y, s)
    bs = []
    for _ in range(2000):
        if a.cluster:
            i = np.concatenate([MEMBERS[k] for k in rng.integers(0, len(MEMBERS), len(MEMBERS))])
        else:
            i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            bs.append(roc_auc_score(y[i], s[i]))
    return base, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


rows = []
for t in [tau] + [float(x) for x in a.extra_taus.split(',')]:
    y = (real.gain_I < t).astype(int).values
    for k, (lab, f) in SIGNALS.items():
        m, lo, hi = auroc(y, f(real).values)
        rows.append(dict(tau=round(t, 4), tau_is_default=t == tau, signal=k, label=lab, n=len(y),
                         n_low_gain=int(y.sum()), auroc=m, ci_lo=lo, ci_hi=hi))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(a.out, f'auroc_{a.tag}.csv'), index=False, float_format='%.4f')
print(res.pivot_table(index='signal', columns='tau', values='auroc', sort=False).round(3).to_string())
r0 = res[res.tau_is_default]
print('\ndefault tau, with 95% CI:')
for r in r0.itertuples():
    print(f'  {r.signal:18s} AUROC {r.auroc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]   ({r.n_low_gain}/{r.n} low gain)')

# relative label: the second view removed less than rel_frac of the single-view error
yr = (real.gain_I < a.rel_frac * real.absrel_II).astype(int).values
rr = []
for k, (lab, f) in SIGNALS.items():
    m, lo, hi = auroc(yr, f(real).values)
    rr.append(dict(label_rule=f'gain < {a.rel_frac:g} x AbsRel(I,I)', signal=k, n=len(yr), n_low_gain=int(yr.sum()),
                   auroc=m, ci_lo=lo, ci_hi=hi))
rr = pd.DataFrame(rr)
rr.to_csv(os.path.join(a.out, f'auroc_rel_{a.tag}.csv'), index=False, float_format='%.4f')
print(f'\nrelative label (gain < {a.rel_frac:g} x AbsRel F(I,I)): {yr.sum()}/{len(yr)} low gain')
for r in rr.itertuples():
    print(f'  {r.signal:22s} AUROC {r.auroc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]')

# per scene (default tau)
ps = []
for sc, g in real.groupby('scene'):
    y = (g.gain_I < tau).astype(int).values
    if 5 <= y.sum() <= len(y) - 5:
        for k, (lab, f) in SIGNALS.items():
            ps.append(dict(scene=sc, signal=k, n=len(y), n_low=int(y.sum()), auroc=roc_auc_score(y, f(g))))
ps = pd.DataFrame(ps)
ps.to_csv(os.path.join(a.out, f'auroc_by_scene_{a.tag}.csv'), index=False, float_format='%.4f')
print('\nAUROC per scene (default tau):\n', ps.pivot(index='signal', columns='scene', values='auroc').round(3).to_string())
print('low-gain share per scene:', ps.groupby('scene').apply(lambda g: round(g.n_low.iloc[0] / g.n.iloc[0], 2)).to_dict())

# within-bin check: does a signal still work when baseline is held roughly fixed?
wb = []
for b, g in real.groupby('bbin'):
    y = (g.gain_I < tau).astype(int).values
    if 5 <= y.sum() <= len(y) - 5:
        for k in ('low_conf', 'conf_drop', 'order_agree', 'small_motion', 'gt_small_rel_baseline'):
            wb.append(dict(bbin=b, signal=k, n=len(y), n_low=int(y.sum()), auroc=roc_auc_score(y, SIGNALS[k][1](g))))
wb = pd.DataFrame(wb)
if len(wb):
    wb.to_csv(os.path.join(a.out, f'auroc_within_bin_{a.tag}.csv'), index=False, float_format='%.4f')
    print('\nAUROC within baseline bins (default tau):\n', wb.pivot(index='signal', columns='bbin', values='auroc')
          .round(3).to_string())

# figure: ROC curves + score distributions for the default tau
y = (real.gain_I < tau).astype(int).values
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for c, (k, (lab, f)) in enumerate(SIGNALS.items()):
    fpr, tpr, _ = roc_curve(y, f(real).values)
    r = r0[r0.signal == k].iloc[0]
    ax[0].plot(fpr, tpr, color=f'C{c}', ls='--' if k.startswith('gt_') else '-',
               label=f'{lab}: {r.auroc:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]')
ax[0].plot([0, 1], [0, 1], 'k:', lw=0.8)
ax[0].set_xlabel('false positive rate'); ax[0].set_ylabel('true positive rate')
ax[0].set_title(f'A. Detecting "low gain" (gain < {tau:.3f}): ROC, AUROC [95% CI]'); ax[0].legend(fontsize=8)
for c, (col, lab) in enumerate([('conf_IJ', 'mean confidence F(I,J)'), ('t_rel_est', "DUSt3R's estimated motion")]):
    A = ax[c + 1]
    A.scatter(real.baseline_cm, real[col], c=np.where(y, 'C3', 'C0'), s=10, alpha=0.6)
    A.set_xscale('log'); A.set_xlabel('GT baseline (cm)'); A.set_ylabel(lab)
    if col == 't_rel_est':
        A.set_yscale('log')
    A.set_title(f'{"BC"[c]}. {lab} vs baseline (red = low gain)')
plt.tight_layout()
plt.savefig(os.path.join(a.out, f's8_{a.tag}.png'), dpi=110)
print('saved', os.path.join(a.out, f's8_{a.tag}.png'))
