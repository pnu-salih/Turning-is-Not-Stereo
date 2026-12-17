"""Analysis of the phone-capture case study (reads outputs/phone/results.csv only, no model).

python src/phone_analysis.py -> outputs/phone/{by_bin.csv, by_rec_bin.csv, turn_by_rot.csv, auroc.csv, phone.png}
CIs: cluster bootstrap over 1-second "moments" (rec, i // 30), since nearby pairs of one video are not independent.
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
ap.add_argument('--res', default=os.path.join(ROOT, 'outputs', 'phone', 'results.csv'))
ap.add_argument('--ref', default=os.path.join(ROOT, 'outputs', 'S9', 'table1_gain_vs_baseline.csv'))
ap.add_argument('--tau', type=float, default=0.0134)  # S8 threshold (95th pct of synthetic pure-rotation gain)
ap.add_argument('--nboot', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
out = os.path.dirname(args.res)
BL = ['<1', '1-3', '3-10', '10-30', '>30']
RL = ['0-2', '2-5', '5-10', '10-20', '>20']
df = pd.read_csv(args.res)
df['moment'] = df.rec + '_' + (df.i // 30).astype(str)
rng = np.random.default_rng(args.seed)


def cboot(g, col, f=np.median):
    """Median and cluster-bootstrap 95% CI over moments."""
    g = g[np.isfinite(g[col])]
    if len(g) == 0:
        return np.nan, np.nan, np.nan
    groups = [x[col].to_numpy() for _, x in g.groupby('moment')]
    est = f(g[col].to_numpy())
    bs = [f(np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])) for _ in range(args.nboot)]
    return est, *np.percentile(bs, [2.5, 97.5])


def summarise(g):
    m, lo, hi = cboot(g, 'gain_I')
    return pd.Series(dict(n=len(g), moments=g.moment.nunique(), gain=m, gain_lo=lo, gain_hi=hi,
                          pct_err=100 * m / g.absrel_II.median(), absrel_II=g.absrel_II.median(),
                          absrel_IJ=g.absrel_IJ.median(), conf_IJ=g.conf_IJ.median(),
                          rot_err=g.rot_err.median(), tdir_err=g.tdir_err.median(),
                          baseline_cm=g.baseline_cm.median(), rot_deg=g.rot_deg.median()))


by_bin = df.groupby(['scene', 'bbin']).apply(summarise, include_groups=False)
by_rec = df.groupby(['rec', 'bbin']).apply(summarise, include_groups=False)
turn = df[df.rec.str.endswith('turn')]
turn_rot = turn.groupby(['scene', 'rbin']).apply(summarise, include_groups=False)
by_bin.to_csv(os.path.join(out, 'by_bin.csv'))
by_rec.to_csv(os.path.join(out, 'by_rec_bin.csv'))
turn_rot.to_csv(os.path.join(out, 'turn_by_rot.csv'))


def auroc(score, label):
    """P(score of a positive > score of a negative), ties count 1/2 (Mann-Whitney)."""
    ok = np.isfinite(score)
    s, y = score[ok], label[ok]
    r = pd.Series(s).rank().to_numpy()
    npos, nneg = y.sum(), (~y).sum()
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auroc_table(ok):
    lab = (ok.gain_I < args.tau).to_numpy()
    sig = {'low mean confidence F(I,J), view 1': -ok.conf_IJ, 'confidence drop vs F(I,I)': ok.conf_II - ok.conf_IJ,
           'pair-order agreement': -ok.order_disagree, "DUSt3R's own estimated motion (small)": -ok.t_rel_est,
           'GT baseline (small) [reference]': -ok.baseline_cm}
    rows = []
    moments = ok.moment.to_numpy()
    um = np.unique(moments)
    idx = {m: np.flatnonzero(moments == m) for m in um}
    for name, s in sig.items():
        s = s.to_numpy()
        bs = []
        for _ in range(args.nboot):
            k = np.concatenate([idx[m] for m in rng.choice(um, len(um))])
            if 0 < lab[k].sum() < len(k):
                bs.append(auroc(s[k], lab[k]))
        rows.append(dict(signal=name, auroc=auroc(s, lab), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                         n=len(ok), n_low_gain=int(lab.sum()), tau=args.tau))
    return pd.DataFrame(rows)


ok = df[df.pose_ok.astype(bool)].copy()
au = auroc_table(ok)
au.to_csv(os.path.join(out, 'auroc.csv'), index=False)
# per scene: confidence levels differ between scenes, so the pooled AUROC partly scores scene identity
aus = pd.concat([auroc_table(g).assign(scene=sc) for sc, g in ok.groupby('scene')], ignore_index=True)
aus.to_csv(os.path.join(out, 'auroc_by_scene.csv'), index=False)

# figure
ref = pd.read_csv(args.ref)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
x = np.arange(len(BL))
rl = ref[ref.iloc[:, 0].astype(str).isin(BL)] if ref.shape[1] else None
refg = [float(str(v).split()[0]) for v in rl['gain']] if rl is not None and 'gain' in rl else None
if refg:
    ax[0].plot(x, refg, 'k--', marker='s', label='7-Scenes (Table 1)')
for k, rname in enumerate(sorted(df.rec.unique())):
    mk = 'o^Dsv<'[k % 6]
    g = by_rec.loc[rname].reindex(BL) if rname in by_rec.index.get_level_values(0) else None
    if g is None:
        continue
    ax[0].errorbar(x + 0.08 * (k - 1), g.gain, yerr=[g.gain - g.gain_lo, g.gain_hi - g.gain], marker=mk, capsize=3,
                   label=f'phone: {rname}')
ax[0].axhline(0, color='k', lw=0.8); ax[0].set_xticks(x, BL); ax[0].set_xlabel('camera baseline (cm)')
ax[0].set_ylabel('stereo gain (median, 95% CI)'); ax[0].set_title('A. Stereo gain vs baseline, iPhone LiDAR'); ax[0].legend(fontsize=8)
for k, sc in enumerate(turn_rot.index.get_level_values(0).unique()):
    g = turn_rot.loc[sc].reindex(RL)
    xr = np.arange(len(RL)) + 0.1 * k
    ax[1].errorbar(xr, g.gain, yerr=[g.gain - g.gain_lo, g.gain_hi - g.gain], marker='os'[k % 2], capsize=3, label=sc)
    for xi in range(len(RL)):
        if np.isfinite(g.gain.iloc[xi]):
            ax[1].annotate(f'n={int(g.n.iloc[xi])}, lens {g.baseline_cm.iloc[xi]:.1f} cm', (xr[xi], g.gain.iloc[xi]),
                           fontsize=6, xytext=(4, 4), textcoords='offset points')
ax[1].legend(fontsize=8)
ax[1].axhline(0, color='k', lw=0.8); ax[1].set_xticks(np.arange(len(RL)), RL); ax[1].set_xlabel('rotation (deg)')
ax[1].set_title('B. "turn" recordings: gain vs rotation')
ax[2].barh(au.signal, au.auroc, xerr=[au.auroc - au.ci_lo, au.ci_hi - au.auroc], color='tab:blue')
ax[2].axvline(0.5, color='k', lw=0.8); ax[2].set_xlim(0, 1)
ax[2].set_title(f'C. AUROC for "low gain" (gain < {args.tau}), n={len(ok)}')
fig.tight_layout()
fig.savefig(os.path.join(out, 'phone.png'), dpi=120); fig.savefig(os.path.join(out, 'phone.pdf'))

pd.set_option('display.width', 220)
fmt = lambda d: d.round(4).to_string()
print('POOLED BY BASELINE BIN\n' + fmt(by_bin))
print('\nBY RECORDING\n' + fmt(by_rec[['n', 'moments', 'gain', 'gain_lo', 'gain_hi', 'pct_err', 'absrel_II', 'absrel_IJ', 'rot_err', 'tdir_err']]))
print('\nTURN BY ROTATION\n' + fmt(turn_rot[['n', 'moments', 'gain', 'gain_lo', 'gain_hi', 'pct_err', 'baseline_cm', 'absrel_II']]))
print('\nAUROC\n' + au.round(3).to_string(index=False))
print('\nAUROC BY SCENE\n' + aus.pivot(index='signal', columns='scene', values='auroc').round(2).to_string())
print(aus.groupby('scene')[['n', 'n_low_gain']].first().to_string())
