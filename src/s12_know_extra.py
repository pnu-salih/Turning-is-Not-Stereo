"""S12: extra checks for "Does DUSt3R know?" (S8), from the existing per-pair results (no model run).

1. Confidence at fixed single-view error: AUROC of each signal within quintiles of AbsRel F(I,I) (pooled = mean of
   the five quintile AUROCs), cluster-bootstrap CI. If confidence only tracks accuracy, it should fall to ~0.5 here.
2. Natural pair mix: AUROC with pairs reweighted so the baseline bins have the frequencies of ALL pairs with
   j - i <= 60 in the five scenes (S2 enumeration), instead of the stratified sample's equal bins.
3. Operating point for estimated motion |t|/med(d): threshold maximising Youden's J on the sample; precision and
   recall on the sample and under the natural mix.
4. Within baseline bins: AUROC(pair order) - AUROC(estimated motion) with cluster-bootstrap CI.
Low gain: G < tau (default 0.0134). Pairs: real, no pose jump, no duplicate frame, PnP ok (as S8).

python src/s12_know_extra.py --results outputs/S10/results_5scenes_v2.csv --out outputs/S12
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SIG = {
    'low_conf': lambda d: -d.conf_IJ,
    'low_conf2': lambda d: -d.conf2_IJ,
    'conf_drop': lambda d: d.conf_II - d.conf_IJ,
    'order_agree': lambda d: -d.order_disagree,
    'small_motion': lambda d: -d.t_rel_est,
    'gt_small_rel_baseline': lambda d: -d.baseline_cm / d.depth_I,
}

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S10', 'results_5scenes_v2.csv'))
ap.add_argument('--all_pairs', nargs='+', default=[os.path.join(ROOT, 'outputs', 'S2_v2', 'all_pairs.csv.gz'),
                                                    os.path.join(ROOT, 'outputs', 'S10', 'S2_v2', 'all_pairs.csv.gz')])
ap.add_argument('--tau', type=float, default=0.0134)
ap.add_argument('--hf', default='', help='hf_detector.csv (s12_hf_detector.py): adds classical H-vs-F signals')
ap.add_argument('--n_boot', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S12'))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)

d = pd.read_csv(a.results)
d = d[(d.kind == 'real') & (d.pose_jump != True) & ~d.dup_frame.astype(bool)]  # noqa: E712
d = d.dropna(subset=['gain_I', 'conf_IJ', 'conf2_IJ', 'conf_II', 'order_disagree', 't_rel_est']).copy()
d = d.merge(pd.read_csv(os.path.join(ROOT, 'outputs', 'phone', 'depth_I_7scenes.csv')), on=['scene', 'seq', 'i'],
            how='left', validate='many_to_one')
assert d.depth_I.notna().all()
if a.hf:
    hf = pd.read_csv(a.hf)
    n0 = len(d)
    d = d.merge(hf[['key', 'ok', 'hf_score', 'h_share']], on='key', how='left')
    print(f'H-vs-F: {int((d.ok != True).sum())} of {n0} pairs without a classical fit (dropped)')  # noqa: E712
    d = d[d.ok == True]  # noqa: E712
    SIG['classical_HF'] = lambda x: x.hf_score
    SIG['classical_Hshare'] = lambda x: x.h_share
d = d.reset_index(drop=True)
y = (d.gain_I < a.tau).astype(int).values
print(f'{len(d)} pairs, {y.sum()} low gain (tau={a.tau})')
mom = (d.scene + '_' + d.seq.astype(str) + '_' + (d.i // 30).astype(str)).values
_, inv = np.unique(mom, return_inverse=True)
MEM = [np.where(inv == k)[0] for k in range(inv.max() + 1)]


def boot_idx():
    return np.concatenate([MEM[k] for k in rng.integers(0, len(MEM), len(MEM))])


def ci(stat):
    base = stat(np.arange(len(d)))
    bs = []
    for _ in range(a.n_boot):
        v = stat(boot_idx())
        if np.isfinite(v):
            bs.append(v)
    return base, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def safe_auc(yy, ss, w=None):
    return roc_auc_score(yy, ss, sample_weight=w) if 0 < yy.sum() < len(yy) else np.nan


out = {}
# 1. within quintiles of single-view error
q = pd.qcut(d.absrel_II, 5, labels=False).values
d['q_II'] = q


def strat_auc(s):
    def f(ix):
        v = [safe_auc(y[ix][q[ix] == k], s[ix][q[ix] == k]) for k in range(5)]
        return np.nanmean(v)
    return f


r1 = []
for k, fn in SIG.items():
    s = fn(d).values.astype(float)
    b, lo, hi = ci(strat_auc(s))
    per_q = [safe_auc(y[q == j], s[q == j]) for j in range(5)]
    r1.append(dict(signal=k, auroc_within_quintiles=b, lo=lo, hi=hi, auroc_pooled=roc_auc_score(y, s),
                   **{f'q{j + 1}': v for j, v in enumerate(per_q)}))
r1 = pd.DataFrame(r1)
r1.to_csv(os.path.join(a.out, 'auroc_within_absrel_quintiles.csv'), index=False)
print('\n1. AUROC within quintiles of AbsRel F(I,I) (quintile edges',
      np.round(np.quantile(d.absrel_II, [0, .2, .4, .6, .8, 1]), 3), ')')
print(r1.round(3).to_string(index=False))
print('low-gain share per quintile:', [round(float(y[q == j].mean()), 2) for j in range(5)])

# 2. natural mix
nat = pd.concat([pd.read_csv(p, usecols=['bbin']) for p in a.all_pairs]).bbin.value_counts(normalize=True)
samp = d.bbin.value_counts(normalize=True)
w = d.bbin.map(nat / samp).values
print('\n2. natural bin shares (all pairs j-i<=60, five scenes):', nat.round(4).to_dict())
print('   sample shares:', samp.round(4).to_dict())
r2 = []
for k, fn in SIG.items():
    s = fn(d).values.astype(float)
    b, lo, hi = ci(lambda ix: safe_auc(y[ix], s[ix], w[ix]))
    r2.append(dict(signal=k, auroc_natural=b, lo=lo, hi=hi, auroc_sample=roc_auc_score(y, s)))
r2 = pd.DataFrame(r2)
r2.to_csv(os.path.join(a.out, 'auroc_natural_mix.csv'), index=False)
print(r2.round(3).to_string(index=False))
print(f'   low-gain share: sample {y.mean():.3f}, natural mix {np.average(y, weights=w):.3f}')

# 3. operating point for estimated motion
m = d.t_rel_est.values
fpr, tpr, thr = roc_curve(y, -m)
kbest = np.argmax(tpr - fpr)
t_star = -thr[kbest]
flag = m <= t_star


def pr(wt):
    tp = np.sum(wt * (flag & (y == 1))); fp = np.sum(wt * (flag & (y == 0))); fn_ = np.sum(wt * (~flag & (y == 1)))
    return tp / (tp + fp), tp / (tp + fn_)


p_s, r_s = pr(np.ones(len(d)))
p_n, r_n = pr(w)
gt_rel = d.baseline_cm.values / 100 / d.depth_I.values
op = dict(threshold_t_rel=float(t_star), precision_sample=p_s, recall_sample=r_s, precision_natural=p_n,
          recall_natural=r_n, flagged_share_sample=float(flag.mean()),
          flagged_share_natural=float(np.average(flag, weights=w)),
          gt_rel_baseline_median_flagged=float(np.median(gt_rel[flag])),
          gt_rel_baseline_median_unflagged=float(np.median(gt_rel[~flag])))
for t_fix in (0.01, 0.02, 0.05):
    f2 = m <= t_fix
    tp = np.sum(w * (f2 & (y == 1))); fp = np.sum(w * (f2 & (y == 0))); fn_ = np.sum(w * (~f2 & (y == 1)))
    op[f'natural_prec_rec_at_{t_fix}'] = (tp / (tp + fp), tp / (tp + fn_))
    tp = np.sum(f2 & (y == 1)); fp = np.sum(f2 & (y == 0)); fn_ = np.sum(~f2 & (y == 1))
    op[f'sample_prec_rec_at_{t_fix}'] = (tp / (tp + fp), tp / (tp + fn_))
print('\n3. operating point (Youden J) for estimated motion:')
for k, v in op.items():
    print(f'   {k}: {np.round(v, 4)}')
json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in op.items()},
          open(os.path.join(a.out, 'motion_operating_point.json'), 'w'), indent=1)

# 4. within-bin pair order vs motion
r4 = []
so, sm = SIG['order_agree'](d).values, SIG['small_motion'](d).values
for b_ in ['0-1', '1-3', '3-10', '10-30', '>30']:
    ixb = np.where(d.bbin.values == b_)[0]
    sub_mem = {}
    for ii in ixb:
        sub_mem.setdefault(inv[ii], []).append(ii)
    groups = [np.array(v) for v in sub_mem.values()]

    def diff(ix):
        return safe_auc(y[ix], so[ix]) - safe_auc(y[ix], sm[ix])
    base = diff(ixb)
    bs = []
    for _ in range(a.n_boot):
        ix = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        v = diff(ix)
        if np.isfinite(v):
            bs.append(v)
    r4.append(dict(bbin=b_, n=len(ixb), n_low=int(y[ixb].sum()), auroc_order=safe_auc(y[ixb], so[ixb]),
                   auroc_motion=safe_auc(y[ixb], sm[ixb]), diff=base, lo=np.percentile(bs, 2.5),
                   hi=np.percentile(bs, 97.5)))
r4 = pd.DataFrame(r4)
r4.to_csv(os.path.join(a.out, 'within_bin_order_vs_motion.csv'), index=False)
print('\n4. within-bin AUROC, pair order - estimated motion (cluster CI):')
print(r4.round(3).to_string(index=False))

# 5. other thresholds and the relative label (as Table 3 of the paper), all signals incl. classical if given
r5 = []
for k, fn in SIG.items():
    s = fn(d).values.astype(float)
    row = dict(signal=k)
    for t in (0.005, 0.0113, 0.02, 0.023):
        row[f'tau_{t}'] = roc_auc_score((d.gain_I < t).astype(int), s)
    row['rel_0.10'] = roc_auc_score((d.gain_I < 0.10 * d.absrel_II).astype(int), s)
    b, lo, hi = ci(lambda ix: safe_auc(y[ix], s[ix]))
    row.update(tau_default=b, lo=lo, hi=hi)
    r5.append(row)
r5 = pd.DataFrame(r5)
r5.to_csv(os.path.join(a.out, 'auroc_taus_rel.csv'), index=False)
print('\n5. AUROC at other thresholds and relative label:')
print(r5.round(3).to_string(index=False))
