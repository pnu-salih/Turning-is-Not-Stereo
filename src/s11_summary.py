"""S11 summary: per baseline bin medians with cluster-bootstrap 95% CI (moments = scene, seq, i // 30).

Columns: share of co-visible pixels, median parallax (px), GT floor, ideal-triangulation reference (sigma 0.5 / 1 px),
DUSt3R AbsRel F(I,I) and F(I,J) on co-visible pixels, gain on co-visible / non-co-visible pixels, and the share of
the reachable error reduction that DUSt3R achieves, (AbsRel_II_cov - AbsRel_IJ_cov) / (AbsRel_II_cov - ref_cov),
where ref_cov = min(AbsRel_II_cov, tri_sigma) (ideal fusion cannot be worse than the single view).
python src/s11_summary.py --ref outputs/S11/reference.csv --out outputs/S11/summary_by_bin.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--ref', default=os.path.join(ROOT, 'outputs', 'S11', 'reference.csv'))
ap.add_argument('--n_boot', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S11', 'summary_by_bin.csv'))
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
r = pd.read_csv(a.ref)
r['gain_cov'] = r.absrel_II_cov - r.absrel_IJ_cov
r['gain_noncov'] = r.absrel_II_noncov - r.absrel_IJ_noncov
for s in ('0.5', '1.0'):
    ref = np.minimum(r.absrel_II_cov, r[f'tri_{s}'])
    r[f'reach_{s}'] = r.absrel_II_cov - ref
r['mom'] = r.scene + '_' + r.seq.astype(str) + '_' + (r.i // 30).astype(str)
COLS = ['frac_covis', 'par_med', 'gt_floor', 'tri_0.5', 'tri_1.0', 'absrel_II_cov', 'absrel_IJ_cov', 'gain_cov',
        'gain_noncov', 'gain_I']
rows = []
for b in ['0-1', '1-3', '3-10', '10-30', '>30']:
    g = r[r.bbin == b]
    grp = [x.index.values for _, x in g.groupby('mom')]

    def stats(ix):
        x = r.loc[ix]
        out = {c: np.nanmedian(x[c]) for c in COLS}
        for s in ('0.5', '1.0'):   # ratio of medians: share of the reachable reduction achieved
            den = np.nanmedian(x[f'reach_{s}'])
            out[f'achieved_{s}'] = np.nanmedian(x.gain_cov) / den if den > 1e-4 else np.nan
        return out
    base = stats(g.index.values)
    bs = pd.DataFrame([stats(np.concatenate([grp[k] for k in rng.integers(0, len(grp), len(grp))]))
                       for _ in range(a.n_boot)])
    row = dict(bbin=b, n=len(g))
    for c, v in base.items():
        row[c] = v
        row[c + '_lo'], row[c + '_hi'] = np.nanpercentile(bs[c], [2.5, 97.5]) if bs[c].notna().any() else (np.nan, np.nan)
    row['share_above_tri_0.5'] = float((g.absrel_IJ_cov > g['tri_0.5']).mean())
    row['share_above_tri_1.0'] = float((g.absrel_IJ_cov > g['tri_1.0']).mean())
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
pd.set_option('display.width', 250)
show = ['bbin', 'n', 'frac_covis', 'par_med', 'gt_floor', 'tri_0.5', 'tri_1.0', 'absrel_II_cov', 'absrel_IJ_cov',
        'absrel_IJ_cov_lo', 'absrel_IJ_cov_hi', 'gain_cov', 'gain_noncov', 'achieved_0.5', 'achieved_0.5_lo',
        'achieved_0.5_hi', 'achieved_1.0', 'achieved_1.0_lo', 'achieved_1.0_hi', 'share_above_tri_0.5',
        'share_above_tri_1.0']
print(out[show].round(4).T.to_string())
