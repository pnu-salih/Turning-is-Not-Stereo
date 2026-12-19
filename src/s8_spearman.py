"""Rank correlations behind "why confidence points the wrong way" (S8), on the same pairs as s8_knows.py.

python src/s8_spearman.py --results outputs/S10/results_5scenes.csv --exclude_pose_jump
"""
import argparse

import pandas as pd
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True)
ap.add_argument('--exclude_pose_jump', action='store_true')
a = ap.parse_args()
d = pd.read_csv(a.results)
real = d[d.kind == 'real']
if a.exclude_pose_jump:
    real = real[real.pose_jump != True]  # noqa: E712
real = real.dropna(subset=['gain_I', 'conf_IJ', 'conf2_IJ', 'conf_II', 'order_disagree', 't_rel_est'])
print(f'{len(real)} real pairs')
for x, y in [('conf_IJ', 'baseline_cm'), ('conf_IJ', 'absrel_IJ'), ('gain_I', 'absrel_II')]:
    print(f'Spearman({x}, {y}) = {spearmanr(real[x], real[y]).statistic:+.3f}')
