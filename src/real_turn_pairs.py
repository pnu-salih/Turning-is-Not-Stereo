"""Real near-pure turns: pairs with baseline < 2 cm, stratified by rotation (0-2, 2-5, 5-10, 10-20, >=20 deg) and
baseline (< 1 cm, 1-2 cm), up to --per_cell pairs per cell (seed 0), only sequences with GT depth (train).
Small-rotation cells are the reference: same tiny baseline, no turn.

python src/real_turn_pairs.py  ->  data/pairs_real_turns.csv  (then depth_eval.py --pairs ... --skip_synth)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--per_cell', type=int, default=80)
ap.add_argument('--max_cm', type=float, default=2.0)
ap.add_argument('--jump_cm', type=float, default=5.0)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

with_depth = set()
for f in glob.glob(os.path.join(ROOT, 'data', '7scenes_rendered_depth', '7scenes_*', '*', 'depth',
                                'seq*_frame-000000.pose.depth.tiff')):
    with_depth.add((f.split(os.sep)[-4].replace('7scenes_', ''), int(os.path.basename(f)[3:5])))
allp = pd.read_csv(os.path.join(ROOT, 'outputs', 'S2', 'all_pairs.csv.gz'))
allp = allp[[(s, q) in with_depth for s, q in zip(allp.scene, allp.seq)]]
g1 = allp[(allp.gap == 1) & (allp.baseline_cm > a.jump_cm)]
p = allp[allp.baseline_cm < a.max_cm].copy()
p['bbin'] = pd.cut(p.baseline_cm, [0, 1, a.max_cm], labels=['0-1', f'1-{a.max_cm:g}'], right=False).astype(str)
p['rbin'] = pd.cut(p.rot_deg, [0, 2, 5, 10, 20, 180], labels=['0-2', '2-5', '5-10', '10-20', '>20'],
                   right=False).astype(str)
p = p.dropna(subset=['bbin', 'rbin'])
pick = [g.iloc[rng.permutation(len(g))[:a.per_cell]] for _, g in p.groupby(['bbin', 'rbin'])]
s = pd.concat(pick).sort_values(['scene', 'seq', 'i', 'j']).reset_index(drop=True)
s['pose_jump'] = [bool(((g1.scene == r.scene) & (g1.seq == r.seq) & (g1.i >= r.i) & (g1.j <= r.j)).any())
                  for r in s.itertuples()]
s[['scene', 'seq', 'i', 'j', 'baseline_cm', 'rot_deg', 'gap', 'bbin', 'rbin', 'pose_jump']].to_csv(
    os.path.join(ROOT, 'data', 'pairs_real_turns.csv'), index=False)
print(pd.crosstab(s.rbin, s.bbin, margins=True))
print('by scene:', s.scene.value_counts().to_dict(), ' pose_jump:', int(s.pose_jump.sum()))
print('events (distinct scene/seq/i//30) with rot >= 10:', s[s.rot_deg >= 10].assign(ev=s.i // 30)
      .groupby(['scene', 'seq', 'ev']).ngroups)
