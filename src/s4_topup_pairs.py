"""Replace sampled pairs that have no rendered GT depth (the DSAC* archive only covers the 7-Scenes TRAIN sequences)
with pairs from sequences that do: same scene, same baseline bin x rotation bin, drawn at random (fixed seed) from
outputs/S2/all_pairs.csv.gz, never repeating a pair already in the sample. Synthetic rows: same scene/axis/angle,
random frame from a sequence with depth.

Writes data/pairs_sweep_topup.csv and data/pairs_synth_rot_topup.csv (only the replacements); run depth_eval.py on
them with the same --out, it resumes by key.

python src/s4_topup_pairs.py
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--jump_cm', type=float, default=5.0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

dep = os.path.join(ROOT, 'data', '7scenes_rendered_depth')
with_depth = set()
for f in glob.glob(os.path.join(dep, '7scenes_*', '*', 'depth', 'seq*_frame-000000.pose.depth.tiff')):
    sc = f.split(os.sep)[-4].replace('7scenes_', '')
    with_depth.add((sc, int(os.path.basename(f)[3:5])))
print('sequences with depth:', sorted(with_depth))

allp = pd.read_csv(os.path.join(ROOT, 'outputs', 'S2', 'all_pairs.csv.gz'))
allp = allp[[(s, q) in with_depth for s, q in zip(allp.scene, allp.seq)]]
g1 = allp[(allp.gap == 1) & (allp.baseline_cm > a.jump_cm)]

sw = pd.read_csv(os.path.join(ROOT, 'data', 'pairs_sweep.csv'))
miss = sw[[(s, q) not in with_depth for s, q in zip(sw.scene, sw.seq)]]
used = set(zip(sw.scene, sw.seq, sw.i, sw.j))
new, short = [], 0
for (sc, bb, rb), g in miss.groupby(['scene', 'bbin', 'rbin']):
    pool = allp[(allp.scene == sc) & (allp.bbin == bb) & (allp.rbin == rb)]
    pool = pool[[k not in used for k in zip(pool.scene, pool.seq, pool.i, pool.j)]]
    take = pool.iloc[rng.permutation(len(pool))[:len(g)]]
    short += len(g) - len(take)
    new.append(take)
    used |= set(zip(take.scene, take.seq, take.i, take.j))
new = pd.concat(new).sort_values(['scene', 'seq', 'i', 'j']).reset_index(drop=True)
new['pose_jump'] = [bool(((g1.scene == r.scene) & (g1.seq == r.seq) & (g1.i >= r.i) & (g1.j <= r.j)).any())
                    for r in new.itertuples()]
new[['scene', 'seq', 'i', 'j', 'baseline_cm', 'rot_deg', 'gap', 'bbin', 'rbin', 'pose_jump']].to_csv(
    os.path.join(ROOT, 'data', 'pairs_sweep_topup.csv'), index=False)
print(f'real: {len(miss)} sampled pairs have no depth; {len(new)} replacements ({short} cells ran short); '
      f'pose_jump {int(new.pose_jump.sum())}')
print(pd.crosstab(new.scene, new.bbin))

sy = pd.read_csv(os.path.join(ROOT, 'data', 'pairs_synth_rot.csv'))
smiss = sy[[(s, q) not in with_depth for s, q in zip(sy.scene, sy.seq)]]
seqs = {sc: sorted(q for s, q in with_depth if s == sc) for sc in sy.scene.unique()}
used_s = set(zip(sy.scene, sy.seq, sy.i, sy.axis, sy.angle_deg))
rows = []
for r in smiss.itertuples():
    while True:
        q = int(rng.choice(seqs[r.scene])); i = int(rng.integers(0, 1000))
        k = (r.scene, q, i, r.axis, r.angle_deg)
        if k not in used_s:
            used_s.add(k); rows.append(dict(scene=r.scene, seq=q, i=i, axis=r.axis, angle_deg=r.angle_deg)); break
pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'data', 'pairs_synth_rot_topup.csv'), index=False)
print(f'synth: {len(smiss)} rows without depth -> {len(rows)} replacements')
