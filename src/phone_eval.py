"""Phone-capture case study: sample pairs from LiDAR/ARKit recordings and run the S3/S4 evaluation on them.

python src/phone_eval.py --recs desk_turn,desk_side,desk_walk
  -> data/phone_pairs.csv (scene, rec, i, j, baseline_cm, rot_deg, gap, bbin, rbin)
  -> outputs/phone/results.csv (one row per pair, same columns as outputs/S4/results.csv; resumable)
Pairs: all (i, j) with 1 <= j - i <= max_gap, binned by baseline (S2 bins) and rotation; up to --per_bin pairs per
(recording, baseline bin), spread evenly over rotation bins (seed 0). GT = LiDAR depth, high confidence only.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

from common import ROOT, seed_all
from phone_data import Recording, rel_pose

BB = [0, 1, 3, 10, 30, np.inf]
BL = ['<1', '1-3', '3-10', '10-30', '>30']
RB = [0, 2, 5, 10, 20, np.inf]
RL = ['0-2', '2-5', '5-10', '10-20', '>20']

ap = argparse.ArgumentParser()
ap.add_argument('--recs', default='desk_turn,desk_side,desk_walk')
ap.add_argument('--max_gap', type=int, default=300)
ap.add_argument('--per_bin', type=int, default=60)
ap.add_argument('--pairs', default=os.path.join(ROOT, 'data', 'phone_pairs.csv'))
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'phone', 'results.csv'))
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
seed_all(args.seed)
rng = np.random.default_rng(args.seed)


def all_pairs(rec):
    od = rec.od
    C = od[['x', 'y', 'z']].to_numpy()
    q = od[['qx', 'qy', 'qz', 'qw']].to_numpy()
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rows = []
    for g in range(1, min(args.max_gap, rec.n - 1) + 1):
        i = np.arange(rec.n - g)
        j = i + g
        b = np.linalg.norm(C[j] - C[i], axis=1) * 100
        r = np.degrees(2 * np.arccos(np.clip(np.abs((q[i] * q[j]).sum(1)), 0, 1)))
        rows.append(pd.DataFrame(dict(i=i, j=j, gap=g, baseline_cm=b, rot_deg=r)))
    df = pd.concat(rows, ignore_index=True)
    df['bbin'] = pd.cut(df.baseline_cm, BB, labels=BL, right=False).astype(str)
    df['rbin'] = pd.cut(df.rot_deg, RB, labels=RL, right=False).astype(str)
    return df


def sample(df, n):
    """Up to n pairs, as even as possible over rotation bins (water-filling)."""
    if df.empty:
        return df
    groups = {k: g.sample(frac=1, random_state=int(rng.integers(1 << 31))) for k, g in df.groupby('rbin')}
    take, left = {k: 0 for k in groups}, n
    while left > 0:
        open_ = [k for k in groups if take[k] < len(groups[k])]
        if not open_:
            break
        for k in open_:
            if left == 0:
                break
            take[k] += 1
            left -= 1
    return pd.concat([groups[k].iloc[:take[k]] for k in groups])


recs = {name: Recording(name) for name in args.recs.split(',')}
if not os.path.exists(args.pairs):
    parts, counts = [], []
    for name, rec in recs.items():
        df = all_pairs(rec)
        counts.append(df.groupby('bbin').size().rename(name))
        for b in BL:
            s = sample(df[df.bbin == b], args.per_bin)
            s.insert(0, 'rec', name)
            parts.append(s)
    pairs = pd.concat(parts, ignore_index=True)
    pairs.insert(0, 'scene', pairs.rec.str.split('_').str[0])
    pairs.to_csv(args.pairs, index=False)
    print('all pairs per baseline bin (gap <= %d):' % args.max_gap)
    print(pd.concat(counts, axis=1).reindex(BL).fillna(0).astype(int).to_string())
pairs = pd.read_csv(args.pairs)
print('sampled:'); print(pairs.groupby(['rec', 'bbin']).size().unstack().reindex(columns=BL).fillna(0).astype(int).to_string())

pairs['key'] = pairs.rec + '_' + pairs.i.astype(int).astype(str) + '_' + pairs.j.astype(int).astype(str)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
done = set(pd.read_csv(args.out).key) if os.path.exists(args.out) else set()
todo = pairs[~pairs.key.isin(done)]
print(f'{len(todo)} pairs to run ({len(done)} done)')

from depth_eval import Evaluator
ev = Evaluator()
# DUSt3R prints a FutureWarning (deprecated autocast) on every forward pass; silence it so progress lines stay readable
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
t0, last, n_done = time.time(), 0, 0
for n, (rname, g) in enumerate(todo.groupby('rec')):
    rec = recs[rname]
    rec.load_rgb(sorted(set(g.i) | set(g.j)))
    for k, p in enumerate(g.itertuples()):
        I, J = rec.load_rgb([p.i, p.j])
        R, t, b_cm, r_deg = rel_pose(rec, int(p.i), int(p.j))
        r = ev.pair(I, J, rec.depth512(int(p.i)), rec.depth512(int(p.j)), R_gt=R, t_gt=t)
        r.update({c: getattr(p, c) for c in ('key', 'scene', 'rec', 'i', 'j', 'gap', 'baseline_cm', 'rot_deg', 'bbin', 'rbin')})
        r['validI'] = float(np.isfinite(rec.depth512(int(p.i))).mean())
        row = pd.DataFrame([r])
        if os.path.exists(args.out):  # keep the file's column order; a failed PnP has no pose fields -> NaN
            row = row.reindex(columns=pd.read_csv(args.out, nrows=0).columns)
        row.to_csv(args.out, mode='a', header=not os.path.exists(args.out), index=False)
        n_done += 1
        if time.time() - last > 30 or n_done == len(todo):
            last = time.time()
            el = last - t0
            print(f'[{time.strftime("%H:%M:%S")}] {n_done}/{len(todo)} pairs ({100 * n_done / len(todo):.0f}%), now {rname}, '
                  f'elapsed {el / 60:.1f} min, ~{el / n_done * (len(todo) - n_done) / 60:.1f} min left', flush=True)
    rec._frames.clear()
print(f'done in {time.time() - t0:.0f}s')
