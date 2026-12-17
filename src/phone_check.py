"""Check one phone recording: trajectory, LiDAR-depth/RGB alignment, and DUSt3R on a few pairs.

python src/phone_check.py --rec test  ->  outputs/phone_check/<rec>/{trajectory.png, alignment.png, pairs.csv, summary.json}
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, seed_all
from phone_data import Recording, rel_pose

ap = argparse.ArgumentParser()
ap.add_argument('--rec', default='test')
ap.add_argument('--rel_jump', type=float, default=0.05)
ap.add_argument('--gaps', default='1,3,10,30,60,120')
ap.add_argument('--starts', default='0.15,0.5')  # start frames as fractions of the recording
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
seed_all(args.seed)
out = os.path.join(ROOT, 'outputs', 'phone_check', args.rec)
os.makedirs(out, exist_ok=True)
rec = Recording(args.rec)
summary = dict(rec=args.rec, dir=rec.dir, n_frames=rec.n)

# 1. trajectory
C = np.array([rec.c2w(k)[:3, 3] for k in range(rec.n)])
step = np.linalg.norm(np.diff(C, axis=0), axis=1)
rot0 = [rel_pose(rec, 0, k)[3] for k in range(rec.n)]
summary.update(path_cm=float(step.sum() * 100), extent_cm=float(np.ptp(C, axis=0).max() * 100),
               max_dist_from_start_cm=float(np.linalg.norm(C - C[0], axis=1).max() * 100),
               max_rot_from_start_deg=float(max(rot0)), median_step_mm=float(np.median(step) * 1000),
               max_step_mm=float(step.max() * 1000))
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot((C[:, 0] - C[0, 0]) * 100, (C[:, 2] - C[0, 2]) * 100); ax[0].set_aspect('equal')
ax[0].set_title('camera path, top view (cm)'); ax[0].set_xlabel('x'); ax[0].set_ylabel('z')
ax[1].plot(np.linalg.norm(C - C[0], axis=1) * 100); ax[1].set_title('distance from frame 0 (cm)')
ax[2].plot(rot0); ax[2].set_title('rotation from frame 0 (deg)')
for a in ax[1:]:
    a.set_xlabel('frame')
fig.tight_layout(); fig.savefig(os.path.join(out, 'trajectory.png'), dpi=110); plt.close(fig)


# 2. alignment of LiDAR depth edges with RGB edges (as in S1)
def depth_edges(d):
    e = np.zeros(d.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = d[:d.shape[0] - dy, :d.shape[1] - dx], d[dy:, dx:]
        j = (np.abs(a - b) / np.minimum(a, b) > args.rel_jump) & np.isfinite(a) & np.isfinite(b)
        e[:d.shape[0] - dy, :d.shape[1] - dx] |= j
    return e


def best_shift(edges, dist, r=12):
    ys, xs = np.nonzero(edges)
    best = (np.inf, 0, 0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            y, x = ys + dy, xs + dx
            ok = (y >= 0) & (y < dist.shape[0]) & (x >= 0) & (x < dist.shape[1])
            v = dist[y[ok], x[ok]].mean()
            if v < best[0]:
                best = (v, dx, dy)
    return best


frames = [int(rec.n * f) for f in (0.1, 0.5, 0.9)]
rgbs = rec.load_rgb(frames)
fig, axes = plt.subplots(len(frames), 2, figsize=(12, 4.6 * len(frames)))
al = []
for r_, k, im in zip(axes, frames, rgbs):
    im512 = cv2.resize(im, (512, 384), interpolation=cv2.INTER_AREA)
    d = rec.depth512(k, conf_min=0)
    e = depth_edges(d)
    can = cv2.Canny(cv2.cvtColor(im512, cv2.COLOR_RGB2GRAY), 50, 150)
    dist = cv2.distanceTransform((can == 0).astype(np.uint8), cv2.DIST_L2, 3)
    b = best_shift(e, dist)
    al.append(dict(frame=k, chamfer_px=float(dist[e].mean()), best_dx=b[1], best_dy=b[2], best_chamfer_px=float(b[0]),
                   valid_high_conf=float(np.isfinite(rec.depth512(k)).mean()),
                   depth_median_m=float(np.nanmedian(d))))
    ov = im512.copy(); ov[e] = (255, 0, 0)
    r_[0].imshow(ov); r_[0].set_title(f'frame {k}: LiDAR depth edges (red) on RGB; edge->RGB {al[-1]["chamfer_px"]:.2f} px')
    r_[1].imshow(d, cmap='turbo'); r_[1].set_title(f'LiDAR depth (m), high-conf {al[-1]["valid_high_conf"]:.0%}')
    for a in r_:
        a.axis('off')
fig.tight_layout(); fig.savefig(os.path.join(out, 'alignment.png'), dpi=90); plt.close(fig)
summary['alignment'] = al

# 3. DUSt3R on a few pairs (same evaluator as S3/S4)
from depth_eval import Evaluator
ev = Evaluator()
pairs = []
for s in (int(rec.n * f) for f in map(float, args.starts.split(','))):
    for g in map(int, args.gaps.split(',')):
        if s + g < rec.n:
            pairs.append((s, s + g))
rec.load_rgb(sorted({f for p in pairs for f in p}))
rows = []
for i, j in pairs:
    I, J = rec.load_rgb([i, j])
    R, t, b_cm, r_deg = rel_pose(rec, i, j)
    r = ev.pair(I, J, rec.depth512(i), rec.depth512(j), R_gt=R, t_gt=t)
    r.update(i=i, j=j, gap=j - i, baseline_cm=b_cm, rot_deg=r_deg, focal_arkit=float(rec.K512(i)[0, 0]))
    rows.append(r)
df = pd.DataFrame(rows)
cols = ['i', 'j', 'gap', 'baseline_cm', 'rot_deg', 'absrel_II', 'absrel_IJ', 'gain_I', 'conf_IJ', 'order_disagree',
        'pose_ok', 'rot_err', 'tdir_err', 'focal_est', 'focal_arkit']
df[cols + [c for c in df.columns if c not in cols]].to_csv(os.path.join(out, 'pairs.csv'), index=False)
summary['pairs_median'] = {c: float(df[c].median()) for c in ['absrel_II', 'absrel_IJ', 'gain_I', 'rot_err', 'tdir_err', 'focal_est', 'focal_arkit']}
json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
pd.set_option('display.width', 200)
print(json.dumps({k: v for k, v in summary.items() if k != 'pairs_median'}, indent=1))
print(df[cols].round(4).to_string(index=False))
