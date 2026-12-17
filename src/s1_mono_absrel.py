"""S1.3: DUSt3R F(I, I) on a few chess frames; view-1 depth = z of pts3d; median-scale-aligned AbsRel vs
rendered GT depth. Also compares the focal estimated from the pointmap with the GT focal (525 px at 640 =
420 px at 512).

python src/s1_mono_absrel.py --n 5
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from common import ROOT, seed_all
from wrapper import PairModel, load_pair_01
from pose import focal_from_view1
from gt_depth import load_rendered, resize_depth, rgb_path, available_frames, depth_metrics, FOCAL_640

ap = argparse.ArgumentParser()
ap.add_argument('--scene', default='chess')
ap.add_argument('--seq', type=int, default=1)
ap.add_argument('--frames', type=int, nargs='*', default=None)
ap.add_argument('--n', type=int, default=5)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S1'))
args = ap.parse_args()
seed_all(args.seed)
os.makedirs(args.out, exist_ok=True)

frames = args.frames
if not frames:
    av = available_frames(args.scene, args.seq)
    frames = [av[int(k)] for k in np.linspace(0, len(av) - 1, args.n)]

m = PairModel('dust3r')
rows = []
for fr in frames:
    p = rgb_path(args.scene, args.seq, fr)
    x1, x2 = [x.cuda() for x in load_pair_01(p, p, 512)]
    with torch.no_grad():
        p1, _ = m(x1, x2)
    pts = p1['pts3d'][0].float()
    depth = pts[..., 2].cpu().numpy()
    conf = p1['conf'][0].float().cpu().numpy()
    H, W = depth.shape
    gt = resize_depth(load_rendered(args.scene, args.seq, fr), W, H)
    met = depth_metrics(depth, gt)
    f, _ = focal_from_view1(pts)
    row = dict(frame=fr, **met, mean_conf=float(conf.mean()), focal_est=f, focal_gt=FOCAL_640 * W / 640,
               gt_valid_frac=float(np.isfinite(gt).mean()), neg_depth_frac=float((depth <= 0).mean()))
    rows.append(row)
    print(json.dumps(row))

with open(os.path.join(args.out, 'mono_absrel.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
summ = dict(n=len(rows), absrel_median=float(np.median([r['absrel'] for r in rows])),
            absrel_mean=float(np.mean([r['absrel'] for r in rows])),
            d1_median=float(np.median([r['d1'] for r in rows])),
            focal_est_median=float(np.median([r['focal_est'] for r in rows])), focal_gt=rows[0]['focal_gt'])
print(json.dumps(summ, indent=1))
json.dump(summ, open(os.path.join(args.out, 'mono_absrel_summary.json'), 'w'), indent=1)
