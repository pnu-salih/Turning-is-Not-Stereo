"""S1.1: confirm env, GPU, checkpoint and that the old wrapper + pose code run one chess pair.

python src/s1_setup_check.py --i 0 --j 10
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import ROOT, seed_all
from wrapper import PairModel, load_pair_01
from pose import pose_dust3r, rot_angle_deg, gt_relative_R

ap = argparse.ArgumentParser()
ap.add_argument('--seq', default=os.path.join(ROOT, 'data', '7scenes', 'chess', 'seq-01'))
ap.add_argument('--i', type=int, default=0)
ap.add_argument('--j', type=int, default=10)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S1'))
args = ap.parse_args()
seed_all(args.seed)
os.makedirs(args.out, exist_ok=True)

f = lambda k, ext: os.path.join(args.seq, f'frame-{k:06d}.{ext}')
info = dict(torch=torch.__version__, cuda=torch.cuda.is_available(), gpu=torch.cuda.get_device_name(0))
m = PairModel('dust3r')
x1, x2 = [x.cuda() for x in load_pair_01(f(args.i, 'color.png'), f(args.j, 'color.png'), 512)]
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    m(x1, x2)  # warm-up
    torch.cuda.synchronize(); t0 = time.time()
    p1, p2 = m(x1, x2)
    torch.cuda.synchronize(); dt = time.time() - t0
r = pose_dust3r(p1, p2, seed=args.seed)
Rgt, tgt = gt_relative_R(np.loadtxt(f(args.i, 'pose.txt')), np.loadtxt(f(args.j, 'pose.txt')))
info.update(pair=[args.i, args.j], input_hw=list(x1.shape[-2:]), infer_s=dt,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9, focal_512=r['focal'],
            rot_err_deg=rot_angle_deg(r['R'], Rgt), gt_rot_deg=rot_angle_deg(np.eye(3), Rgt),
            gt_baseline_cm=float(np.linalg.norm(tgt) * 100))
print(json.dumps(info, indent=1))
json.dump(info, open(os.path.join(args.out, 'setup_check.json'), 'w'), indent=1)
