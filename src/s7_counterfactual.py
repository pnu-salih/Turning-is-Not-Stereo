"""S7: counterfactual second views. Keep image I, replace the second view J with something that carries no (or
wrong) geometry, and measure how much view-1 depth changes.

Second views X (all 640x480, then the same resize as load_images):
  real    : the real J of the pair (reference)
  self    : I itself                       -> F(I, I), the single-image baseline
  mirror  : I flipped left-right           (same content, impossible geometry)
  crop    : I cropped to 80% (window shifted right by 10% of the width) and resized back (zoom + shift of I)
  other   : a random frame from a different scene (unrelated content)
  grey    : constant mid-grey image
Per X: AbsRel and delta<1.25 of view-1 depth vs GT, mean view-1 confidence, and the change of view-1 depth vs
F(I, J): median |a - b| / b after normalising both depth maps by their median (scale-free).

python -u src/s7_counterfactual.py --scenes chess --n 300 --out outputs/S7/results.csv
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch

from common import ROOT, seed_all
from depth_eval import Evaluator, read_rgb, gt_512, has_depth
from gt_depth import depth_metrics
from synth_rot import to_model_input

VARIANTS = ['real', 'self', 'mirror', 'crop', 'other', 'grey']


def crop_shift(I, frac=0.8, shift=0.1):
    H, W = I.shape[:2]
    h, w = int(H * frac), int(W * frac)
    x0 = int((W - w) / 2 + shift * W)
    y0 = (H - h) // 2
    return cv2.resize(I[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S4', 'results.csv'),
                    help='S4 results: pairs are drawn from its real rows')
    ap.add_argument('--scenes', nargs='+', default=['chess', 'heads', 'office'])
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S7', 'results.csv'))
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rng = np.random.default_rng(a.seed)

    s4 = pd.read_csv(a.results)
    pairs = s4[(s4.kind == 'real') & s4.scene.isin(a.scenes)]
    pairs = pairs.sample(frac=1, random_state=a.seed).groupby('bbin').head(int(np.ceil(a.n / 5))).head(a.n)
    # "other" images: frames of a different scene (RGB of all 3 scenes is on disk)
    pool = pd.read_csv(os.path.join(ROOT, 'data', 'pairs_sweep.csv'))[['scene', 'seq', 'i']].drop_duplicates()
    done = set(pd.read_csv(a.out).key) if os.path.exists(a.out) else set()
    pairs = pairs[~pairs.key.isin(done)]
    print(f'{len(pairs)} pairs to run ({len(done)} done)', flush=True)

    ev = Evaluator()
    grey = np.full((480, 640, 3), 128, np.uint8)
    t0 = time.time()
    for k, r in enumerate(pairs.itertuples()):
        I = read_rgb(r.scene, r.seq, r.i)
        gt = gt_512(r.scene, r.seq, r.i)
        o = pool[pool.scene != r.scene].iloc[rng.integers(len(pool[pool.scene != r.scene]))]
        X = dict(real=read_rgb(r.scene, r.seq, r.j), self=I, mirror=I[:, ::-1].copy(), crop=crop_shift(I),
                 other=read_rgb(o.scene, o.seq, o.i), grey=grey)
        xI = to_model_input(I).cuda()
        row = dict(key=r.key, scene=r.scene, seq=r.seq, i=r.i, j=r.j, baseline_cm=r.baseline_cm, rot_deg=r.rot_deg,
                   bbin=r.bbin, other=f'{o.scene}/{o.seq}/{o.i}')
        depth = {}
        for v in VARIANTS:
            with torch.no_grad():
                p1, _ = ev.f(xI, to_model_input(X[v]).cuda())
            d = p1['pts3d'][0, ..., 2].float().cpu().numpy()
            depth[v] = d / np.median(d)
            m = depth_metrics(d, gt)
            row.update({f'absrel_{v}': m['absrel'], f'd1_{v}': m['d1'],
                        f'conf_{v}': float(p1['conf'][0].float().mean())})
        for v in VARIANTS[1:]:
            row[f'change_{v}'] = float(np.median(np.abs(depth[v] - depth['real']) / depth['real']))
        pd.DataFrame([row]).to_csv(a.out, mode='a', header=not os.path.exists(a.out), index=False,
                                   float_format='%.6g')
        if (k + 1) % 25 == 0 or k + 1 == len(pairs):
            el = time.time() - t0
            print(f'[S7] {k + 1}/{len(pairs)} pairs, {el:.0f}s, ~{el / (k + 1) * (len(pairs) - k - 1) / 60:.1f} min left',
                  flush=True)


if __name__ == '__main__':
    main()
