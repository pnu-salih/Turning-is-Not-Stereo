"""S1.2: check that rendered depth is aligned to RGB and raw depth is not.

For each frame: RGB at 512x384 exactly as the model sees it (load_images), with depth-discontinuity edges
of (a) rendered depth and (b) raw Kinect depth drawn on top. Quantitative check: mean distance (px) from
each depth edge pixel to the nearest RGB Canny edge (lower = better aligned), plus the best integer
shift of the raw depth edges (searched in +-20 px at 512 width).

python src/s1_alignment.py --frames 0 400 800
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT
from gt_depth import load_rendered, load_raw, resize_depth, rgb_path, available_frames
from dust3r.utils.image import load_images

ap = argparse.ArgumentParser()
ap.add_argument('--scene', default='chess')
ap.add_argument('--seq', type=int, default=1)
ap.add_argument('--frames', type=int, nargs='*', default=None)
ap.add_argument('--n', type=int, default=3)
ap.add_argument('--rel_jump', type=float, default=0.05, help='depth edge = relative depth jump > this')
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S1'))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

frames = args.frames
if not frames:
    av = available_frames(args.scene, args.seq)
    frames = [av[int(k)] for k in np.linspace(0, len(av) - 1, args.n)]


def depth_edges(d):
    """Pixels where depth jumps by more than rel_jump relative to a 4-neighbour (ignores invalid)."""
    e = np.zeros(d.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = d[:d.shape[0] - dy, :d.shape[1] - dx], d[dy:, dx:]
        j = np.abs(a - b) / np.minimum(a, b) > args.rel_jump
        j &= np.isfinite(a) & np.isfinite(b)
        e[:d.shape[0] - dy, :d.shape[1] - dx] |= j
    return e


def chamfer(edges, dist_rgb):
    return float(dist_rgb[edges].mean()) if edges.any() else float('nan')


def best_shift(edges, dist_rgb, r=20):
    best = (np.inf, 0, 0)
    ys, xs = np.nonzero(edges)
    H, W = edges.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            y, x = ys + dy, xs + dx
            ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
            v = dist_rgb[y[ok], x[ok]].mean()
            if v < best[0]:
                best = (v, dx, dy)
    return dict(chamfer=float(best[0]), dx=best[1], dy=best[2])


rows = []
fig, axes = plt.subplots(len(frames), 2, figsize=(12, 4.6 * len(frames)))
axes = np.atleast_2d(axes)
for r, fr in enumerate(frames):
    img = load_images([rgb_path(args.scene, args.seq, fr)], size=512, verbose=False)[0]
    rgb = ((img['img'][0].permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
    H, W = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 50, 150) > 0
    dist_rgb = cv2.distanceTransform((~canny).astype(np.uint8), cv2.DIST_L2, 5)
    rend = resize_depth(load_rendered(args.scene, args.seq, fr), W, H)
    raw = resize_depth(load_raw(args.scene, args.seq, fr), W, H)
    row = dict(frame=fr, rgb_hw=[H, W])
    for c, (name, d, col) in enumerate((('rendered', rend, (0, 255, 0)), ('raw', raw, (255, 0, 0)))):
        e = depth_edges(d)
        bs = best_shift(e, dist_rgb)
        row[name] = dict(valid_frac=float(np.isfinite(d).mean()), n_edge_px=int(e.sum()),
                         chamfer_px=chamfer(e, dist_rgb), best_shift=bs)
        ov = rgb.copy()
        ov[cv2.dilate(e.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = col
        axes[r, c].imshow(ov)
        axes[r, c].set_title(f'frame {fr}: {name} depth edges | edge->RGB-edge {row[name]["chamfer_px"]:.2f} px'
                             f' (best shift dx={bs["dx"]}, dy={bs["dy"]}: {bs["chamfer"]:.2f} px)', fontsize=8)
        axes[r, c].axis('off')
    rows.append(row)
    print(json.dumps(row))
plt.tight_layout()
plt.savefig(os.path.join(args.out, 'alignment.png'), dpi=110)
json.dump(rows, open(os.path.join(args.out, 'alignment.json'), 'w'), indent=1)
print('saved', os.path.join(args.out, 'alignment.png'))
