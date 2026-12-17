"""Figures for the plain-language explainer (outputs/explainer/).

python src/make_explainer_figs.py
"""
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import ROOT, seed_all
from depth_eval import Evaluator, read_rgb, gt_512
from gt_depth import depth_metrics
from synth_rot import rot_matrix, warp_pure_rotation, to_model_input

OUT = os.path.join(ROOT, 'outputs', 'explainer')
os.makedirs(OUT, exist_ok=True)
seed_all(0)
ev = Evaluator()


def small(img):
    return cv2.resize(img, (512, 384), interpolation=cv2.INTER_AREA)


def depth_of(x1, x2):
    with torch.no_grad():
        p1, _ = ev.f(to_model_input(x1).cuda(), to_model_input(x2).cuda())
    return p1['pts3d'][0, ..., 2].float().cpu().numpy(), p1['conf'][0].float().cpu().numpy()


# ---- 1. pair types: real "turned head", real "walked", synthetic rotation ----
pairs = [('chess', 4, 215, 242, 'Real: turned on the spot\nbaseline 1.0 cm, rotation 30°'),
         ('chess', 4, 684, 741, 'Real: walked sideways\nbaseline 99 cm, rotation 1.6°')]
fig, ax = plt.subplots(3, 2, figsize=(9, 10.5))
for r, (sc, sq, i, j, t) in enumerate(pairs):
    ax[r, 0].imshow(small(read_rgb(sc, sq, i))); ax[r, 0].set_title(f'Image I (frame {i})')
    ax[r, 1].imshow(small(read_rgb(sc, sq, j))); ax[r, 1].set_title(f'Image J (frame {j})')
    ax[r, 0].set_ylabel(t, fontsize=11)
I = read_rgb('chess', 1, 348)
J, _ = warp_pure_rotation(I, rot_matrix(yaw=20))
ax[2, 0].imshow(small(I)); ax[2, 0].set_title('Image I (frame 348)')
ax[2, 1].imshow(small(J)); ax[2, 1].set_title('Image J = I, camera turned 20° (computed)')
ax[2, 0].set_ylabel('Synthetic: perfect head turn\nbaseline 0 cm, rotation 20°', fontsize=11)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'pair_types.png'), dpi=90); plt.close()

# ---- 2. what the measurement looks like: one pair where the second view helps a lot ----
sc, sq, i, j = 'chess', 1, 863, 881
I, J, gt = read_rgb(sc, sq, i), read_rgb(sc, sq, j), gt_512(sc, sq, i)
dII, _ = depth_of(I, I)
dIJ, _ = depth_of(I, J)
mII, mIJ = depth_metrics(dII, gt), depth_metrics(dIJ, gt)
vmin, vmax = np.nanpercentile(gt, 2), np.nanpercentile(gt, 98)
eII = np.abs(dII * mII['scale'] - gt) / gt
eIJ = np.abs(dIJ * mIJ['scale'] - gt) / gt
fig, ax = plt.subplots(2, 4, figsize=(17, 7.2))
ax[0, 0].imshow(small(I)); ax[0, 0].set_title('Image I (what we want depth for)')
ax[1, 0].imshow(small(J)); ax[1, 0].set_title('Image J (second view, 10 cm away)')
ax[0, 1].imshow(gt, cmap='turbo', vmin=vmin, vmax=vmax); ax[0, 1].set_title('True depth (from 3D scan)\nwhite = no data')
ax[1, 1].axis('off')
ax[0, 2].imshow(dII * mII['scale'], cmap='turbo', vmin=vmin, vmax=vmax)
ax[0, 2].set_title(f'DUSt3R, I alone: F(I, I)\nerror (AbsRel) = {mII["absrel"]:.3f}')
ax[1, 2].imshow(dIJ * mIJ['scale'], cmap='turbo', vmin=vmin, vmax=vmax)
ax[1, 2].set_title(f'DUSt3R, I with J: F(I, J)\nerror (AbsRel) = {mIJ["absrel"]:.3f}')
ax[0, 3].imshow(eII, cmap='magma', vmin=0, vmax=0.5); ax[0, 3].set_title('Error map, I alone (bright = wrong)')
im = ax[1, 3].imshow(eIJ, cmap='magma', vmin=0, vmax=0.5); ax[1, 3].set_title('Error map, I with J')
plt.colorbar(im, ax=ax[:, 3], fraction=0.03, label='relative depth error')
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle(f'Stereo gain = {mII["absrel"]:.3f} − {mIJ["absrel"]:.3f} = {mII["absrel"] - mIJ["absrel"]:+.3f}  '
             '(positive: the second view helped)', fontsize=14)
plt.savefig(os.path.join(OUT, 'gain_example.png'), dpi=85, bbox_inches='tight'); plt.close()

# ---- 3. first look at the trend (S3 test pairs only) ----
d = pd.read_csv(os.path.join(ROOT, 'outputs', 'S3', 'test_pairs.csv'))
r, s = d[d.kind == 'real'], d[d.kind == 'synth']
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.axhline(0, color='k', lw=0.8)
ax.scatter(r.baseline_cm, r.gain_I, s=40, label=f'real chess pairs (n={len(r)})')
ax.scatter(np.full(len(s), 0.25) * np.exp(np.random.default_rng(0).normal(0, 0.15, len(s))), s.gain_I, s=40,
           marker='x', label=f'synthetic pure rotation, 2–30° (n={len(s)}), drawn at "0 cm"')
ax.set_xscale('log'); ax.set_xlabel('baseline: how far the camera moved (cm, log scale)')
ax.set_ylabel('stereo gain (> 0: second view helped)')
ax.set_title('First look (30 test pairs only, not the result yet)')
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'gain_preview.png'), dpi=100); plt.close()
print('saved', sorted(os.listdir(OUT)), mII['absrel'], mIJ['absrel'])
