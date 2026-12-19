"""Qualitative figure: per-pixel depth error of view 1 for F(I,I) and F(I,J) on one 7-Scenes pair, and their difference.

Each depth map is median-scaled to the rendered GT on valid pixels (same protocol as gt_depth.depth_metrics).
Error map = |s*d - gt| / gt. Difference = err(I,I) - err(I,J): positive (blue) where the real second view lowers error.

python src/error_maps.py --i 67 --j 88 --layout column --out outputs/error_maps/chess_6_67_88_col_paper
(chess seq 6, 67->88: 36 cm, gain at the median of the >30 cm bin)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ROOT, seed_all
from depth_eval import Evaluator, read_rgb, gt_512, gt_pose
from gt_depth import depth_metrics
from synth_rot import to_model_input


def err_map(pred, gt):
    m = np.isfinite(gt) & (gt > 0) & np.isfinite(pred) & (pred > 0)
    s = np.median(gt[m]) / np.median(pred[m])
    e = np.full(gt.shape, np.nan)
    e[m] = np.abs(s * pred[m] - gt[m]) / gt[m]
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='chess')
    ap.add_argument('--seq', type=int, default=6)
    ap.add_argument('--i', type=int, default=70)
    ap.add_argument('--j', type=int, default=88)
    ap.add_argument('--vmax', type=float, default=0.3)
    ap.add_argument('--dmax', type=float, default=0.15)
    ap.add_argument('--layout', choices=['row', 'column'], default='row')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'error_maps', 'chess_6_70_88_paper'))
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    I, J = read_rgb(a.scene, a.seq, a.i), read_rgb(a.scene, a.seq, a.j)
    gt = gt_512(a.scene, a.seq, a.i)
    ev = Evaluator()
    xI, xJ = to_model_input(I).cuda(), to_model_input(J).cuda()
    with torch.no_grad():
        II, _ = ev.f(xI, xI)
        IJ, _ = ev.f(xI, xJ)
    dII = II['pts3d'][0, ..., 2].float().cpu().numpy()
    dIJ = IJ['pts3d'][0, ..., 2].float().cpu().numpy()
    eII, eIJ = err_map(dII, gt), err_map(dIJ, gt)
    diff = eII - eIJ
    mII, mIJ = depth_metrics(dII, gt), depth_metrics(dIJ, gt)
    valid = np.isfinite(diff)
    C = gt_pose(a.scene, a.seq, a.i, a.j)
    stats = dict(scene=a.scene, seq=a.seq, i=a.i, j=a.j,
                 absrel_II=mII['absrel'], absrel_IJ=mIJ['absrel'], gain=mII['absrel'] - mIJ['absrel'],
                 frac_pixels_better=float((diff[valid] > 0).mean()),
                 frac_pixels_better_by_0p05=float((diff[valid] > 0.05).mean()),
                 frac_pixels_worse_by_0p05=float((diff[valid] < -0.05).mean()),
                 n_valid=int(valid.sum()))
    print(json.dumps(stats, indent=1))
    print('gt_pose:', C)
    json.dump(stats, open(a.out + '.json', 'w'), indent=1)

    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7})
    cm = plt.get_cmap('magma').copy(); cm.set_bad('0.85')
    cd = plt.get_cmap('RdBu').copy(); cd.set_bad('0.85')
    if a.layout == 'column':
        fig, ax = plt.subplots(2, 3, figsize=(3.35, 1.80))
        ax = [ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1], ax[1, 2], ax[0, 2]]
    else:
        fig, ax = plt.subplots(1, 5, figsize=(7.1, 1.42))
    ax[0].imshow(to_model_input(I)[0].permute(1, 2, 0).numpy()); ax[0].set_title('$I$ (view 1)', pad=2)
    ax[1].imshow(to_model_input(J)[0].permute(1, 2, 0).numpy()); ax[1].set_title(f'real $J$', pad=2)
    im1 = ax[2].imshow(eII, cmap=cm, vmin=0, vmax=a.vmax)
    ax[3].imshow(eIJ, cmap=cm, vmin=0, vmax=a.vmax)
    im2 = ax[4].imshow(diff, cmap=cd, vmin=-a.dmax, vmax=a.dmax)
    if a.layout == 'column':
        ax[2].set_title(f'error $F(I,I)$: {mII["absrel"]:.3f}', pad=2)
        ax[3].set_title(f'error $F(I,J)$: {mIJ["absrel"]:.3f}', pad=2)
        ax[4].set_title('difference', pad=2)
        ax[5].axis('off')
        fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.015, wspace=0.04, hspace=0.2)
        p5 = ax[5].get_position()
        c1 = fig.add_axes([p5.x0 + 0.03, p5.y0 + 0.74 * p5.height, p5.width - 0.06, 0.05])
        cb = fig.colorbar(im1, cax=c1, orientation='horizontal', ticks=[0, 0.1, 0.2, 0.3])
        cb.ax.tick_params(labelsize=6, pad=1); cb.ax.set_title('error', fontsize=6, pad=2)
        c2 = fig.add_axes([p5.x0 + 0.03, p5.y0 + 0.24 * p5.height, p5.width - 0.06, 0.05])
        cb = fig.colorbar(im2, cax=c2, orientation='horizontal', ticks=[-a.dmax, 0, a.dmax])
        cb.ax.tick_params(labelsize=6, pad=1); cb.ax.set_title('difference (blue: $J$ helps)', fontsize=6, pad=2)
        for x in ax[:5]:
            x.set_xticks([]); x.set_yticks([])
    else:
        ax[2].set_title(f'error, $F(I,I)$: AbsRel {mII["absrel"]:.3f}', pad=2)
        ax[3].set_title(f'error, $F(I,J)$: AbsRel {mIJ["absrel"]:.3f}', pad=2)
        ax[4].set_title('difference (blue: $J$ helps)', pad=2)
        for x in ax:
            x.set_xticks([]); x.set_yticks([])
        fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.17, wspace=0.05)
        p2, p3, p4 = ax[2].get_position(), ax[3].get_position(), ax[4].get_position()
        c1 = fig.add_axes([p2.x0 + 0.02, 0.09, p3.x1 - p2.x0 - 0.04, 0.035])
        fig.colorbar(im1, cax=c1, orientation='horizontal', ticks=[0, 0.1, 0.2, 0.3]).ax.tick_params(labelsize=6, pad=1)
        c2 = fig.add_axes([p4.x0 + 0.02, 0.09, p4.x1 - p4.x0 - 0.04, 0.035])
        fig.colorbar(im2, cax=c2, orientation='horizontal', ticks=[-a.dmax, 0, a.dmax]).ax.tick_params(labelsize=6, pad=1)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=300)


if __name__ == '__main__':
    main()
