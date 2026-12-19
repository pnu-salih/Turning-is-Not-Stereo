"""Qualitative figure: what DUSt3R outputs for a pair without and with real stereo.

Rows: one 7-Scenes chess pair per baseline bin, chosen as the chess pair whose gain is closest to the median gain
of its bin (results_5scenes_v2.csv, real pairs, no pose jumps, no duplicate frames):
  <1 cm : chess seq 2, 872->877 (0.50 cm)   >30 cm: chess seq 6, 67->88 (36.5 cm)
Columns: I, J, depth of view 1 from F(I,J) (median-scaled to GT), confidence of view 1 from F(I,I) and F(I,J)
(shared log colour scale), error difference err(I,I) - err(I,J) (blue: J lowers the error).

python src/qual_figure.py --out outputs/qual/qual_fig
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

from common import ROOT, seed_all
from depth_eval import Evaluator, read_rgb, gt_512
from gt_depth import depth_metrics
from synth_rot import to_model_input
from error_maps import err_map


def run(ev, scene, seq, i, j):
    I, J = read_rgb(scene, seq, i), read_rgb(scene, seq, j)
    gt = gt_512(scene, seq, i)
    xI, xJ = to_model_input(I).cuda(), to_model_input(J).cuda()
    with torch.no_grad():
        II, _ = ev.f(xI, xI)
        IJ, _ = ev.f(xI, xJ)
    dII = II['pts3d'][0, ..., 2].float().cpu().numpy()
    dIJ = IJ['pts3d'][0, ..., 2].float().cpu().numpy()
    cII = II['conf'][0].float().cpu().numpy()
    cIJ = IJ['conf'][0].float().cpu().numpy()
    m = np.isfinite(gt) & (gt > 0)
    s = np.median(gt[m]) / np.median(dIJ[m])
    mII, mIJ = depth_metrics(dII, gt), depth_metrics(dIJ, gt)
    st = dict(scene=scene, seq=seq, i=i, j=j, absrel_II=mII['absrel'], absrel_IJ=mIJ['absrel'],
              gain=mII['absrel'] - mIJ['absrel'], conf_II=float(cII.mean()), conf_IJ=float(cIJ.mean()))
    return dict(I=to_model_input(I)[0].permute(1, 2, 0).numpy(), J=to_model_input(J)[0].permute(1, 2, 0).numpy(),
                depth=s * dIJ, cII=cII, cIJ=cIJ, diff=err_map(dII, gt) - err_map(dIJ, gt), stats=st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='chess,2,872,877,0.50;chess,6,67,88,36.5')
    ap.add_argument('--labels', default='$<$1 cm;$>$30 cm')
    ap.add_argument('--dmax', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'qual', 'qual_fig'))
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ev = Evaluator()
    pairs = [p.split(',') for p in a.pairs.split(';')]
    rows = [run(ev, p[0], int(p[1]), int(p[2]), int(p[3])) for p in pairs]
    for r, p in zip(rows, pairs):
        r['stats']['baseline_cm'] = float(p[4])
    stats = [r['stats'] for r in rows]
    print(json.dumps(stats, indent=1))
    json.dump(stats, open(a.out + '.json', 'w'), indent=1)

    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7})
    cmd = plt.get_cmap('RdBu').copy(); cmd.set_bad('0.85')
    cmz = plt.get_cmap('viridis_r')
    cmc = plt.get_cmap('magma')
    cmax = max(np.percentile(np.r_[r['cII'].ravel(), r['cIJ'].ravel()], 99) for r in rows)
    cnorm = LogNorm(vmin=1, vmax=cmax)
    fig, ax = plt.subplots(len(rows), 6, figsize=(7.1, 1.08 * len(rows) + 0.1))
    for k, (r, lab) in enumerate(zip(rows, a.labels.split(';'))):
        st = r['stats']
        ax[k, 0].imshow(r['I']); ax[k, 1].imshow(r['J'])
        z = r['depth']
        ax[k, 2].imshow(z, cmap=cmz, vmin=np.percentile(z, 2), vmax=np.percentile(z, 98))
        imc = ax[k, 3].imshow(r['cII'], cmap=cmc, norm=cnorm)
        ax[k, 4].imshow(r['cIJ'], cmap=cmc, norm=cnorm)
        imd = ax[k, 5].imshow(r['diff'], cmap=cmd, vmin=-a.dmax, vmax=a.dmax)
        ax[k, 0].set_title('$I$', pad=2)
        ax[k, 1].set_title(f'$J$ ({st["baseline_cm"]:.1f} cm)', pad=2)
        ax[k, 2].set_title(f'depth, $F(I,J)$', pad=2)
        ax[k, 3].set_title(f'conf. $F(I,I)$: {st["conf_II"]:.1f}', pad=2)
        ax[k, 4].set_title(f'conf. $F(I,J)$: {st["conf_IJ"]:.1f}', pad=2)
        ax[k, 5].set_title(f'AbsRel {st["absrel_II"]:.3f}$\\to${st["absrel_IJ"]:.3f}', pad=2)
        ax[k, 0].set_ylabel(lab, fontsize=7, labelpad=2)
        for x in ax[k]:
            x.set_xticks([]); x.set_yticks([])
            for sp in x.spines.values():
                sp.set_visible(False)
    fig.subplots_adjust(left=0.025, right=0.905, top=0.92, bottom=0.01, wspace=0.04, hspace=0.14)
    p_top, p_bot = ax[0, 4].get_position(), ax[-1, 4].get_position()
    c1 = fig.add_axes([0.915, p_bot.y0 + 0.5 * (p_top.y1 - p_bot.y0) + 0.03, 0.01, 0.5 * (p_top.y1 - p_bot.y0) - 0.05])
    cb = fig.colorbar(imc, cax=c1); cb.ax.tick_params(labelsize=6, pad=1); cb.set_label('confidence', fontsize=6, labelpad=1)
    c2 = fig.add_axes([0.915, p_bot.y0 + 0.02, 0.01, 0.5 * (p_top.y1 - p_bot.y0) - 0.05])
    cb = fig.colorbar(imd, cax=c2, ticks=[-a.dmax, 0, a.dmax]); cb.ax.tick_params(labelsize=6, pad=1)
    cb.set_label('error diff.\n(blue: $J$ helps)', fontsize=6, labelpad=1)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=300)


if __name__ == '__main__':
    main()
