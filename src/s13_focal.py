"""S13: is the rotation / crop effect about focal length (intrinsics) rather than depth?

DUSt3R is uncalibrated: the view-1 pointmap implies a focal length (estimate_focal_knowing_depth, as in pose.py).
For a single image, focal and depth relief are coupled; a second view related by a pure rotation constrains the
focal (H = K R K^-1), and a zoomed crop changes the focal between the views.

--mode turns: the 300 black-free synthetic turn pairs (same construction as synth_clean.py: A, B = I turned by
  -/+angle/2, common centred crop, resized). True focal of A at 512x384 = 420 / crop_frac. Runs F(A,A), F(A,B),
  F(A, mirrored B); stores focal estimates and AbsRel (AbsRel must match outputs/check_clean_synth/results_control.csv).
--mode crop: the S7 pairs (outputs/S7/results.csv). True focal of I = 420. Runs F(I,I), F(I,J real), F(I,crop);
  stores view-1 focal, std of log view-1 depth (relief; GT value too), and for (I,crop) and (I,J) the DUSt3R+PnP
  translation |t|/med(d) and its forward share |t_z|/|t|.
python src/s13_focal.py --mode turns --out outputs/S13/focal_turns.csv
python src/s13_focal.py --mode crop --out outputs/S13/focal_crop.csv
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
import torch

from common import ROOT, seed_all
from depth_eval import Evaluator, read_rgb, gt_512
from gt_depth import load_rendered, depth_metrics
from pose import focal_from_view1, pose_dust3r
from s7_counterfactual import crop_shift
from synth_clean import depth_of_rotated, centred_window
from synth_rot import K_of, rot_matrix, warp_pure_rotation, to_model_input


def focal(p):
    return focal_from_view1(p['pts3d'][0])[0]


def depth(p):
    return p['pts3d'][0, ..., 2].float().cpu().numpy()


def logstd(dmap, gt):
    m = np.isfinite(gt) & (gt > 0) & (dmap > 0)
    return float(np.std(np.log(dmap[m])))


def run_turns(a, ev):
    rows = pd.read_csv(a.turns)[['key', 'scene', 'seq', 'i', 'axis', 'angle_deg', 'crop_frac', 'absrel_AA',
                                 'absrel_AB', 'absrel_AM']]
    K = K_of()
    out = []
    for k, r in enumerate(rows.itertuples()):
        I = read_rgb(r.scene, int(r.seq), int(r.i))
        D = load_rendered(r.scene, int(r.seq), int(r.i))
        Rh = rot_matrix(**{r.axis: r.angle_deg / 2})
        A, vA = warp_pure_rotation(I, Rh.T)
        B, vB = warp_pure_rotation(I, Rh)
        DA = depth_of_rotated(D, Rh, K)
        x0, y0, w, h = centred_window(vA & vB)
        A5 = cv2.resize(A[y0:y0 + h, x0:x0 + w], (640, 480), interpolation=cv2.INTER_CUBIC)
        B5 = cv2.resize(B[y0:y0 + h, x0:x0 + w], (640, 480), interpolation=cv2.INTER_CUBIC)
        gtA = cv2.resize(DA[y0:y0 + h, x0:x0 + w].astype(np.float32), (512, 384), interpolation=cv2.INTER_NEAREST)
        xA, xB = to_model_input(A5).cuda(), to_model_input(B5).cuda()
        xM = to_model_input(np.ascontiguousarray(B5[:, ::-1])).cuda()
        with torch.no_grad():
            AA, _ = ev.f(xA, xA)
            AB, _ = ev.f(xA, xB)
            AM, _ = ev.f(xA, xM)
        row = dict(key=r.key, scene=r.scene, axis=r.axis, angle_deg=r.angle_deg, crop_frac=w / 640.0,
                   f_true=420.0 / (w / 640.0))
        for tag, p in (('AA', AA), ('AB', AB), ('AM', AM)):
            row[f'f_{tag}'] = focal(p)
            row[f'absrel_{tag}'] = depth_metrics(depth(p), gtA)['absrel']
            row[f'logstd_{tag}'] = logstd(depth(p), gtA)
            row[f'check_{tag}'] = getattr(r, f'absrel_{tag}')
        row['logstd_gt'] = logstd(gtA, gtA)
        out.append(row)
        if (k + 1) % 50 == 0:
            print(f'turns {k + 1}/{len(rows)}', flush=True)
    return pd.DataFrame(out)


def run_crop(a, ev):
    rows = pd.read_csv(a.s7)
    out = []
    for k, r in enumerate(rows.itertuples()):
        I = read_rgb(r.scene, int(r.seq), int(r.i))
        J = read_rgb(r.scene, int(r.seq), int(r.j))
        gt = gt_512(r.scene, int(r.seq), int(r.i))
        xI, xJ, xC = (to_model_input(x).cuda() for x in (I, J, crop_shift(I)))
        with torch.no_grad():
            II, _ = ev.f(xI, xI)
            IJ1, IJ2 = ev.f(xI, xJ)
            IC1, IC2 = ev.f(xI, xC)
        row = dict(key=r.key, scene=r.scene, seq=r.seq, i=r.i, j=r.j, bbin=r.bbin, baseline_cm=r.baseline_cm,
                   logstd_gt=logstd(gt, gt), check_crop=r.absrel_crop, check_self=r.absrel_self)
        for tag, p in (('II', II), ('IJ', IJ1), ('IC', IC1)):
            row[f'f_{tag}'] = focal(p)
            row[f'absrel_{tag}'] = depth_metrics(depth(p), gt)['absrel']
            row[f'logstd_{tag}'] = logstd(depth(p), gt)
        for tag, (p1, p2) in (('IJ', (IJ1, IJ2)), ('IC', (IC1, IC2))):
            try:
                pr = pose_dust3r(p1, p2)
            except cv2.error:
                pr = None
            if pr is not None:
                t = np.asarray(pr['t']).ravel()
                tn = np.linalg.norm(t)
                row[f't_rel_{tag}'] = float(tn / np.median(depth(p1)))
                row[f't_fwd_{tag}'] = float(abs(t[2]) / tn) if tn > 0 else np.nan
                row[f't_z_sign_{tag}'] = float(np.sign(t[2]))
        out.append(row)
        if (k + 1) % 50 == 0:
            print(f'crop {k + 1}/{len(rows)}', flush=True)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['turns', 'crop'], required=True)
    ap.add_argument('--turns', default=os.path.join(ROOT, 'outputs', 'check_clean_synth', 'results_control.csv'))
    ap.add_argument('--s7', default=os.path.join(ROOT, 'outputs', 'S7', 'results.csv'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ev = Evaluator()
    df = run_turns(a, ev) if a.mode == 'turns' else run_crop(a, ev)
    df.to_csv(a.out, index=False)
    print('done', len(df))


if __name__ == '__main__':
    main()
