"""S11: how much COULD the second view help? A per-pair reference for the stereo gain.

For each real 7-Scenes pair (I, J) of the main sweep, using GT depth of I and GT poses (rotations projected onto SO(3)):
  - covisibility: pixel of I is co-visible if its GT 3D point projects inside J, in front of the camera, and agrees
    with J's GT depth there within --occ_tol (relative). Non-covisible pixels can never gain from J.
  - parallax (px, 512x384): |projection with depth and pose - projection by the rotation-only homography K R K^-1|.
    This is the rotation-compensated image motion that triangulation uses.
  - triangulation reference: first-order relative depth error of ideal two-view triangulation with sigma px of
    matching noise is sigma / parallax (Z / (f b_perp) * sigma). Averaged over co-visible pixels, capped at 1.
  - GT floor: on co-visible pixels, |z of I's GT point seen from J - J's GT depth| / J's GT depth, i.e. how well the
    rendered depths and GT poses of the two frames agree with each other (a lower bound on measurable error).
  - DUSt3R: AbsRel of F(I,I) and F(I,J) view-1 depth on co-visible and non-co-visible pixels. The median scale is
    fitted on all valid pixels (as in the main metric) and, separately, on co-visible pixels only.

Resumable (skips keys already in --out). One row per pair.
python src/s11_reference.py --results outputs/S10/results_5scenes_v2.csv --out outputs/S11/reference.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from common import ROOT, seed_all
from depth_eval import Evaluator, read_rgb, gt_512
from gt_depth import RAW_ROOT
from synth_rot import to_model_input

F512, CX, CY, W, H = 420.0, 256.0, 192.0, 512, 384


def c2w(scene, seq, f):
    T = np.loadtxt(os.path.join(RAW_ROOT, scene, f'seq-{seq:02d}', f'frame-{f:06d}.pose.txt'))
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    T[:3, :3] = R
    return T


def geometry(gtI, gtJ, R, t, occ_tol):
    """R, t: X_J = R X_I + t (metres). Returns per-pixel covis mask, parallax (px), gt-consistency error."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    z = gtI.astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    X = np.stack([(u - CX) / F512 * z, (v - CY) / F512 * z, z], -1)
    XJ = X @ R.T + t
    zj = XJ[..., 2]
    with np.errstate(invalid='ignore', divide='ignore'):
        uj = F512 * XJ[..., 0] / zj + CX
        vj = F512 * XJ[..., 1] / zj + CY
        # rotation-only image of the same pixel (point at infinity along the ray)
        dR = np.stack([(u - CX) / F512, (v - CY) / F512, np.ones_like(u)], -1) @ R.T
        ur = F512 * dR[..., 0] / dR[..., 2] + CX
        vr = F512 * dR[..., 1] / dR[..., 2] + CY
    par = np.hypot(uj - ur, vj - vr)
    inside = ok & (zj > 0) & (uj >= 0) & (uj <= W - 1) & (vj >= 0) & (vj <= H - 1)
    ui = np.clip(np.round(np.nan_to_num(uj)).astype(int), 0, W - 1)
    vi = np.clip(np.round(np.nan_to_num(vj)).astype(int), 0, H - 1)
    dj = gtJ[vi, ui]
    with np.errstate(invalid='ignore', divide='ignore'):
        cons = np.abs(zj - dj) / dj
    has = inside & np.isfinite(dj) & (dj > 0)
    covis = has & (cons < occ_tol)
    return ok, covis, par, cons


def absrel_on(pred, gt, fit, ev):
    """Scale fitted on mask `fit`, AbsRel evaluated on mask `ev`."""
    if fit.sum() < 100 or ev.sum() < 100:
        return np.nan
    s = np.median(gt[fit]) / np.median(pred[fit])
    return float(np.mean(np.abs(s * pred[ev] - gt[ev]) / gt[ev]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S10', 'results_5scenes_v2.csv'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S11', 'reference.csv'))
    ap.add_argument('--occ_tol', type=float, default=0.10)
    ap.add_argument('--sigmas', default='0.5,1.0')
    ap.add_argument('--n', type=int, default=0, help='first n pairs only (test)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sig = [float(x) for x in a.sigmas.split(',')]

    d = pd.read_csv(a.results)
    d = d[(d.kind == 'real') & ~d.pose_jump.astype(bool) & ~d.dup_frame.astype(bool)]
    if a.n:
        d = d.groupby('bbin').head(int(np.ceil(a.n / d.bbin.nunique()))).head(a.n)
    done = set(pd.read_csv(a.out).key) if os.path.exists(a.out) else set()
    todo = d[~d.key.isin(done)]
    print(f'{len(todo)} pairs to run ({len(done)} done)', flush=True)
    if not len(todo):
        return
    ev = Evaluator()
    rows, t0 = [], time.time()
    for k, r in enumerate(todo.itertuples()):
        gtI, gtJ = gt_512(r.scene, r.seq, r.i), gt_512(r.scene, r.seq, r.j)
        T = np.linalg.inv(c2w(r.scene, r.seq, r.j)) @ c2w(r.scene, r.seq, r.i)
        ok, covis, par, cons = geometry(gtI, gtJ, T[:3, :3], T[:3, 3], a.occ_tol)
        xI = to_model_input(read_rgb(r.scene, r.seq, r.i)).cuda()
        xJ = to_model_input(read_rgb(r.scene, r.seq, r.j)).cuda()
        with torch.no_grad():
            II, _ = ev.f(xI, xI)
            IJ, _ = ev.f(xI, xJ)
        dII = II['pts3d'][0, ..., 2].float().cpu().numpy()
        dIJ = IJ['pts3d'][0, ..., 2].float().cpu().numpy()
        good = ok & (dII > 0) & (dIJ > 0)
        cv, nc = good & covis, good & ~covis
        row = dict(key=r.key, scene=r.scene, seq=r.seq, i=r.i, j=r.j, bbin=r.bbin, baseline_cm=r.baseline_cm,
                   rot_deg=r.rot_deg, gain_I=r.gain_I, absrel_II=r.absrel_II, absrel_IJ=r.absrel_IJ,
                   frac_covis=float(cv.sum() / max(good.sum(), 1)),
                   par_med=float(np.median(par[cv])) if cv.sum() else np.nan,
                   gt_floor=float(np.mean(cons[cv])) if cv.sum() else np.nan,
                   gt_floor_med=float(np.median(cons[cv])) if cv.sum() else np.nan)
        for s in sig:
            row[f'tri_{s}'] = float(np.mean(np.minimum(s / np.maximum(par[cv], 1e-6), 1.0))) if cv.sum() else np.nan
        for tag, p in (('II', dII), ('IJ', dIJ)):
            row[f'absrel_{tag}_all'] = absrel_on(p, gtI, good, good)
            row[f'absrel_{tag}_cov'] = absrel_on(p, gtI, good, cv)
            row[f'absrel_{tag}_noncov'] = absrel_on(p, gtI, good, nc)
            row[f'absrel_{tag}_covfit'] = absrel_on(p, gtI, cv, cv)
        rows.append(row)
        if len(rows) == 50 or k == len(todo) - 1:
            pd.DataFrame(rows).to_csv(a.out, mode='a', header=not os.path.exists(a.out), index=False)
            rows = []
            el = time.time() - t0
            print(f'{k + 1}/{len(todo)}  {el / (k + 1):.2f} s/pair  eta {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min',
                  flush=True)


if __name__ == '__main__':
    main()
