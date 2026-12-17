"""S3: depth evaluation for one pair (I, J), and a resumable runner over pair lists.

For a pair we run DUSt3R 4 times: F(I,I), F(I,J), F(J,I), F(J,J). View-1 depth = z of view 1's pts3d.
Each depth map is aligned to GT with one median scale on valid GT pixels (gt_depth.depth_metrics).
  gain_I = AbsRel(F(I,I)) - AbsRel(F(I,J))   (stereo gain for I; > 0 means J helped)
  gain_J = AbsRel(F(J,J)) - AbsRel(F(J,I))   (same for J; real pairs only)
Pair-order disagreement (for S8): I's pixels are predicted twice, as view 1 of F(I,J) (in I's frame) and as
view 2 of F(J,I) (in J's frame). Fit a similarity (Umeyama) from the second to the first and report the median
residual divided by the median depth.

Pair lists:
  real:  data/pairs_sweep.csv      (scene, seq, i, j, ...)
  synth: data/pairs_synth_rot.csv  (scene, seq, i, axis, angle_deg): J = warp of I by pure rotation; no GT for J,
         so only the I-side metrics are filled; J's black border is excluded from nothing on the I side.

python src/depth_eval.py --scenes chess --n 20 --n_synth 10 --out outputs/S3/test_pairs.csv
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch

from common import ROOT, seed_all
from wrapper import PairModel
from gt_depth import load_rendered, resize_depth, rgb_path, rendered_path, depth_metrics
from synth_rot import rot_matrix, warp_pure_rotation, to_model_input
from pose import pose_dust3r, rot_angle_deg, gt_relative_R


def read_rgb(scene, seq, frame):
    return cv2.cvtColor(cv2.imread(rgb_path(scene, seq, frame)), cv2.COLOR_BGR2RGB)


def gt_512(scene, seq, frame):
    p = rendered_path(scene, seq, frame)
    if p is None or cv2.imread(p, cv2.IMREAD_UNCHANGED) is None:
        return None
    return resize_depth(load_rendered(scene, seq, frame), 512, 384)


@torch.no_grad()
def umeyama_residual(A, B, n=20000, seed=0):
    """A, B: (N,3) tensors of the same points in two frames. Fit A ~ s R B + t; return median |res| / median A_z."""
    g = torch.Generator(device=A.device).manual_seed(seed)
    if len(A) > n:
        idx = torch.randperm(len(A), generator=g, device=A.device)[:n]
        A, B = A[idx], B[idx]
    A, B = A.double(), B.double()
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S, Vt = torch.linalg.svd(A0.T @ B0 / len(A))
    D = torch.eye(3, dtype=A.dtype, device=A.device)
    if torch.det(U) * torch.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * D.diagonal()).sum() / B0.pow(2).sum(1).mean()
    res = (A0 - s * B0 @ R.T).norm(dim=1)
    return float(res.median() / A[:, 2].median())


def pose_metrics(pred1, pred2, R_gt, t_gt):
    """Pose of camera J from F(I,J) (src/pose.py: focal from view 1, PnP-RANSAC SQPNP on view-2 pixels, conf > 3).
    rot_err: angle between estimated and GT relative rotation. tdir_err: angle between translation directions
    (undefined, NaN, when the GT baseline is 0, as for synthetic pure rotation)."""
    try:
        p = pose_dust3r(pred1, pred2)
    except cv2.error:  # SQPNP asserts on a degenerate (near-collinear) minimal sample: count as a pose failure
        p = None
    if p is None:
        return dict(pose_ok=False)
    out = dict(pose_ok=True, rot_est=rot_angle_deg(p['R'], np.eye(3)), rot_err=rot_angle_deg(p['R'], R_gt),
               focal_est=p['focal'], pnp_inliers=p['n_inliers'] / max(p['n_corr'], 1))
    tn, gn = np.linalg.norm(p['t']), np.linalg.norm(t_gt)
    out['tdir_err'] = (float(np.degrees(np.arccos(np.clip(p['t'] @ t_gt / (tn * gn), -1, 1))))
                       if tn > 0 and gn > 0 else np.nan)
    # translation relative to scene depth: DUSt3R's own "how far did the camera move" (scale-free)
    out['t_rel_est'] = float(tn / pred1['pts3d'][0, ..., 2].median().item())
    return out


def gt_pose(scene, seq, i, j):
    from gt_depth import RAW_ROOT
    P = lambda f: np.loadtxt(os.path.join(RAW_ROOT, scene, f'seq-{seq:02d}', f'frame-{f:06d}.pose.txt'))
    return gt_relative_R(P(i), P(j))


class Evaluator:
    def __init__(self, device='cuda'):
        self.m = PairModel('dust3r', device=device)
        self.device = device

    @torch.no_grad()
    def f(self, x1, x2):
        return self.m(x1, x2)

    def side(self, pred1, gt, tag):
        d = pred1['pts3d'][0, ..., 2].float().cpu().numpy()
        c = pred1['conf'][0].float().cpu().numpy()
        out = {f'conf_{tag}': float(c.mean())}
        if gt is not None:
            met = depth_metrics(d, gt)
            out.update({f'absrel_{tag}': met['absrel'], f'd1_{tag}': met['d1']})
            out[f'confvalid_{tag}'] = float(c[np.isfinite(gt)].mean())
        return out

    def pair(self, I, J, gtI, gtJ, with_J=True, R_gt=None, t_gt=None):
        """R_gt, t_gt: GT relative pose mapping camera-I coordinates into camera J (X_J = R X_I + t)."""
        xI, xJ = to_model_input(I).to(self.device), to_model_input(J).to(self.device)
        r = {}
        II, _ = self.f(xI, xI)
        IJ1, IJ2 = self.f(xI, xJ)
        if R_gt is not None:
            r.update(pose_metrics(IJ1, IJ2, R_gt, t_gt))
        r.update(self.side(II, gtI, 'II'))
        r.update(self.side(IJ1, gtI, 'IJ'))
        r['conf2_IJ'] = float(IJ2['conf'].mean())
        if 'absrel_II' in r:
            r['gain_I'] = r['absrel_II'] - r['absrel_IJ']
        if with_J:
            JJ, _ = self.f(xJ, xJ)
            JI1, JI2 = self.f(xJ, xI)
            r.update(self.side(JJ, gtJ, 'JJ'))
            r.update(self.side(JI1, gtJ, 'JI'))
            if 'absrel_JJ' in r:
                r['gain_J'] = r['absrel_JJ'] - r['absrel_JI']
            A = IJ1['pts3d'][0].reshape(-1, 3)
            B = JI2['pts3d_in_other_view'][0].reshape(-1, 3)
            r['order_disagree'] = umeyama_residual(A, B)
        return r


COLS = (['key', 'kind', 'scene', 'seq', 'i', 'j', 'axis', 'angle_deg', 'baseline_cm', 'rot_deg', 'gap', 'bbin',
         'rbin', 'pose_jump', 'validJ'] +
        [f'{m}_{t}' for t in ('II', 'IJ', 'JJ', 'JI') for m in ('absrel', 'd1', 'conf', 'confvalid')] +
        ['conf2_IJ', 'gain_I', 'gain_J', 'order_disagree',
         'pose_ok', 'rot_est', 'rot_err', 'tdir_err', 't_rel_est', 'focal_est', 'pnp_inliers'])


def make_key(t):
    """Resume key. Built per row with format(): with pandas 3, Series.astype(str) keeps NaN as missing, which made
    every real-pair key NaN (angle_deg is NaN for real pairs) and broke resuming."""
    return pd.Series([f'{r.kind}_{r.scene}_{int(r.seq)}_{int(r.i)}_{int(r.j)}_{"" if pd.isna(r.axis) else r.axis}_'
                      f'{float(r.angle_deg)}' for r in t.itertuples()], index=t.index, dtype=object)


def has_depth(scene, seq, frame):
    return gt_512(scene, seq, frame) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=os.path.join(ROOT, 'data', 'pairs_sweep.csv'))
    ap.add_argument('--synth', default=os.path.join(ROOT, 'data', 'pairs_synth_rot.csv'))
    ap.add_argument('--scenes', nargs='+', default=['chess', 'heads', 'office'])
    ap.add_argument('--n', type=int, default=0, help='real pairs to run (0 = all with depth), spread over bins')
    ap.add_argument('--n_synth', type=int, default=0, help='synthetic pairs to run (0 = all with depth)')
    ap.add_argument('--skip_synth', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S3', 'results.csv'))
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    real = pd.read_csv(a.pairs)
    real = real[real.scene.isin(a.scenes)]
    real = real[[has_depth(r.scene, r.seq, r.i) and has_depth(r.scene, r.seq, r.j) for r in real.itertuples()]]
    if a.n:
        real = real.sample(frac=1, random_state=a.seed).groupby('bbin', observed=True).head(
            int(np.ceil(a.n / real.bbin.nunique()))).head(a.n)
    real = real.assign(kind='real', axis='', angle_deg=np.nan)
    jobs = [real]
    if not a.skip_synth:
        syn = pd.read_csv(a.synth)
        syn = syn[syn.scene.isin(a.scenes)]
        syn = syn[[has_depth(r.scene, r.seq, r.i) for r in syn.itertuples()]]
        if a.n_synth:
            syn = syn.sample(frac=1, random_state=a.seed).groupby('angle_deg').head(
                int(np.ceil(a.n_synth / syn.angle_deg.nunique()))).head(a.n_synth)
        jobs.append(syn.assign(kind='synth', j=-1))
    todo = pd.concat(jobs, ignore_index=True)
    todo['key'] = make_key(todo)
    done = set(pd.read_csv(a.out).key) if os.path.exists(a.out) else set()
    todo = todo[~todo.key.isin(done)]
    print(f'{len(todo)} pairs to run ({len(done)} already in {a.out})', flush=True)
    if not len(todo):
        return

    ev = Evaluator()
    from tqdm import tqdm
    t0 = time.time()
    # mininterval 30 s / ascii: the app's terminal panel prints every \r redraw as a new line
    for k, r in enumerate(tqdm(todo.itertuples(), total=len(todo), mininterval=30, ascii=True)):
        I = read_rgb(r.scene, r.seq, r.i)
        gtI = gt_512(r.scene, r.seq, r.i)
        if r.kind == 'real':
            J, gtJ = read_rgb(r.scene, r.seq, r.j), gt_512(r.scene, r.seq, r.j)
            Rg, tg = gt_pose(r.scene, r.seq, r.i, r.j)
            res = ev.pair(I, J, gtI, gtJ, R_gt=Rg, t_gt=tg)
        else:
            Rg = rot_matrix(**{r.axis: r.angle_deg})
            J, valid = warp_pure_rotation(I, Rg)
            res = ev.pair(I, J, gtI, None, with_J=False, R_gt=Rg, t_gt=np.zeros(3))
            res['validJ'] = float(valid.mean())
        row = {c: getattr(r, c) for c in ['key', 'kind', 'scene', 'seq', 'i', 'j', 'axis', 'angle_deg']}
        for c in ['baseline_cm', 'rot_deg', 'gap', 'bbin', 'rbin', 'pose_jump']:
            row[c] = getattr(r, c, np.nan)
        row.update(res)
        pd.DataFrame([row]).reindex(columns=COLS).to_csv(a.out, mode='a', header=not os.path.exists(a.out), index=False,
                                   float_format='%.6g')
    print(f'done: {len(todo)} pairs in {time.time() - t0:.0f}s ({(time.time() - t0) / len(todo):.2f} s/pair)')


if __name__ == '__main__':
    main()
