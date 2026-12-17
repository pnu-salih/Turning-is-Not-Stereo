"""S6: classical two-view geometry as a reference for DUSt3R's pose.

SIFT (OpenCV) + Lowe ratio test + essential matrix (RANSAC) + recoverPose, with GT intrinsics
(f = 525 px, principal point (320, 240) at 640x480; DSAC* setup_7scenes.py). Runs on the original 640x480 images.
For synthetic pairs J = warp of I by pure rotation (black border masked out for SIFT). Pure rotation is a
degenerate case for the essential matrix (t = 0), so we also fit a homography and read the rotation from
K^-1 H K (exact for pure rotation): rot_err_H.

Outputs one CSV row per pair: n_kp, n_match, n_inl_E, rot_err, tdir_err, rot_err_H, ok.
python -u src/classical.py --out outputs/S6/classical.csv
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
K = np.array([[525.0, 0, 320], [0, 525.0, 240], [0, 0, 1]])


def rgb(scene, seq, f):
    return cv2.imread(os.path.join(ROOT, 'data', '7scenes', scene, f'seq-{seq:02d}', f'frame-{f:06d}.color.png'))


def P(scene, seq, f):
    return np.loadtxt(os.path.join(ROOT, 'data', '7scenes', scene, f'seq-{seq:02d}', f'frame-{f:06d}.pose.txt'))


def rot_angle(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def rot_from_H(H):
    """Closest rotation to K^-1 H K (up to scale)."""
    M = np.linalg.inv(K) @ H @ K
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    return R if np.linalg.det(R) > 0 else -R


def solve(imI, imJ, maskJ, sift, ratio, thr, seed):
    gI, gJ = cv2.cvtColor(imI, cv2.COLOR_BGR2GRAY), cv2.cvtColor(imJ, cv2.COLOR_BGR2GRAY)
    kI, dI = sift.detectAndCompute(gI, None)
    kJ, dJ = sift.detectAndCompute(gJ, maskJ)
    out = dict(n_kp=min(len(kI), len(kJ)), n_match=0, n_inl_E=0, ok=False)
    if dI is None or dJ is None or len(kI) < 8 or len(kJ) < 8:
        return out, None, None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dI, dJ, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
    out['n_match'] = len(good)
    if len(good) < 8:
        return out, None, None
    p1 = np.float64([kI[g.queryIdx].pt for g in good])
    p2 = np.float64([kJ[g.trainIdx].pt for g in good])
    cv2.setRNGSeed(seed)
    E, inl = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=thr)
    R = t = None
    if E is not None and E.shape == (3, 3):
        n, R, t, _ = cv2.recoverPose(E, p1, p2, K, mask=inl.copy())
        out['n_inl_E'] = int(inl.sum())
        out['ok'] = True
    H, _ = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    RH = rot_from_H(H) if H is not None else None
    return out, (R, None if t is None else t.ravel()), RH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=os.path.join(ROOT, 'data', 'pairs_sweep.csv'))
    ap.add_argument('--synth', default=os.path.join(ROOT, 'data', 'pairs_synth_rot.csv'))
    ap.add_argument('--n', type=int, default=0, help='0 = all')
    ap.add_argument('--ratio', type=float, default=0.8)
    ap.add_argument('--thr', type=float, default=1.0, help='RANSAC threshold, px')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S6', 'classical.csv'))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from synth_rot import rot_matrix, warp_pure_rotation

    real = pd.read_csv(a.pairs).assign(kind='real', axis='', angle_deg=np.nan)
    syn = pd.read_csv(a.synth).assign(kind='synth', j=-1)
    todo = pd.concat([real, syn], ignore_index=True)
    if a.n:
        todo = todo.sample(a.n, random_state=a.seed)
    sift = cv2.SIFT_create()
    rows, t0 = [], time.time()
    for k, r in enumerate(todo.itertuples()):
        I = rgb(r.scene, r.seq, r.i)
        if r.kind == 'real':
            J, mask = rgb(r.scene, r.seq, r.j), None
            T = np.linalg.inv(P(r.scene, r.seq, r.j)) @ P(r.scene, r.seq, r.i)
            Rg, tg = T[:3, :3], T[:3, 3]
        else:
            Rg, tg = rot_matrix(**{r.axis: r.angle_deg}), np.zeros(3)
            J, valid = warp_pure_rotation(I, Rg)
            mask = cv2.erode(valid.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
        res, Et, RH = solve(I, J, mask, sift, a.ratio, a.thr, a.seed)
        row = dict(kind=r.kind, scene=r.scene, seq=r.seq, i=r.i, j=r.j, axis=r.axis, angle_deg=r.angle_deg,
                   baseline_cm=getattr(r, 'baseline_cm', np.nan), rot_deg=getattr(r, 'rot_deg', np.nan),
                   bbin=getattr(r, 'bbin', np.nan), rbin=getattr(r, 'rbin', np.nan), **res)
        if res['ok']:
            R, t = Et
            row['rot_err'] = rot_angle(R, Rg)
            gn = np.linalg.norm(tg)
            row['tdir_err'] = float(np.degrees(np.arccos(np.clip(t @ tg / gn, -1, 1)))) if gn > 0 else np.nan
        row['rot_err_H'] = rot_angle(RH, Rg) if RH is not None else np.nan
        rows.append(row)
        if (k + 1) % 200 == 0 or k + 1 == len(todo):
            el = time.time() - t0
            print(f'[S6] {k + 1}/{len(todo)} pairs, {el:.0f}s, ~{el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min left',
                  flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False, float_format='%.6g')
    print('saved', a.out)


if __name__ == '__main__':
    main()
