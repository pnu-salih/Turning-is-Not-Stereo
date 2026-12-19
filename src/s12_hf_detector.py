"""S12b: classical "is there parallax?" detector (homography vs fundamental matrix, Torr 1997 GRIC) on the S8 pairs.

SIFT + Lowe ratio (as S6, 640x480 originals). Fit F (RANSAC) and H (RANSAC), then score both on all matches with
GRIC (Torr 1997): GRIC = sum rho(e^2 / sigma^2) + lambda1 d n + lambda2 k, rho(x) = min(x, lambda3 (r - d)),
r = 4, lambda1 = ln r, lambda2 = ln(r n), lambda3 = 2; F: d = 3, k = 7 (Sampson error); H: d = 2, k = 8 (symmetric
transfer error / 4 as a reprojection-error proxy). Signal: gric_F - gric_H (high = homography explains the matches as
well as F = little parallax). Also the H-inlier share: fraction of F inliers that H also fits within thr.
python src/s12_hf_detector.py --out outputs/S12/hf_detector.csv
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def rgb(scene, seq, f):
    return cv2.imread(os.path.join(ROOT, 'data', '7scenes', scene, f'seq-{seq:02d}', f'frame-{f:06d}.color.png'))


def gric(e2, sigma, n, d, k, r=4):
    rho = np.minimum(e2 / sigma ** 2, 2 * (r - d))
    return float(rho.sum() + np.log(r) * d * n + np.log(r * n) * k)


def sampson(F, p1, p2):
    x1 = np.c_[p1, np.ones(len(p1))]; x2 = np.c_[p2, np.ones(len(p2))]
    Fx1 = x1 @ F.T; Ftx2 = x2 @ F
    num = np.sum(x2 * Fx1, 1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return num / np.maximum(den, 1e-12)


def transfer(H, p1, p2):
    def tr(M, a):
        x = np.c_[a, np.ones(len(a))] @ M.T
        return x[:, :2] / x[:, 2:3]
    f = np.sum((tr(H, p1) - p2) ** 2, 1)
    b = np.sum((tr(np.linalg.inv(H), p2) - p1) ** 2, 1)
    return (f + b) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S10', 'results_5scenes_v2.csv'))
    ap.add_argument('--ratio', type=float, default=0.8)
    ap.add_argument('--thr', type=float, default=1.0)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S12', 'hf_detector.csv'))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d = pd.read_csv(a.results)
    d = d[(d.kind == 'real') & (d.pose_jump != True) & ~d.dup_frame.astype(bool)]  # noqa: E712
    if a.n:
        d = d.sample(a.n, random_state=a.seed)
    sift = cv2.SIFT_create()
    rows, t0 = [], time.time()
    for k, r in enumerate(d.itertuples()):
        gI = cv2.cvtColor(rgb(r.scene, r.seq, r.i), cv2.COLOR_BGR2GRAY)
        gJ = cv2.cvtColor(rgb(r.scene, r.seq, r.j), cv2.COLOR_BGR2GRAY)
        kI, dI = sift.detectAndCompute(gI, None)
        kJ, dJ = sift.detectAndCompute(gJ, None)
        row = dict(key=r.key, n_match=0, gric_F=np.nan, gric_H=np.nan, h_share=np.nan, ok=False)
        if dI is not None and dJ is not None and len(kI) >= 8 and len(kJ) >= 8:
            m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dI, dJ, k=2)
            good = [x for x, y in (z for z in m if len(z) == 2) if x.distance < a.ratio * y.distance]
            row['n_match'] = len(good)
            if len(good) >= 12:
                p1 = np.float64([kI[g.queryIdx].pt for g in good])
                p2 = np.float64([kJ[g.trainIdx].pt for g in good])
                cv2.setRNGSeed(a.seed)
                F, inF = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, a.thr, 0.999)
                H, _ = cv2.findHomography(p1, p2, cv2.RANSAC, a.thr)
                if F is not None and F.shape == (3, 3) and H is not None:
                    n = len(p1)
                    eF, eH = sampson(F, p1, p2), transfer(H, p1, p2)
                    row.update(gric_F=gric(eF, a.sigma, n, 3, 7), gric_H=gric(eH, a.sigma, n, 2, 8), ok=True)
                    mF = inF.ravel().astype(bool)
                    row['h_share'] = float(np.mean(eH[mF] < a.thr ** 2)) if mF.any() else np.nan
        rows.append(row)
        if (k + 1) % 500 == 0:
            print(f'{k + 1}/{len(d)} {(time.time() - t0) / (k + 1):.2f} s/pair', flush=True)
    out = pd.DataFrame(rows)
    out['hf_score'] = out.gric_F - out.gric_H
    out.to_csv(a.out, index=False)
    print(f'done: {len(out)} pairs, ok {int(out.ok.sum())}')


if __name__ == '__main__':
    main()
