"""Check: do the black borders of the synthetic pure-rotation images change the result?

Builds black-border-free pure-rotation pairs from the same 300 synthetic rows as S4:
  view A = I re-rendered with the camera turned by -angle/2, view B = I turned by +angle/2
  (same axis), so B is A turned by the full angle, zero baseline. Both views are then cropped to the same centred
  4:3 window that is valid (no black) in both, and resized to 512x384. Same crop -> same intrinsics in both views.
GT depth of A: for each A pixel, the source pixel in I (nearest) gives z_I; z_A = z_I / (R_h r_A)_z with
  r_A = K^-1 p_A and X_I = R_h X_A. Cropped and resized like the image (nearest, NaN kept).
Measures on view A: gain = AbsRel F(A,A) - AbsRel F(A,B), confidence, PnP rotation error vs the applied angle.

python -u src/synth_clean.py --out outputs/check_clean_synth/results.csv
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch

from common import ROOT, seed_all
from depth_eval import Evaluator, read_rgb, pose_metrics
from gt_depth import load_rendered
from synth_rot import K_of, rot_matrix, warp_pure_rotation, to_model_input


def depth_of_rotated(D, Rh, K):
    """D: GT depth of I (H,W, metres, NaN invalid). View A has X_I = Rh X_A. Returns depth of A (NaN outside)."""
    H, W = D.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    r = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])   # rays of A
    q = Rh @ r                                                                    # same rays in I's frame
    p = K @ q
    x, y = np.round(p[0] / p[2]).astype(int), np.round(p[1] / p[2]).astype(int)
    ok = (p[2] > 0) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    z = np.full(u.size, np.nan)
    z[ok] = D[y[ok], x[ok]] / q[2, ok]
    return z.reshape(H, W)


def centred_window(valid):
    """Largest centred 4:3 window inside a boolean mask. Returns (x0, y0, w, h)."""
    H, W = valid.shape
    for s in np.arange(1.0, 0.05, -0.005):
        w, h = int(W * s) // 4 * 4, int(H * s) // 3 * 3
        x0, y0 = (W - w) // 2, (H - h) // 2
        if valid[y0:y0 + h, x0:x0 + w].all():
            return x0, y0, w, h
    raise RuntimeError('no valid window')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'outputs', 'S4', 'results.csv'),
                    help='synthetic rows of S4 are reused (same frames, axes, angles)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'check_clean_synth', 'results.csv'))
    ap.add_argument('--save_examples', type=int, default=3)
    ap.add_argument('--control', action='store_true', help='also run F(A,C), C = shifted crop of A (no turn)')
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows = pd.read_csv(a.results)
    rows = rows[rows.kind == 'synth'][['key', 'scene', 'seq', 'i', 'axis', 'angle_deg', 'gain_I']].rename(
        columns={'gain_I': 'gain_old'})
    done = set(pd.read_csv(a.out).key) if os.path.exists(a.out) else set()
    rows = rows[~rows.key.isin(done)]
    print(f'{len(rows)} synthetic pairs to run ({len(done)} done)', flush=True)
    ev = Evaluator()
    K = K_of()
    t0 = time.time()
    ex = []
    for k, r in enumerate(rows.itertuples()):
        I = read_rgb(r.scene, int(r.seq), int(r.i))
        D = load_rendered(r.scene, int(r.seq), int(r.i))
        Rh = rot_matrix(**{r.axis: r.angle_deg / 2})
        R = rot_matrix(**{r.axis: r.angle_deg})
        A, vA = warp_pure_rotation(I, Rh.T)
        B, vB = warp_pure_rotation(I, Rh)
        DA = depth_of_rotated(D, Rh, K)
        x0, y0, w, h = centred_window(vA & vB)
        cA, cB = A[y0:y0 + h, x0:x0 + w], B[y0:y0 + h, x0:x0 + w]
        A5 = cv2.resize(cA, (640, 480), interpolation=cv2.INTER_CUBIC)  # to_model_input expects 640x480
        B5 = cv2.resize(cB, (640, 480), interpolation=cv2.INTER_CUBIC)
        gtA = cv2.resize(DA[y0:y0 + h, x0:x0 + w].astype(np.float32), (512, 384), interpolation=cv2.INTER_NEAREST)
        xA, xB = to_model_input(A5).to(ev.device), to_model_input(B5).to(ev.device)
        with torch.no_grad():
            AA, _ = ev.f(xA, xA)
            AB1, AB2 = ev.f(xA, xB)
        res = dict(key=r.key, scene=r.scene, seq=r.seq, i=r.i, axis=r.axis, angle_deg=r.angle_deg, gain_old=r.gain_old,
                   crop_frac=w / 640.0)
        res.update(ev.side(AA, gtA, 'AA'))
        res.update(ev.side(AB1, gtA, 'AB'))
        res['conf2_AB'] = float(AB2['conf'].mean())
        res['gain'] = res['absrel_AA'] - res['absrel_AB']
        pm = pose_metrics(AB1, AB2, R, np.zeros(3))
        res.update(pose_ok=pm.get('pose_ok'), rot_err=pm.get('rot_err'))
        if a.control:
            # Control C: same camera as A (no turn, no movement), window shifted toward where B looks, so C shows
            # extra content of the same photo like B does, but without any rotation.
            ax_b = K @ (R.T @ np.array([0.0, 0.0, 1.0]))
            tx, ty = ax_b[0] / ax_b[2] - 320, ax_b[1] / ax_b[2] - 240
            best = None
            for t in np.arange(1.0, 0.0, -0.02):
                sx, sy = int(round(t * tx)), int(round(t * ty))
                X0, Y0 = x0 + sx, y0 + sy
                if X0 >= 0 and Y0 >= 0 and X0 + w <= 640 and Y0 + h <= 480 and vA[Y0:Y0 + h, X0:X0 + w].all():
                    best = (t, X0, Y0); break
            if best is not None:
                t, X0, Y0 = best
                C5 = cv2.resize(A[Y0:Y0 + h, X0:X0 + w], (640, 480), interpolation=cv2.INTER_CUBIC)
                with torch.no_grad():
                    AC1, AC2 = ev.f(xA, to_model_input(C5).to(ev.device))
                res.update(ev.side(AC1, gtA, 'AC'))
                res['conf2_AC'] = float(AC2['conf'].mean())
                res['gain_ctrl'] = res['absrel_AA'] - res['absrel_AC']
                res['ctrl_shift_frac'] = t                       # 1 = C looks exactly where B looks
                res['ctrl_overlap'] = max(0.0, 1 - abs(X0 - x0) / w) * max(0.0, 1 - abs(Y0 - y0) / h)
            # Control M: B mirrored left-right: the same extra room content as B, but geometry no longer consistent.
            with torch.no_grad():
                AM1, AM2 = ev.f(xA, to_model_input(np.ascontiguousarray(B5[:, ::-1])).to(ev.device))
            res.update(ev.side(AM1, gtA, 'AM'))
            res['conf2_AM'] = float(AM2['conf'].mean())
            res['gain_mirB'] = res['absrel_AA'] - res['absrel_AM']
            # overlap of B with A in the A frame (same estimate, from where B's axis lands)
            res['b_overlap'] = max(0.0, 1 - abs(tx) / w) * max(0.0, 1 - abs(ty) / h)
        pd.DataFrame([res]).to_csv(a.out, mode='a', header=not os.path.exists(a.out), index=False,
                                   float_format='%.6g')
        if len(ex) < a.save_examples and r.angle_deg >= 20:
            ex.append((I, A5, B5, C5 if a.control and 'gain_ctrl' in res else gtA, f'{r.scene} {r.axis} {r.angle_deg:g} deg'))
        if (k + 1) % 50 == 0:
            el = time.time() - t0
            print(f'[clean] {k + 1}/{len(rows)} pairs, {el:.0f}s, ~{el / (k + 1) * (len(rows) - k - 1) / 60:.1f} min left',
                  flush=True)
    if ex:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(ex), 4, figsize=(16, 3.2 * len(ex)))
        for row, (I, A5, B5, g, t) in zip(np.atleast_2d(axs), ex):
            for ax, im, tt in zip(row, [I, A5, B5, g], ['original I', 'view A (turned -half)',
                                                         'view B (turned +half)', 'control C (A shifted, no turn)' if a.control else 'GT depth of A']):
                ax.imshow(im, cmap='viridis' if im.ndim == 2 else None); ax.set_title(f'{tt}\n{t}', fontsize=9)
                ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(a.out), 'examples.png'), dpi=90)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
