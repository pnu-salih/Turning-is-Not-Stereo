"""Step 5: relative pose of camera 2 (in camera 1's frame) from one DUSt3R / MASt3R pair prediction.

- focal from view 1's pointmap (estimate_focal_knowing_depth, Weiszfeld), principal point = image center.
  Both images are assumed to share that focal (same camera).
- DUSt3R: PnP-RANSAC with image-2 pixels and pts3d_in_other_view, masked by conf.
- MASt3R: PnP-RANSAC with descriptor matches: 3D point from view 1's pts3d at xy1, 2D pixel xy2 in image 2.
Returned R, t map view-1-frame points into camera 2: X_c2 = R X_1 + t.
"""
import cv2
import numpy as np
import torch

import common  # noqa: F401
from dust3r.post_process import estimate_focal_knowing_depth


def focal_from_view1(pts1):
    """pts1: (H,W,3) tensor. Returns focal (float) and principal point (cx, cy)."""
    H, W = pts1.shape[:2]
    pp = torch.tensor([[W / 2, H / 2]], dtype=torch.float32, device=pts1.device)
    f = estimate_focal_knowing_depth(pts1[None].float(), pp, focal_mode='weiszfeld')
    return float(f.reshape(-1)[0]), (W / 2, H / 2)


def _K(f, pp):
    return np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1]], dtype=np.float64)


def pnp(pts3d, pts2d, K, reproj=5.0, iters=1000, seed=0):
    if len(pts3d) < 6:
        return None
    cv2.setRNGSeed(seed)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(pts3d.astype(np.float64), pts2d.astype(np.float64), K, None,
                                             iterationsCount=iters, reprojectionError=reproj,
                                             flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return dict(R=R, t=tvec.reshape(3), n_inliers=0 if inl is None else int(len(inl)), n_corr=int(len(pts3d)))


def pose_dust3r(pred1, pred2, conf_thr=3.0, max_pts=20000, seed=0):
    f, pp = focal_from_view1(pred1['pts3d'][0].detach())
    P = pred2['pts3d_in_other_view'][0].detach().float().cpu().numpy()
    C = pred2['conf'][0].detach().float().cpu().numpy()
    H, W = C.shape
    ys, xs = np.nonzero(C > conf_thr)
    if len(xs) > max_pts:
        sel = np.random.default_rng(seed).choice(len(xs), max_pts, replace=False)
        xs, ys = xs[sel], ys[sel]
    r = pnp(P[ys, xs], np.stack([xs, ys], 1).astype(np.float64), _K(f, pp), seed=seed)
    if r is not None:
        r['focal'] = f
    return r


def pose_mast3r(pred1, xy1, xy2, seed=0):
    f, pp = focal_from_view1(pred1['pts3d'][0].detach())
    P1 = pred1['pts3d'][0].detach().float().cpu().numpy()
    r = pnp(P1[xy1[:, 1], xy1[:, 0]], xy2.astype(np.float64), _K(f, pp), seed=seed)
    if r is not None:
        r['focal'] = f
    return r


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def gt_relative_R(c2w_1, c2w_2):
    """7-Scenes poses are camera-to-world. Rotation mapping camera-1 coords into camera 2."""
    T = np.linalg.inv(c2w_2) @ c2w_1
    return T[:3, :3], T[:3, 3]
