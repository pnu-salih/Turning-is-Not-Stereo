"""Synthetic pure-rotation pairs: image J = image I seen by the same camera rotated by R (zero baseline).

For pure rotation, pixels map exactly by the homography H = K R K^-1 (no parallax, no depth needed), where R
maps camera-1 coordinates into camera-2 coordinates (X_2 = R X_1). View-1 GT depth is unchanged. Pixels of J
that fall outside I's field of view are black and marked invalid.

K: f = 525 px, principal point = image centre at 640x480 (DSAC* setup_7scenes.py, checked in S1).
Angles: yaw = about the camera y axis (turn left/right), pitch = about x (look up/down), roll = about z.

Check: python src/synth_rot.py --frames 4 485 999 --angles 5 15 30
  runs DUSt3R on (I, J) and compares the PnP rotation with the applied rotation.
"""
import numpy as np
import cv2

FOCAL_640 = 525.0


def K_of(W=640, H=480, f=FOCAL_640 * 1.0):
    return np.array([[f * W / 640, 0, W / 2], [0, f * W / 640, H / 2], [0, 0, 1]], dtype=np.float64)


def rot_matrix(yaw=0.0, pitch=0.0, roll=0.0):
    """Degrees. Returns R = Rz(roll) @ Rx(pitch) @ Ry(yaw)."""
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def warp_pure_rotation(img, R, K=None):
    """img: (H,W,3) uint8 at its native resolution. Returns (J, valid_mask) with J[x2] = img[H^-1 x2]."""
    Hh, Ww = img.shape[:2]
    K = K_of(Ww, Hh) if K is None else K
    Hm = K @ R @ np.linalg.inv(K)
    J = cv2.warpPerspective(img, Hm, (Ww, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpPerspective(np.ones((Hh, Ww), np.uint8), Hm, (Ww, Hh), flags=cv2.INTER_NEAREST) > 0
    return J, valid


def to_model_input(img640):
    """Same resize as dust3r load_images(size=512) on 640x480 (pure resize, LANCZOS) -> (1,3,384,512) in [0,1]."""
    import torch
    from PIL import Image
    im = Image.fromarray(img640).resize((512, 384), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].float() / 255.0


if __name__ == '__main__':
    import argparse
    import json
    import os
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from common import ROOT, seed_all
    from wrapper import PairModel, load_pair_01
    from pose import pose_dust3r, rot_angle_deg
    from gt_depth import rgb_path

    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='chess')
    ap.add_argument('--seq', type=int, default=1)
    ap.add_argument('--frames', type=int, nargs='+', default=[4, 485, 999])
    ap.add_argument('--angles', type=float, nargs='+', default=[5, 15, 30])
    ap.add_argument('--axes', nargs='+', default=['yaw', 'pitch'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S2'))
    a = ap.parse_args()
    seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)

    # 1) our resize must equal load_images exactly, so synthetic and real pairs see the same preprocessing
    p0 = rgb_path(a.scene, a.seq, a.frames[0])
    ref = load_pair_01(p0, p0, 512)[0]
    ours = to_model_input(cv2.cvtColor(cv2.imread(p0), cv2.COLOR_BGR2RGB))
    resize_diff = float((ref - ours).abs().max())
    print('max |load_images - to_model_input| =', resize_diff)

    m = PairModel('dust3r')
    rows = []
    fig, axs = plt.subplots(len(a.axes), len(a.angles) + 1, figsize=(4 * (len(a.angles) + 1), 3.2 * len(a.axes)))
    for fr in a.frames:
        I = cv2.cvtColor(cv2.imread(rgb_path(a.scene, a.seq, fr)), cv2.COLOR_BGR2RGB)
        x1 = to_model_input(I).cuda()
        for ai, ax_name in enumerate(a.axes):
            for k, ang in enumerate(a.angles):
                R = rot_matrix(**{ax_name: ang})
                J, valid = warp_pure_rotation(I, R)
                with torch.no_grad():
                    p1, p2 = m(x1, to_model_input(J).cuda())
                r = pose_dust3r(p1, p2, seed=a.seed)
                rows.append(dict(frame=fr, axis=ax_name, angle=ang, valid_frac=float(valid.mean()),
                                 rot_est=rot_angle_deg(r['R'], np.eye(3)), rot_err=rot_angle_deg(r['R'], R),
                                 rot_err_if_sign_flipped=rot_angle_deg(r['R'], R.T),
                                 t_norm_rel=float(np.linalg.norm(r['t']) / np.linalg.norm(
                                     p1['pts3d'][0, ..., 2].median().item())),
                                 mean_conf2=float(p2['conf'].mean())))
                print(json.dumps(rows[-1]))
                if fr == a.frames[0]:
                    axs[ai, 0].imshow(I); axs[ai, 0].set_title(f'I (frame {fr})'); axs[ai, 0].axis('off')
                    axs[ai, k + 1].imshow(J); axs[ai, k + 1].axis('off')
                    axs[ai, k + 1].set_title(f'J: {ax_name} {ang:g} deg, valid {valid.mean():.0%}')
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, 'synth_rot_examples.png'), dpi=100)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'synth_rot_check.csv'), index=False)
    print(df.groupby(['axis', 'angle'])[['rot_est', 'rot_err', 'rot_err_if_sign_flipped', 't_norm_rel', 'valid_frac',
                                         'mean_conf2']].median().round(3))
    json.dump(dict(resize_max_abs_diff=resize_diff), open(os.path.join(a.out, 'synth_rot_resize_check.json'), 'w'))
