"""Loader for Stray Scanner recordings (iPhone LiDAR) in data/phone/<rec>/<id>/.

Format (checked on the test recording, 2026-12-08):
  rgb.mp4            1920x1440, 30 fps, one video frame per depth frame
  depth/NNNNNN.png   uint16 mm, 256x192 (same 4:3 field of view as RGB)
  confidence/NNNNNN.png  0/1/2 (ARKit low/medium/high)
  odometry.csv       timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy (camera-to-world, metres; intrinsics per frame at 1920x1440).
                     The camera axes are already OpenCV (x right, y down, z forward): checked against DUSt3R's own
                     pose on 4 pairs (rot 0.6-1.1 deg, t-direction 0.1-2.8 deg; with an OpenGL flip: 12-28 deg, ~170 deg).
Everything is returned at the model resolution 512x384 (pure 4:3 resize, as load_images does).
"""
import glob
import os

import cv2
import numpy as np
import pandas as pd

from common import ROOT

PHONE_ROOT = os.path.join(ROOT, 'data', 'phone')


def rec_dir(rec):
    """data/phone/<rec>/ may hold the export folder one level down (as unzipped)."""
    d = os.path.join(PHONE_ROOT, rec)
    if os.path.exists(os.path.join(d, 'odometry.csv')):
        return d
    sub = [p for p in glob.glob(os.path.join(d, '*')) if os.path.exists(os.path.join(p, 'odometry.csv'))]
    if len(sub) != 1:
        raise FileNotFoundError(f'no single Stray Scanner export in {d}')
    return sub[0]


def quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Recording:
    def __init__(self, rec, conf_min=2):
        self.rec, self.dir, self.conf_min = rec, rec_dir(rec), conf_min
        od = pd.read_csv(os.path.join(self.dir, 'odometry.csv'), skipinitialspace=True)
        od.columns = [c.strip() for c in od.columns]
        # the last video frame does not decode (seen in all 3 desk recordings): keep frames that exist in all streams
        cap = cv2.VideoCapture(os.path.join(self.dir, 'rgb.mp4'))
        n_vid = 0
        while cap.grab():
            n_vid += 1
        cap.release()
        self.od = od = od.iloc[:min(len(od), n_vid)]
        self.n = len(od)
        self._frames = {}

    def c2w(self, k):
        """4x4 camera-to-world in OpenCV camera axes (metres)."""
        r = self.od.iloc[k]
        T = np.eye(4)
        T[:3, :3] = quat_to_R(r.qx, r.qy, r.qz, r.qw)
        T[:3, 3] = [r.x, r.y, r.z]
        return T

    def K512(self, k):
        r = self.od.iloc[k]
        s = 512 / 1920
        return np.array([[r.fx * s, 0, r.cx * s], [0, r.fy * s, r.cy * s], [0, 0, 1]])

    def load_rgb(self, frames):
        """Decode the wanted frames (RGB uint8, 1920x1440) in one pass over the video."""
        want = sorted(set(int(f) for f in frames) - set(self._frames))
        if want:
            cap = cv2.VideoCapture(os.path.join(self.dir, 'rgb.mp4'))
            k, wi = 0, 0
            while wi < len(want):
                ok, im = cap.read()
                if not ok:
                    break
                if k == want[wi]:
                    self._frames[k] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                    wi += 1
                k += 1
            cap.release()
        return [self._frames[int(f)] for f in frames]

    def depth512(self, k, conf_min=None):
        """LiDAR depth in metres at 512x384 (nearest), NaN where confidence < conf_min or depth is 0."""
        conf_min = self.conf_min if conf_min is None else conf_min
        d = cv2.imread(os.path.join(self.dir, 'depth', f'{k:06d}.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        c = cv2.imread(os.path.join(self.dir, 'confidence', f'{k:06d}.png'), cv2.IMREAD_UNCHANGED)
        d[(c < conf_min) | (d <= 0)] = np.nan
        return cv2.resize(d, (512, 384), interpolation=cv2.INTER_NEAREST)


def rel_pose(rec, i, j):
    """Mapping camera-i coords into camera j (X_j = R X_i + t), baseline (cm), rotation (deg)."""
    from pose import gt_relative_R, rot_angle_deg
    R, t = gt_relative_R(rec.c2w(i), rec.c2w(j))
    return R, t, float(np.linalg.norm(t) * 100), rot_angle_deg(R, np.eye(3))
