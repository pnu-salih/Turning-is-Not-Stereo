"""7-Scenes ground-truth depth helpers (rendered DSAC* depth, aligned to RGB).

Rendered depth: data/7scenes_rendered_depth/7scenes_<scene>/{train,test}/depth/seqXX_frame-XXXXXX.pose.depth.tiff
float32 in mm (checked in S1), 0 = invalid (hloc create_gt_sfm.py also treats > 1000 m as invalid).
Raw Kinect depth: <seq>/frame-XXXXXX.depth.png, uint16 mm, 65535 = invalid. Not registered to RGB.
Intrinsics (DSAC* setup_7scenes.py): focal 525 px at 640x480, principal point = image centre.
"""
import glob
import os

import cv2
import numpy as np

from common import ROOT

RENDERED_ROOT = os.path.join(ROOT, 'data', '7scenes_rendered_depth')
RAW_ROOT = os.path.join(ROOT, 'data', '7scenes')
FOCAL_640 = 525.0


def rendered_path(scene, seq, frame):
    name = f'seq{seq:02d}_frame-{frame:06d}.pose.depth.tiff'
    hits = glob.glob(os.path.join(RENDERED_ROOT, f'7scenes_{scene}', '*', 'depth', name))
    return hits[0] if hits else None


def rgb_path(scene, seq, frame):
    return os.path.join(RAW_ROOT, scene, f'seq-{seq:02d}', f'frame-{frame:06d}.color.png')


def load_rendered(scene, seq, frame):
    """Returns depth in metres (H,W) float32 with NaN where invalid."""
    d = cv2.imread(rendered_path(scene, seq, frame), cv2.IMREAD_UNCHANGED).astype(np.float32)
    d[(d <= 0) | (d >= 65535)] = np.nan
    return d / 1000.0


def load_raw(scene, seq, frame):
    p = os.path.join(RAW_ROOT, scene, f'seq-{seq:02d}', f'frame-{frame:06d}.depth.png')
    d = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)
    d[(d <= 0) | (d >= 65535)] = np.nan
    return d / 1000.0


def resize_depth(d, W=512, H=384):
    """Nearest-neighbour resize that keeps the invalid (NaN) mask. Matches load_images(size=512) on 640x480
    (a pure resize, no crop: checked in S1)."""
    return cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)


def available_frames(scene, seq):
    """Frames with a readable rendered depth file (a truncated download can leave a broken last file)."""
    pat = os.path.join(RENDERED_ROOT, f'7scenes_{scene}', '*', 'depth', f'seq{seq:02d}_frame-*.pose.depth.tiff')
    ok = [p for p in glob.glob(pat) if cv2.imread(p, cv2.IMREAD_UNCHANGED) is not None]
    return sorted(int(os.path.basename(p)[len('seqXX_frame-'):][:6]) for p in ok)


def depth_metrics(pred, gt):
    """Median-scale-align pred to gt on valid pixels. Returns dict(absrel, d1, scale, n_valid)."""
    m = np.isfinite(gt) & np.isfinite(pred) & (pred > 0) & (gt > 0)
    p, g = pred[m], gt[m]
    s = np.median(g) / np.median(p)
    p = p * s
    return dict(absrel=float(np.mean(np.abs(p - g) / g)),
                d1=float(np.mean(np.maximum(p / g, g / p) < 1.25)),
                scale=float(s), n_valid=int(m.sum()))
