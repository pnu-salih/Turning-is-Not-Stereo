"""Shared helpers: repo paths, model loading, seeding, point cloud export."""
import os
import sys
import random

import numpy as np
import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
MAST3R_REPO = os.path.join(ROOT, 'third_party', 'mast3r')
DUST3R_REPO = os.path.join(MAST3R_REPO, 'dust3r')
for p in (MAST3R_REPO, DUST3R_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse  # noqa: E402
# The NAVER checkpoints store their training args as argparse.Namespace; torch>=2.6 loads with
# weights_only=True by default. Allowlist just that class instead of disabling safe loading.
torch.serialization.add_safe_globals([argparse.Namespace])

import mast3r.utils.path_to_dust3r  # noqa: E402,F401
from mast3r.model import AsymmetricMASt3R  # noqa: E402
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402

CKPT = {
    'dust3r': os.path.join(ROOT, 'checkpoints', 'DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth'),
    'mast3r': os.path.join(ROOT, 'checkpoints', 'MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'),
    'dust3r224': os.path.join(ROOT, 'checkpoints', 'DUSt3R_ViTLarge_BaseDecoder_224_linear.pth'),
}


def seed_all(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(name, device='cuda'):
    path = CKPT[name]
    cls = AsymmetricMASt3R if name == 'mast3r' else AsymmetricCroCo3DStereo
    model = cls.from_pretrained(path).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def save_ply(path, pts, rgb):
    """pts: (N,3) float, rgb: (N,3) in [0,1]."""
    import trimesh
    pc = trimesh.PointCloud(pts.reshape(-1, 3), colors=(np.clip(rgb.reshape(-1, 3), 0, 1) * 255).astype(np.uint8))
    pc.export(path)
