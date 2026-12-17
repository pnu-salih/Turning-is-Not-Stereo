"""Differentiable wrapper around DUSt3R / MASt3R.

Inputs are pixel-space images x in [0, 1], shape (B,3,H,W). Normalization to (x-0.5)/0.5 happens
inside forward(), so gradients flow back to the pixels. No torch.no_grad() anywhere.
"""
import contextlib

import numpy as np
import torch

from common import load_model
from dust3r.utils.image import load_images


def load_pair_01(path1, path2, size=512):
    """Resize/crop with dust3r's load_images, return two (1,3,H,W) tensors in [0,1]."""
    imgs = load_images([path1, path2], size=size, verbose=False)
    return [(im['img'] * 0.5 + 0.5).clamp(0, 1) for im in imgs]


class PairModel(torch.nn.Module):
    def __init__(self, name='mast3r', device='cuda', amp=None, grad_ckpt=False):
        super().__init__()
        self.name = name
        self.device = device
        self.net = load_model(name, device)
        self.amp = amp  # None | 'bf16' | 'fp16'
        if grad_ckpt:
            self._enable_grad_ckpt()

    def _enable_grad_ckpt(self):
        from torch.utils.checkpoint import checkpoint

        def wrap(block):
            fwd = block.forward

            def ck(*a, **k):
                return checkpoint(fwd, *a, use_reentrant=False, **k)
            block.forward = ck
        for b in list(self.net.enc_blocks) + list(self.net.dec_blocks) + list(self.net.dec_blocks2):
            wrap(b)

    @staticmethod
    def _view(x, idx):
        B, _, H, W = x.shape
        return dict(img=(x - 0.5) / 0.5,
                    true_shape=torch.tensor([[H, W]], dtype=torch.int32, device=x.device).repeat(B, 1),
                    idx=[idx] * B, instance=[str(idx)] * B)

    def forward(self, x1, x2):
        """x1, x2: (B,3,H,W) in [0,1]. Returns (pred1, pred2) dicts from the model."""
        v1, v2 = self._view(x1, 0), self._view(x2, 1)
        if self.amp == 'bf16':
            ctx = torch.autocast('cuda', dtype=torch.bfloat16)
        elif self.amp == 'fp16':
            ctx = torch.autocast('cuda', dtype=torch.float16)
        else:
            ctx = contextlib.nullcontext()
        with ctx:
            pred1, pred2 = self.net(v1, v2)
        return pred1, pred2


if __name__ == '__main__':
    # Gradient sanity check: python src/wrapper.py --img1 a.jpg --img2 b.jpg
    import argparse
    import json
    import os
    from common import ROOT, seed_all
    ap = argparse.ArgumentParser()
    ap.add_argument('--img1', required=True)
    ap.add_argument('--img2', required=True)
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'step1'))
    args = ap.parse_args()
    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)
    x1, x2 = [x.cuda() for x in load_pair_01(args.img1, args.img2, args.size)]
    results = []
    for name in ('dust3r', 'mast3r'):
        m = PairModel(name)
        x2v = x2.clone().requires_grad_(True)
        p1, p2 = m(x1, x2v)
        keys = {k: list(v.shape) for k, v in {**{'p1.' + k: v for k, v in p1.items()},
                                               **{'p2.' + k: v for k, v in p2.items()}}.items()}
        # compare against the official no_grad inference path
        from dust3r.inference import inference
        imgs = load_images([args.img1, args.img2], size=args.size, verbose=False)
        ref = inference([tuple(imgs)], m.net, 'cuda', batch_size=1, verbose=False)
        diff = float((ref['pred2']['pts3d_in_other_view'].cuda() - p2['pts3d_in_other_view'].detach()).abs().max())
        loss = p1['pts3d'].norm(dim=-1).mean() + p2['pts3d_in_other_view'].norm(dim=-1).mean()
        if name == 'mast3r':
            loss = loss + p2['desc'].sum() * 1e-3
        loss.backward()
        g = x2v.grad
        r = dict(model=name, outputs=keys, max_abs_diff_vs_inference=diff,
                 grad_abs_mean=float(g.abs().mean()), grad_nonzero_frac=float((g != 0).float().mean()),
                 grad_finite=bool(torch.isfinite(g).all()))
        print(json.dumps(r, indent=1))
        results.append(r)
        del m
        torch.cuda.empty_cache()
    with open(os.path.join(args.out, 'step1_grad_check.json'), 'w') as f:
        json.dump(results, f, indent=2)
