"""v2 of a per-pair results CSV: correct GT rotation and flag duplicate frames. Reads one CSV, writes a new one.

1. Rotation fix. s2_pairs.py computed rot_deg from trace(R_j^T R_i). The 7-Scenes rotation blocks are not exactly
   orthonormal (det ~0.9995-0.9998), so R^T is not R^-1 and this adds a false angle of 0.7-1.75 deg (e.g. heads seq-02
   frames 37/38 are identical images: 1.75 deg before, 0.009 deg after). Here each R is projected onto SO(3) with an
   SVD before the angle is taken. Old value kept as rot_deg_old; rbin recomputed with the same edges.
2. Duplicate frames. dup_frame = True when the decoded RGB pixels of i and j are identical (md5 of the pixel array;
   some duplicate files differ in bytes but not in pixels). Such a "pair" has no second view.
Rows of kind != 'real' are left as they are (dup_frame = False).

python src/fix_v2.py --inp outputs/S10/results_5scenes.csv --out outputs/S10/results_5scenes_v2.csv
"""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--inp', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--rbins', default='0,2,5,10,20,180', help='rotation bin edges, deg (labels as in s2_pairs.py)')
a = ap.parse_args()
assert os.path.abspath(a.inp) != os.path.abspath(a.out), 'refusing to overwrite the input'


def frame(scene, seq, i, ext):
    return os.path.join(ROOT, 'data', '7scenes', scene, f'seq-{int(seq):02d}', f'frame-{int(i):06d}.{ext}')


_R, _md5 = {}, {}


def rot(scene, seq, i):
    k = (scene, seq, i)
    if k not in _R:
        u, _, vt = np.linalg.svd(np.loadtxt(frame(scene, seq, i, 'pose.txt'))[:3, :3])
        R = u @ vt
        if np.linalg.det(R) < 0:
            R = u @ np.diag([1, 1, -1]) @ vt
        _R[k] = R
    return _R[k]


def md5(scene, seq, i):
    k = (scene, seq, i)
    if k not in _md5:
        _md5[k] = hashlib.md5(np.asarray(Image.open(frame(scene, seq, i, 'color.png')).convert('RGB')).tobytes()).hexdigest()
    return _md5[k]


d = pd.read_csv(a.inp)
real = (d.kind == 'real') if 'kind' in d else pd.Series(True, index=d.index)
d['rot_deg_old'] = d.rot_deg
d['dup_frame'] = False
new, dup = [], []
for r in d[real].itertuples():
    Ri, Rj = rot(r.scene, r.seq, r.i), rot(r.scene, r.seq, r.j)
    new.append(np.degrees(np.arccos(np.clip((np.trace(Rj.T @ Ri) - 1) / 2, -1, 1))))
    dup.append(md5(r.scene, r.seq, r.i) == md5(r.scene, r.seq, r.j))
d.loc[real, 'rot_deg'] = new
d.loc[real, 'dup_frame'] = dup
if 'rbin' in d:
    e = [float(x) for x in a.rbins.split(',')]
    lab = [f'{x:g}-{y:g}' if y < 180 else f'>{x:g}' for x, y in zip(e[:-1], e[1:])]
    old = d.rbin.copy()
    d.loc[real, 'rbin'] = pd.cut(d.loc[real, 'rot_deg'], e, labels=lab, right=False).astype(str)
    assert set(old[real].dropna()) <= set(lab), f'label format differs: {set(old[real].dropna())} vs {lab}'
    print('rbin changed for', int((old[real] != d.loc[real, 'rbin']).sum()), 'of', int(real.sum()), 'real rows')
    print(pd.crosstab(old[real], d.loc[real, 'rbin'], rownames=['old'], colnames=['new']))
dr = d.rot_deg[real] - d.rot_deg_old[real]
print(f'rot change: median {dr.median():+.3f}, min {dr.min():+.3f}, max {dr.max():+.3f} deg; '
      f'new rot < 0.5 deg: {(d.rot_deg[real] < 0.5).sum()}')
print('duplicate-frame pairs:', int(d.dup_frame.sum()),
      d[d.dup_frame].groupby('scene').size().to_dict() if d.dup_frame.any() else '')
d.to_csv(a.out, index=False)
print('wrote', a.out)
