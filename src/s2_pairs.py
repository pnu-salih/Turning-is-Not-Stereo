"""S2: pair statistics over all 7-Scenes sequences on disk, and a stratified pair sample.

For every sequence and every pair (i, j = i + g), g in [1, max_gap]:
  baseline_cm = distance between camera centres (poses are camera-to-world, metres)
  rot_deg     = angle of the relative rotation R_j^T R_i
Writes outputs/S2/all_pairs.csv.gz, bin tables, a figure, and data/pairs_sweep.csv (stratified sample).

python src/s2_pairs.py --scenes chess heads office --n_sample 2000
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

ap = argparse.ArgumentParser()
ap.add_argument('--scenes', nargs='+', default=['chess', 'heads', 'office'])
ap.add_argument('--max_gap', type=int, default=60)
ap.add_argument('--bbins', default='0,1,3,10,30,1000', help='baseline bin edges, cm')
ap.add_argument('--rbins', default='0,2,5,10,20,180', help='rotation bin edges, deg')
ap.add_argument('--n_sample', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'S2'))
ap.add_argument('--pairs_csv', default=os.path.join(ROOT, 'data', 'pairs_sweep.csv'))
ap.add_argument('--synth_csv', default=os.path.join(ROOT, 'data', 'pairs_synth_rot.csv'))
ap.add_argument('--synth_angles', default='2,5,10,20,30')
ap.add_argument('--synth_axes', nargs='+', default=['yaw', 'pitch'])
ap.add_argument('--synth_per_cell', type=int, default=30)
ap.add_argument('--jump_cm', type=float, default=5.0)
ap.add_argument('--train_only', action='store_true',
                help="only sequences with DSAC* rendered GT depth (the train split)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
bb = [float(x) for x in args.bbins.split(',')]
rb = [float(x) for x in args.rbins.split(',')]
blab = [f'{bb[k]:g}-{bb[k + 1]:g}' if k < len(bb) - 2 else f'>{bb[k]:g}' for k in range(len(bb) - 1)]
rlab = [f'{rb[k]:g}-{rb[k + 1]:g}' if k < len(rb) - 2 else f'>{rb[k]:g}' for k in range(len(rb) - 1)]

# ---------- all pairs ----------
rows, seq_info = [], []
for sc in args.scenes:
    train = None
    if args.train_only:  # sequences that have rendered depth (= the train split; fire/pumpkin zips ship no TrainSplit.txt)
        dfiles = glob.glob(os.path.join(ROOT, 'data', '7scenes_rendered_depth', f'7scenes_{sc}', '*', 'depth',
                                        'seq*_frame-000000.pose.depth.tiff'))
        train = {int(os.path.basename(f)[3:5]) for f in dfiles}
        print(sc, 'sequences with rendered depth:', sorted(train))
    for sd in sorted(glob.glob(os.path.join(ROOT, 'data', '7scenes', sc, 'seq-*'))):
        if not os.path.isdir(sd):
            continue
        if train is not None and int(os.path.basename(sd)[4:]) not in train:
            continue
        files = sorted(glob.glob(os.path.join(sd, 'frame-*.pose.txt')))
        if not files:
            continue
        T = np.stack([np.loadtxt(f) for f in files])
        ids = np.array([int(os.path.basename(f)[6:12]) for f in files])
        seq = int(os.path.basename(sd)[4:])
        bad = ~np.isfinite(T).all(axis=(1, 2))
        seq_info.append(dict(scene=sc, seq=seq, n_frames=len(files), n_bad_pose=int(bad.sum()),
                             contiguous=bool((np.diff(ids) == 1).all())))
        C, R = T[:, :3, 3], T[:, :3, :3].copy()
        # 7-Scenes rotation blocks are not exactly orthonormal (det ~0.9995): project onto SO(3), else R^T != R^-1
        # and the angle below gets a false floor of 0.7-1.75 deg (fixed 2026-12-17)
        for n in np.where(~bad)[0]:
            u, _, vt = np.linalg.svd(R[n])
            R[n] = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
        for g in range(1, args.max_gap + 1):
            i = np.arange(len(files) - g)
            j = i + g
            ok = ~bad[i] & ~bad[j]
            i, j = i[ok], j[ok]
            base = np.linalg.norm(C[j] - C[i], axis=1) * 100
            tr = np.einsum('nab,nab->n', R[j], R[i])  # trace(R_j^T R_i)
            rot = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
            rows.append(pd.DataFrame(dict(scene=sc, seq=seq, i=ids[i], j=ids[j], gap=g,
                                          baseline_cm=base, rot_deg=rot)))
df = pd.concat(rows, ignore_index=True)
df['bbin'] = pd.cut(df.baseline_cm, bb, labels=blab, right=False)
df['rbin'] = pd.cut(df.rot_deg, rb, labels=rlab, right=False)
df.to_csv(os.path.join(args.out, 'all_pairs.csv.gz'), index=False, float_format='%.4f')
print(pd.DataFrame(seq_info).to_string(index=False))
print(f'\nall pairs: {len(df):,}')

# ---------- distribution tables ----------
t_scene = pd.crosstab(df.scene, df.bbin, margins=True)
t_frac = (pd.crosstab(df.scene, df.bbin, normalize='index') * 100).round(1)
t_2d = pd.crosstab(df.bbin, df.rbin, margins=True)
t_gap = df.groupby('bbin', observed=False).gap.median()
q = df.groupby('scene').baseline_cm.quantile([0.1, 0.5, 0.9]).unstack().round(2)
print('\npairs per baseline bin (cm):\n', t_scene, '\n\n% per scene:\n', t_frac)
print('\nbaseline (rows, cm) x rotation (cols, deg), all scenes:\n', t_2d)
print('\nmedian frame gap per baseline bin:\n', t_gap.to_string())
print('\nbaseline quantiles per scene (cm):\n', q)

# near-pure rotation: small baseline, noticeable rotation
pure = dict()
for bmax in (1, 2):
    for rmin in (2, 5, 10):
        pure[f'baseline<{bmax}cm & rot>={rmin}deg'] = int(((df.baseline_cm < bmax) & (df.rot_deg >= rmin)).sum())
print('\nnear-pure-rotation pairs:', json.dumps(pure, indent=1))

with open(os.path.join(args.out, 'tables.txt'), 'w') as f:
    f.write(pd.DataFrame(seq_info).to_string(index=False) + f'\n\nall pairs: {len(df):,}\n')
    f.write('\npairs per baseline bin (cm):\n' + t_scene.to_string() + '\n\n% per scene:\n' + t_frac.to_string())
    f.write('\n\nbaseline x rotation:\n' + t_2d.to_string() + '\n\nmedian gap per baseline bin:\n' + t_gap.to_string())
    f.write('\n\nbaseline quantiles per scene (cm):\n' + q.to_string() + '\n\nnear-pure rotation:\n' + json.dumps(pure, indent=1))

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
lb = np.logspace(-2, np.log10(df.baseline_cm.max() + 1), 60)
for sc, g in df.groupby('scene'):
    ax[0].hist(g.baseline_cm.clip(lower=0.01), bins=lb, histtype='step', lw=1.5, label=f'{sc} ({len(g):,})')
for e in bb[1:-1]:
    ax[0].axvline(e, color='k', ls=':', lw=0.8)
ax[0].set_xscale('log'); ax[0].set_xlabel('baseline (cm)'); ax[0].set_ylabel('pairs (gap 1-60)'); ax[0].legend()
ax[0].set_title('Baseline distribution per scene')
h = ax[1].hist2d(np.log10(df.baseline_cm.clip(lower=0.01)), df.rot_deg.clip(upper=60), bins=[60, 60], cmin=1,
                 norm=matplotlib.colors.LogNorm())
plt.colorbar(h[3], ax=ax[1], label='pairs')
ax[1].set_xlabel('log10 baseline (cm)'); ax[1].set_ylabel('rotation (deg, clipped at 60)')
ax[1].set_title('Baseline vs rotation, all scenes')
med = df.groupby('gap').baseline_cm.quantile([0.1, 0.5, 0.9]).unstack()
ax[2].fill_between(med.index, med[0.1], med[0.9], alpha=0.3); ax[2].plot(med.index, med[0.5])
ax[2].set_yscale('log'); ax[2].set_xlabel('frame gap j - i'); ax[2].set_ylabel('baseline (cm), median + 10-90%')
ax[2].set_title('Frame gap is a poor proxy for baseline')
plt.tight_layout()
plt.savefig(os.path.join(args.out, 'baseline_distribution.png'), dpi=120)


# ---------- stratified sample ----------
def waterfill(total, caps):
    """Split `total` as evenly as possible over slots with capacities `caps`."""
    caps = np.asarray(caps, int)
    alloc = np.zeros_like(caps)
    left = min(total, caps.sum())
    while left > 0:
        open_ = np.nonzero(alloc < caps)[0]
        share = max(1, left // len(open_))
        for k in open_:
            add = min(share, caps[k] - alloc[k], left)
            alloc[k] += add
            left -= add
            if left == 0:
                break
    return alloc


rng = np.random.default_rng(args.seed)
cell_n = df.groupby(['bbin', 'rbin'], observed=False).size().unstack(fill_value=0)
b_alloc = waterfill(args.n_sample, cell_n.sum(axis=1).values)
picked = []
for bi, bl in enumerate(blab):
    r_alloc = waterfill(b_alloc[bi], cell_n.loc[bl].values)
    for ri, rl in enumerate(rlab):
        if r_alloc[ri] == 0:
            continue
        cell = df[(df.bbin == bl) & (df.rbin == rl)]
        scs = sorted(cell.scene.unique())
        s_alloc = waterfill(r_alloc[ri], [int((cell.scene == s).sum()) for s in scs])
        for s, k in zip(scs, s_alloc):
            sub = cell[cell.scene == s]
            picked.append(sub.iloc[rng.choice(len(sub), k, replace=False)])
sample = pd.concat(picked).sort_values(['scene', 'seq', 'i', 'j']).reset_index(drop=True)
# flag pairs whose frame range contains a one-frame camera jump > jump_cm (likely GT pose error; 5 cm = 1.5 m/s)
g1 = df[(df.gap == 1) & (df.baseline_cm > args.jump_cm)]
sample['pose_jump'] = [bool(((g1.scene == r.scene) & (g1.seq == r.seq) & (g1.i >= r.i) & (g1.j <= r.j)).any())
                       for r in sample.itertuples()]
print(f'\none-frame jumps > {args.jump_cm} cm: {len(g1)}; sampled pairs spanning one (pose_jump): '
      f'{int(sample.pose_jump.sum())}')
sample[['scene', 'seq', 'i', 'j', 'baseline_cm', 'rot_deg', 'gap', 'bbin', 'rbin', 'pose_jump']].to_csv(
    args.pairs_csv, index=False, float_format='%.4f')
s_2d = pd.crosstab(sample.bbin, sample.rbin, margins=True)
s_sc = pd.crosstab(sample.scene, sample.bbin, margins=True)
print(f'\nsample: {len(sample)} pairs -> {args.pairs_csv}\n', s_2d, '\n\n', s_sc)
with open(os.path.join(args.out, 'tables.txt'), 'a') as f:
    f.write(f'\n\nSAMPLE ({len(sample)} pairs, seed {args.seed}):\n' + s_2d.to_string() + '\n\n' + s_sc.to_string())
# ---------- synthetic pure-rotation pairs (src/synth_rot.py): J = warp of I by H = K R K^-1 ----------
angles = [float(x) for x in args.synth_angles.split(',')]
n_cell = args.synth_per_cell
n_frames = n_cell * len(angles) * len(args.synth_axes)
seqs = pd.DataFrame(seq_info)
per_scene = waterfill(n_frames, [10 ** 6] * seqs.scene.nunique())
frames = []
for s, k in zip(sorted(seqs.scene.unique()), per_scene):
    ss = seqs[seqs.scene == s]
    for q, kk in zip(ss.seq, waterfill(k, [1000] * len(ss))):
        frames += [(s, q, int(f)) for f in rng.choice(1000, kk, replace=False)]
order = rng.permutation(len(frames))
syn = []
for n, o in enumerate(order):
    s, q, f = frames[o]
    c = n % (len(angles) * len(args.synth_axes))
    syn.append(dict(scene=s, seq=q, i=f, axis=args.synth_axes[c // len(angles)], angle_deg=angles[c % len(angles)]))
syn = pd.DataFrame(syn).sort_values(['scene', 'seq', 'i']).reset_index(drop=True)
syn.to_csv(args.synth_csv, index=False)
print(f'\nsynthetic rotation pairs: {len(syn)} -> {args.synth_csv}\n', pd.crosstab([syn.axis, syn.angle_deg], syn.scene))

json.dump(dict(n_all=len(df), n_sample=len(sample), n_synth=len(syn), near_pure_rotation=pure, seqs=seq_info),
          open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)
