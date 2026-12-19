NEXT: Student reads paper/main_changes.pdf (Dec 19 changes in blue) and approves or asks for fixes. Then: optional commit (paper + src + figures, no handoff/). Due 2026-12-24.

# "Turning Your Head Is Not Stereo": running report

Run everything with `C:/Users/xrlab/miniconda3/envs/heads/python.exe src/<script>.py` from this folder.

## Summary (results freeze, 2026-12-05)

DUSt3R ViT-L/512 on 7-Scenes chess, heads and office: 1956 real pairs (5 baseline bins, ~400 each) + 300 synthetic
pure-rotation pairs, GT = DSAC* rendered depth (train sequences only). Stereo gain G = AbsRel F(I,I) − AbsRel F(I,J).
1. **Turning is not stereo.** With zero baseline (pure rotation) or < 1 cm the second view lowers depth error by 0.001
   AbsRel (2% of the error). The gain grows with baseline to 0.015 (28%) above 30 cm. Rotation at a fixed baseline adds
   no gain. Black-free synthetic turns (extra check, end of report) show a small *context* gain at 20–30° (≤ 12% of
   the error, zero baseline), about half the 10–30 cm stereo gain; up to 10° nothing.
2. **Fake second views:** a grey image, a mirrored copy or another room gives the same depth as no second view; only a
   plausible-but-wrong view (zoomed crop) makes depth worse (+33% error).
3. **DUSt3R does not signal guessing through confidence:** low-gain pairs have *higher* confidence (AUROC 0.36), and
   J = I gets as much confidence as a real view. Its own estimated camera motion (AUROC 0.76) and pair-order agreement
   (0.67, also within baseline bins) do signal it.
4. Pose: DUSt3R beats SIFT + essential matrix on translation direction in every bin; below 1 cm both fail (physical
   limit).
Limitations: 3 indoor scenes, heads from one sequence; depth gain is measured on view 1 after median scaling (scale
errors ignored); "low gain" label threshold from synthetic pairs (results stable for τ 0.005–0.02).
Frozen outputs: `outputs/S9/` (`src/s9_freeze.py` rebuilds them from the CSVs without running the model).


## S1: Setup check and depth alignment (2026-12-05) — PASS

### 1. Setup check
`src/s1_setup_check.py --i 0 --j 10` → `outputs/S1/setup_check.json`

| Item | Value |
| --- | --- |
| torch / CUDA / GPU | 2.11.0+cu128, available, RTX 4080 |
| Checkpoint | `checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth` loads (all keys matched) |
| chess seq-01 pair 0→10 at 512×384 | 0.168 s, 2.76 GB peak; PnP rotation error 0.19° (GT rotation 0.56°, baseline 1.6 cm) |

Matches the numbers in PRIOR_WORK.md. The copied `src/` (common, wrapper, pose) works unchanged.

### 2. Rendered depth and alignment
- **Source:** DSAC* rendered depth, `https://heidata.uni-heidelberg.de/api/access/datafile/4037`
  (`7scenes_rendered_depth.tar.gz`). **The full archive is 30.5 GB** (asked the server: 30,458,267,947 bytes),
  far over the 5 GB limit, so I did not download it. The archive lists `7scenes_chess/` first, so I streamed only
  the first 1.5 GB and kept `seq01_*` files: **348 chess seq-01 frames** (366 MB) in
  `data/7scenes_rendered_depth/7scenes_chess/train/depth/`. The rest of the archive was never downloaded.
  The last file, `seq01_frame-000832.pose.depth.tiff`, is truncated (cut by the stream); `gt_depth.available_frames()`
  skips unreadable files. Within the archive's chess train folder, frames of seq 01/02/04/06 are shuffled.
- **Format (checked):** `seqXX_frame-XXXXXX.pose.depth.tiff`, float32, 640×480, millimetres, 0 = invalid
  (hloc `create_gt_sfm.py` reads it the same way: /1000 to m, 0 invalid).
- **Intrinsics (checked in code):** DSAC* `datasets/setup_7scenes.py` writes `focallength = 525.0` for every
  frame, and its `dataset.py` uses the image centre as principal point. So f = 525 px, pp = (320, 240) at 640×480
  → **f = 420 px at 512×384**. This settles the open question from the feasibility sprint (468 px was wrong).
- **Resize (checked in code):** `load_images(size=512)` on 640×480 resizes the long side to 512 → 512×384; the
  centre crop to a multiple of 16 is the full image (384 = 24·16). Pure resize, no crop. GT depth is resized to
  512×384 with nearest neighbour; NaN invalid mask is kept (`src/gt_depth.py`).

`src/s1_alignment.py` (frames 4, 485, 999 of seq-01) → **`outputs/S1/alignment.png`**, `alignment.json`.
Depth edges (relative jump > 5%) drawn on the 512×384 model-input RGB; score = mean distance from depth edge
pixels to the nearest RGB Canny edge, plus the best integer shift (±20 px search).

| Frame | Rendered: edge→RGB (px) | Rendered best shift | Raw: edge→RGB (px) | Raw best shift |
| --- | --- | --- | --- | --- |
| 4 | 2.25 | (−2, −1) → 1.90 | 5.16 | (−18, −14) → 3.90 |
| 485 | 2.69 | (+2, −3) → 2.40 | 5.84 | (−8, −15) → 4.92 |
| 999 | 4.27 | (+2, −2) → 4.08 | 5.58 | (−9, +6) → 4.78 |

- Rendered depth lines up with RGB (by eye: monitor, table and chair outlines sit on the image edges; best shift
  ≤ 3 px, small gain from shifting). Thin objects (chess pieces) are a little loose, as expected for depth
  rendered from a fused mesh.
- Raw Kinect depth is visibly misaligned (monitor and chess-piece outlines offset by ~10–20 px). Its best shift
  differs per frame and does not fix it, so the error is not a fixed shift. **Use rendered depth only.**
- The edge→RGB score is a rough measure (RGB Canny also fires on texture), so read it as relative, not absolute.

### 3. DUSt3R F(I, I) monocular depth vs rendered GT
`src/s1_mono_absrel.py --n 5` → `outputs/S1/mono_absrel.csv`, `mono_absrel_summary.json`.
View-1 depth = z of `pts3d`; per-image median scale on valid GT pixels.

| Frame | AbsRel | δ<1.25 | Mean conf | Focal est. (GT 420) | GT valid |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.063 | 0.984 | 5.34 | 400 | 73% |
| 234 | 0.101 | 0.920 | 4.17 | 489 | 99% |
| 485 | 0.047 | 0.977 | 8.02 | 445 | 96% |
| 708 | 0.036 | 0.978 | 9.51 | 450 | 70% |
| 999 | 0.083 | 0.939 | 4.16 | 448 | 94% |
| **median** | **0.063** | **0.977** | | **448** | |

- AbsRel 0.036–0.101 is in the expected range for monocular depth (0.05–0.2): **sanity check passes**.
- On these 5 frames, lower confidence goes with higher AbsRel (frames 234 and 999). A first hint for S8; n = 5 only.
- Focal from the pointmap: median 448 px vs GT 420 px (+7%, range 400–489).

### Problems / decisions
- **Rendered depth download is 30.5 GB.** S2 needs depth for more sequences and scenes. Options:
  (a) download all 30.5 GB (needs your OK); (b) stream it once and keep only the scenes we use (the full
  30.5 GB still goes over the network, but disk use is only what we keep); (c) stream the start only, which works
  for chess (first in the archive) but not for scenes stored later. Chess seq-01 now has 347 usable frames.
- New code: `src/gt_depth.py` (GT depth loading/resizing/metrics, reused in S3), `src/s1_setup_check.py`,
  `src/s1_alignment.py`, `src/s1_mono_absrel.py`.

## S2: Pair sampler (2026-12-05) — PASS

### Data
- Downloaded with `src/fetch_data.py` (resumable, curl progress bar; runs in a Terminal tab):
  `heads.zip` (0.96 GB), `office.zip` (4.7 GB); all chess sequences extracted from the existing `chess.zip`.
  **18 sequences, all 1000 frames, contiguous, no non-finite poses:** chess 01–06, heads 01–02, office 01–10.
- Microsoft's `heads/seq-01.zip` contains a `Thumbs.db` with a bad CRC; it crashed the first extraction. The
  script now skips `Thumbs.db`. All 3000 frame files of heads/seq-01 are fine (a partial `Thumbs.db` is left there; harmless).
- Rendered depth: you approved the full 30.5 GB download. It runs in Terminal tab "depth download"
  (2.6 GB at 19:24, ~2.4–3.8 MB/s, so roughly 2–3.5 h more). The script then extracts only chess/heads/office.
  S2 needs no depth.

### Pair statistics
`src/s2_pairs.py` → `outputs/S2/all_pairs.csv.gz` (every pair, gap 1–60), `outputs/S2/tables.txt`,
`outputs/S2/summary.json`, **`outputs/S2/baseline_distribution.png`**.
Baseline = distance between GT camera centres; rotation = angle of R_jᵀR_i. **1,047,060 pairs** in all.

| Baseline (cm) | < 1 | 1–3 | 3–10 | 10–30 | > 30 |
| --- | --- | --- | --- | --- | --- |
| chess | 4,489 (1.3%) | 14,146 (4.1%) | 49,085 (14.1%) | 119,729 (34.3%) | 161,571 (46.3%) |
| heads | 2,084 (1.8%) | 5,868 (5.0%) | 20,562 (17.7%) | 59,939 (51.5%) | 27,887 (24.0%) |
| office | 8,802 (1.5%) | 28,962 (5.0%) | 96,613 (16.6%) | 220,356 (37.9%) | 226,967 (39.0%) |
| **all** | **15,375 (1.5%)** | **48,976 (4.7%)** | **166,260 (15.9%)** | **400,024 (38.2%)** | **416,425 (39.8%)** |
| median frame gap | 1 | 3 | 10 | 25 | 44 |

Baseline × rotation, all scenes (rows cm, columns deg):

| | 0–2 | 2–5 | 5–10 | 10–20 | > 20 |
| --- | --- | --- | --- | --- | --- |
| < 1 | 10,564 | 4,237 | 417 | 132 | 25 |
| 1–3 | 19,690 | 20,270 | 5,580 | 2,396 | 1,040 |
| 3–10 | 16,887 | 60,117 | 44,150 | 28,968 | 16,138 |
| 10–30 | 5,637 | 53,018 | 101,348 | 129,605 | 110,416 |
| > 30 | 1,306 | 18,468 | 67,624 | 136,769 | 192,258 |

**KEY QUESTION: are near-pure-rotation pairs rare? Yes.**
- Only 1.5% of pairs have baseline < 1 cm, and 69% of those also rotate < 2° (mostly gap 1: nearly the same image).
- Baseline < 1 cm with rotation ≥ 5°: 574 pairs (0.05%); ≥ 10°: 157; ≥ 20°: 25. Relaxed to < 2 cm: 3,618 (≥ 5°), 1,235 (≥ 10°).
- They are also not independent. The 25 pairs with < 1 cm and > 20° come from only ~5 moments (chess seq-04
  frames ~215–242; office seq-05 ~942–984, seq-08 ~257–287, seq-09 ~269–293, seq-10 187–208): the camera
  turned and came back near the same spot over 21–42 frames. Real "turn the head" data is a handful of events.
- Rotation and baseline grow together in hand-held capture (middle panel of the figure). Frame gap is a poor
  proxy for baseline: at gap 30 the 10–90% range spans about 10× (right panel).

**Pose glitches.** One-frame (1/30 s) camera moves > 5 cm (≥ 1.5 m/s) occur 10 times (chess seq-03/04, office
seq-01/08; 3 of them > 10 cm, all chess seq-04 frames ~930–945), so these are probably GT pose errors. The 368 moves > 3 cm are
mostly chess seq-03 (fast motion, plausible). Pairs whose frame range spans a > 5 cm jump are flagged, not dropped.

### Stratified sample → `data/pairs_sweep.csv` (2000 pairs, seed 0)
Columns: scene, seq, i, j, baseline_cm, rot_deg, gap, bbin, rbin, pose_jump. 400 per baseline bin; within each,
spread evenly over rotation bins, then evenly over scenes (water-filling where a cell runs short).

| | 0–2° | 2–5° | 5–10° | 10–20° | > 20° | all |
| --- | --- | --- | --- | --- | --- | --- |
| < 1 cm | 94 | 94 | 94 | 93 | 25 (all that exist) | 400 |
| each other bin | 80 | 80 | 80 | 80 | 80 | 400 |

Per scene: chess 708, heads 495, office 797. `pose_jump` = True for 18 pairs.
Caveat: the < 1 cm × ≥ 10° cells (93 + 25 pairs) come from a few events, so they are not 118 independent samples.

### Synthetic pure-rotation pairs (added; decided with the student) → `data/pairs_synth_rot.csv` (300 pairs)
Why: real zero-baseline rotation is scarce and correlated (above). For a pure rotation, image J is exactly
image I warped by H = K R K⁻¹ (no parallax, no depth needed), and view-1 GT depth stays the same. This gives
the zero-baseline end of the curve at any angle. Real 7-Scenes pairs remain the main data for the baseline curve.
- `src/synth_rot.py`: `rot_matrix(yaw, pitch, roll)`, `warp_pure_rotation(img, R)` → (J, valid mask; outside the
  original view = black), `to_model_input()` (same resize as `load_images`; max difference 1.5e-8, checked).
- List: 300 frames (random, spread over the 3 scenes and all sequences), yaw or pitch × {2, 5, 10, 20, 30}°,
  30 per (axis, angle). Columns: scene, seq, i, axis, angle_deg.
- **Check (`python src/synth_rot.py`, chess frames 4/485/999, yaw and pitch 5/15/30°; `outputs/S2/synth_rot_check.csv`,
  `outputs/S2/synth_rot_examples.png`):** DUSt3R + PnP recovers the applied rotation with 0.17–0.48° median error
  (max 0.77°). With the sign flipped the error would be 2× the angle (10/30/60°), so the convention is right.
  The estimated translation is 0.3–0.6% of median scene depth, so DUSt3R sees the pair as near-zero baseline.
  Valid (non-black) area of J: ~89% at 5°, ~70% at 15°, ~39–50% at 30°.
- Caveats: J has black borders (the model sees them; mask them in all metrics on view 2), and J is resampled
  (bilinear), so it is slightly blurrier than a real capture. Real pure rotation also reveals new content at the
  border; the synthetic one shows black there.

### New code
`src/fetch_data.py`, `src/s2_pairs.py`, `src/synth_rot.py`.

## S3: Depth evaluation module (2026-12-05) — PASS (chess only)

### Depth data
The full depth download is still running (Terminal tab "depth download"). `src/fetch_data.py depth --partial`
extracts what the partial archive holds so far: **chess now has 3045 frames of rendered depth** (all of chess
seq-01 plus part of the other chess sequences). heads and office need the full download.

### `src/depth_eval.py`
- Per pair, 4 DUSt3R forward passes: F(I,I), F(I,J), F(J,J), F(J,I). View-1 depth = z of `pts3d`, one median scale
  per image on valid GT pixels. Columns: `absrel_*`, `d1_*`, `conf_*` (mean over all pixels), `confvalid_*` (over valid
  GT pixels) for II/IJ/JJ/JI, `conf2_IJ`, **`gain_I` = AbsRel(II) − AbsRel(IJ)**, `gain_J` = AbsRel(JJ) − AbsRel(JI).
- **`order_disagree`** (for S8, computed now so S8 needs no rerun): I's pixels are predicted as view 1 of F(I,J) and
  as view 2 of F(J,I); fit a similarity (Umeyama) between the two; median residual / median depth.
- Synthetic rows (`pairs_synth_rot.csv`): J = `warp_pure_rotation(I, R)`; only the I side is evaluated (no GT for
  J), plus `validJ` (non-black fraction of J).
- One CSV row per pair, appended as it goes; reruns skip pairs already in the CSV (`key` column). tqdm progress bar.
- 0.54 s per pair (4 forward passes + I/O) → ~18 min for the 2000 real pairs + ~1.5 min for 300 synthetic ones.

### Test: 20 real + 10 synthetic chess pairs → `outputs/S3/test_pairs.csv`
`python src/depth_eval.py --scenes chess --n 20 --n_synth 10 --out outputs/S3/test_pairs.csv`

| | n | median | range |
| --- | --- | --- | --- |
| AbsRel F(I,I) (real) | 20 | 0.067 | (S1 gave 0.063: consistent) |
| AbsRel F(I,J) (real) | 20 | 0.057 | |
| gain_I, baseline < 3 cm | 8 | −0.0003 | −0.008 … +0.009 |
| gain_I, baseline ≥ 3 cm | 12 | +0.011 | −0.016 … +0.198 |
| gain_I, synthetic pure rotation 2–30° | 10 | −0.002 | −0.021 … +0.008 |
| order_disagree (real) | 20 | 0.0097 | 0.005 … 0.021 |

- The numbers make sense: small baselines and pure rotation give gain ≈ 0; larger baselines mostly give a small
  positive gain. The +0.198 pair (chess seq-01 863→881, 10 cm) is a case where single-image depth failed
  (AbsRel 0.34; the back wall is placed far too far away) and the second view fixed it (0.14).
- On this small test the gain spread at zero baseline is about ±0.01–0.02. S5 must treat gains of that size as
  noise (synthetic pairs give the noise floor directly).
- Too few pairs for any conclusion; this is only the module test.

### Explainer for people new to the project
Plain-language page with all figures so far: https://claude.ai/artifact/FnP1mbcBbTUpwEE9hsZEWU (private until shared).
Source and figures in `outputs/explainer/` (`src/make_explainer_figs.py` makes `pair_types.png`,
`gain_example.png`, `gain_preview.png`).

### New code
`src/depth_eval.py`, `src/make_explainer_figs.py`; `src/fetch_data.py` gained `--partial`.

## S4: Full sweep (2026-12-05) — DONE (1974 real + 300 synthetic pairs, 3 scenes)

**Final run (after the download).** `outputs/S4/results.csv`, 2274 rows, one per pair, all keys unique.

| | < 1 cm | 1–3 | 3–10 | 10–30 | > 30 | synthetic |
| --- | --- | --- | --- | --- | --- | --- |
| chess | 117 | 161 | 135 | 147 | 148 | 100 |
| heads | 62 | 81 | 134 | 110 | 108 | 100 |
| office | 195 | 158 | 131 | 143 | 144 | 100 |

Problems found and fixed on the way (all checked):
- **The DSAC* rendered depth covers only the 7-Scenes TRAIN sequences.** Listing the whole 30.5 GB archive gives
  `7scenes_<scene>/train/depth` only (chess 01/02/04/06, heads 02, office 01/03/04/05/08/10; 11,000 files). 684 of
  the 2000 sampled pairs and 123 of the 300 synthetic rows came from test sequences (no GT depth). `src/s4_topup_pairs.py`
  (seed 0) swapped each for a pair from a sequence with depth, from the same scene and the same baseline bin × rotation bin
  (`data/pairs_sweep_topup.csv` 658 pairs; 26 cells ran short, all in < 1 cm, hence 374 instead of 400 there;
  `data/pairs_synth_rot_topup.csv` 123 rows). Consequence: heads results come from one sequence (seq-02).
- **Resume keys were NaN for every real pair** (pandas 3.1: `Series.astype(str)` keeps NaN, and `angle_deg` is NaN
  for real pairs). The first post-download run therefore thought all real pairs were done and ran only synthetic ones.
  Fixed with a per-row `make_key()` in `depth_eval.py`; existing rows re-keyed (backup:
  `outputs/S4/results_backup_before_keyfix.csv`).
- **OpenCV SQPNP assertion** (degenerate point set) crashed one run; now counted as a pose failure. Pose failures in
  total: 43 of 1974 real pairs.
- S6 classical was rerun on the top-up pairs (`outputs/S6/classical_topup.csv`), merged as `outputs/S6/classical_all.csv`
  (3081 pairs); S5 compares DUSt3R and classical on exactly the same pairs.

### Chess-only first pass (kept for the record)

- `src/depth_eval.py` now also records pose from F(I,J) (`src/pose.py`: focal from view 1, PnP-RANSAC SQPNP,
  conf > 3): `rot_err`, `tdir_err` (translation direction vs GT; NaN for synthetic, where GT t = 0), `rot_est`,
  `t_rel_est` (|t| / median depth), `focal_est`, `pnp_inliers`, `pose_ok`.
- Progress bars print every 30 s (the app's Terminal panel shows each `\r` redraw as a new line; the depth
  download had the same problem and now prints its own status line every 30 s).
- **Chess run:** `python -u src/depth_eval.py --scenes chess --out outputs/S4/results.csv` → 407 pairs
  (351 real + 56 synthetic) that have depth so far, 229 s (0.56 s/pair). Chess seq-03/05 depth is not extracted
  yet (later in the archive), so chess real pairs come from seq 01/02/04/06.
- **heads/office + the rest of chess:** queued. Terminal tab "S4 after download" runs `src/after_download.py`:
  it waits until the 30.5 GB archive is complete and extracted (file count stable for 5 min), then runs
  `depth_eval.py` on all scenes (skips the 407 pairs already done; ~1900 left, ~18 min GPU) and redraws S5.
  Download at 19:52: 8.3 GB of 30.5 GB (27%), 3.6 MB/s, ~104 min left (download tab estimate).

Chess results (`outputs/S5/bins_chess_preview.csv`, medians):

| Baseline | n | gain_I | share gain > 0.01 | AbsRel F(I,I) | AbsRel F(I,J) | conf F(I,J) | rot_err | tdir_err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| synthetic 0 cm (2–30°) | 56 | −0.002 | – | 0.080 | 0.088 | 4.06 | 0.27° | – |
| < 1 cm | 56 | +0.001 | 7% | 0.073 | 0.071 | 4.92 | 0.51° | 38° |
| 1–3 cm | 105 | +0.003 | 21% | 0.068 | 0.064 | 5.18 | 1.09° | 30° |
| 3–10 cm | 64 | +0.008 | 44% | 0.079 | 0.060 | 4.84 | 1.05° | 11° |
| 10–30 cm | 63 | +0.021 | 78% | 0.076 | 0.057 | 4.56 | 0.72° | 4.8° |
| > 30 cm | 63 | +0.016 | 75% | 0.061 | 0.042 | 5.06 | 1.32° | 3.2° |

Pose failures (PnP): 5 of 351 real (all < 3 cm), 3 of 56 synthetic. 8 chess pairs have `pose_jump`.

## S5: Main figure — DONE

`python src/s5_figure.py --tag all_nojump --exclude_pose_jump --classical outputs/S6/classical_all.csv`
→ **`outputs/S5/main_figure_all_nojump.png/.pdf`** (main figure; 1956 real + 300 synthetic pairs, the 18 pairs that
span a one-frame pose jump > 5 cm removed), `outputs/S5/bins_all_nojump.csv`. Same with the jump pairs kept:
`main_figure_all.*` (numbers change by < 0.0005). Medians, bootstrap 95% CI.

| Baseline | n | gain_I [95% CI] | gain / AbsRel(I,I) | gain > 0.01 | AbsRel F(I,I) | AbsRel F(I,J) | conf F(I,J) | tdir err DUSt3R | tdir err SIFT+E | rot err DUSt3R | rot err SIFT+E |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| synthetic 0 cm | 300 | 0.0011 [0.0002, 0.0017] | – | – | 0.057 | 0.057 | 5.00 | – | – | 0.25° | 0.08° (H: 0.03°) |
| < 1 cm | 374 | 0.0010 [0.0002, 0.0019] | 2% | 16% | 0.071 | 0.065 | 5.56 | 54° | 75° | 0.59° | 0.67° |
| 1–3 cm | 400 | 0.0031 [0.0022, 0.0038] | 5% | 18% | 0.062 | 0.062 | 5.65 | 29° | 53° | 0.79° | 1.02° |
| 3–10 cm | 393 | 0.0050 [0.0040, 0.0062] | 10% | 36% | 0.060 | 0.052 | 5.02 | 8.2° | 13° | 0.66° | 0.98° |
| 10–30 cm | 390 | 0.0114 [0.0097, 0.0130] | 21% | 54% | 0.058 | 0.045 | 5.37 | 4.4° | 6.4° | 0.79° | 1.20° |
| > 30 cm | 399 | 0.0151 [0.0137, 0.0166] | 28% | 64% | 0.055 | 0.041 | 6.04 | 2.6° | 6.1° | 1.32° | 2.27° |

Per scene, median gain by bin (< 1, 1–3, 3–10, 10–30, > 30 cm): chess 0.000 / 0.003 / 0.008 / 0.021 / 0.021;
heads 0.000 / 0.004 / 0.005 / 0.013 / 0.018; office 0.003 / 0.003 / 0.003 / 0.005 / 0.007.

**Findings**
1. **Turning is not stereo.** With no baseline (synthetic pure rotation) or < 1 cm, the second view lowers depth error by
   0.001 AbsRel (2% of the error): practically nothing. The gain grows steadily with baseline to 0.015 (28% of the
   error) above 30 cm. All three scenes show the same order; office gains least.
2. **Rotation does not buy depth.** At a fixed baseline, pairs with more rotation gain the same or less (panel B;
   e.g. 3–10 cm: 0.006 for < 5° vs 0.000 for ≥ 20°). One exception: < 1 cm with ≥ 20° rotation (0.008, n = 20, from
   a few fast-turn events), too few pairs to read.
3. **Even small baselines help pose, not depth.** DUSt3R's translation direction is already 8° at 3–10 cm, while the
   depth gain there is only 10% of the error.
4. **DUSt3R beats classical SIFT + essential matrix on the same pairs** for translation direction in every bin
   (e.g. 29° vs 53° at 1–3 cm, 2.6° vs 6.1° above 30 cm) and for rotation from 1 cm on. Below 1 cm both fail at
   translation (54° / 75°): this is the physical limit. For pure rotation classical is more precise (homography 0.03°
   vs DUSt3R 0.25°).
5. **Mean confidence does not follow baseline** (5.0–6.0 in every bin, no trend; panel D). S8 tests this directly.

### Chess preview (superseded by the table above)

`src/s5_figure.py --tag <name> [--scenes ...] [--exclude_pose_jump]` → `outputs/S5/main_figure_<tag>.png/.pdf`,
`outputs/S5/bins_<tag>.csv` (median + bootstrap 95% CI, 2000 resamples, seed 0, per group and metric).
Panels: A gain vs baseline; B gain split by rotation (< 5°, 5–20°, ≥ 20°); C AbsRel F(I,I) vs F(I,J);
D mean confidence; E translation-direction error, DUSt3R vs SIFT+E; F rotation error, DUSt3R vs SIFT+E and
SIFT+homography. Synthetic pure rotation is the grey "0 cm" column.

**Chess preview** (`outputs/S5/main_figure_chess_preview.png`). Not the result: 1 of 3 scenes, ~60 pairs per bin.
- Gain rises with baseline: about 0 for synthetic rotation and < 1 cm (CI includes 0), +0.003 at 1–3 cm, +0.008 at
  3–10 cm, +0.02 from 10 cm on (CIs clear of 0). At 10–30 cm the second view cuts AbsRel from 0.076 to 0.057 (−25%).
- Rotation does not create gain: at a fixed baseline, pairs with more rotation do not gain more (panel B; if anything
  less, as overlap shrinks).
- Mean confidence does not follow baseline (4.1–6.0 everywhere, no trend; panel D). On synthetic pairs view-2
  confidence is lowest (3.4), likely the black borders. A first sign that mean confidence will not reveal "guessing"
  (S8 tests this properly).

## S6: Classical reference — DONE (all 2000 real + 300 synthetic pairs)

`src/classical.py` → `outputs/S6/classical.csv`. SIFT + Lowe ratio 0.8 + essential matrix (RANSAC, 1 px,
p = 0.999, seed 0) + recoverPose, GT intrinsics (f = 525, pp (320, 240), 640×480). Also a homography, with
rotation read from K⁻¹HK (exact for pure rotation). Synthetic J: black border masked out for SIFT. 2300 pairs in ~3 min (CPU).

| Baseline | n | fails | SIFT matches | rot_err (E) | rot_err (H) | tdir_err (E) | tdir_err > 30° | rot flips > 90° |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| synthetic 0 cm | 300 | 1 | – | 0.09° | 0.03° | – | – | – |
| < 1 cm | 400 | 0 | 210 | 0.72° | 0.48° | 76° | 85% | 5.2% |
| 1–3 cm | 400 | 0 | 212 | 0.98° | 0.98° | 56° | 65% | 2.8% |
| 3–10 cm | 400 | 0 | 179 | 0.91° | 1.88° | 14° | 26% | 1.0% |
| 10–30 cm | 400 | 2 | 174 | 1.17° | 5.27° | 6.3° | 13% | 2.2% |
| > 30 cm | 400 | 3 | 92 | 1.97° | 10.9° | 6.0° | 24% | 12.5% |

**Question: where DUSt3R fails, does classical geometry also fail?**
- Small baseline: yes, both fail at translation direction (classical 76° / 56° median error below 3 cm; DUSt3R 38° /
  30° on chess). This is the physical limit: with no baseline there is no translation to recover.
- Rotation from a pure rotation is easy for classical methods (homography 0.03°, E 0.09°), better than DUSt3R
  (0.27° on chess synthetic). So DUSt3R does not lose the rotation; it is just a little less precise.
- Wide baseline (> 30 cm): classical gets worse (fewer matches, 12.5% rotation flips, 24% bad translation), while
  DUSt3R on chess stays at 1.3° / 3.2°. Full DUSt3R comparison over all scenes comes with the S4 run.
- Office has worse classical translation (median 33°) than chess and heads (~14–15°).

## Download speed-up (2026-12-05 ~19:58)
HeiDATA allows HTTP range requests, so `src/fetch_parallel.py --n 8` fetches the remaining 21 GB in 8 pieces
(`data/downloads/parts/`, resumable), joins them onto the 9.46 GB already on disk, checks the size
(30,458,267,947 bytes), deletes its own temporary pieces and extracts. Measured: 9.6 MB/s over 8 connections vs
~3.5 MB/s over one (one 30 s reading). `src/fetch_data.py` now writes `EXTRACTED_OK.txt` after a full extraction, and
`src/after_download.py` waits for that marker (the earlier "file count stable" rule could have fired before
extraction started).

## S7: Counterfactual second views — DONE (300 pairs, 3 scenes)

`python -u src/s7_counterfactual.py --n 300 --out outputs/S7/results.csv` (60 pairs per baseline bin from the final
S4 real rows: chess 121, office 111, heads 68; ~5 min) → `outputs/S7/s7_summary_all.png/.csv`.

| Second view | AbsRel of I [95% CI] | conf (view 1) | depth change vs real J | worse than real J | worse than I alone |
| --- | --- | --- | --- | --- | --- |
| real J | 0.053 [0.051, 0.059] | 5.56 | – | – | – |
| I itself (= F(I,I)) | 0.062 [0.060, 0.064] | 5.77 | 1.3% | 76% | – |
| mirrored I | 0.062 [0.059, 0.066] | 2.23 | 1.6% | 74% | 42% |
| zoomed crop of I | 0.082 [0.075, 0.089] | 1.88 | 3.1% | 94% | 88% |
| other scene | 0.061 [0.058, 0.064] | 1.60 | 1.7% | 72% | 46% |
| grey | 0.063 [0.059, 0.067] | 1.04 | 2.0% | 73% | 55% |

- Same picture as chess alone, in all three scenes. Mirror / other scene / grey ≈ no second view (0.061–0.063 vs
  0.062): DUSt3R falls back to single-image depth. The zoomed crop is the only harmful one (0.082, worse than I
  alone in 88% of pairs): fake but plausible geometry gets used.
- **Confidence flags garbage but not missing stereo:** fakes drop confidence to 1.0–2.2, but J = I keeps 5.77, as high
  as a real J (5.56), in every scene (chess 4.72 vs 4.98, heads 4.29 vs 4.37, office 7.40 vs 7.89).
- How much the real J moves view-1 depth (change_self): 0.7% (< 1 cm), 1.2% (1–3), 1.3% (3–10), 1.7% (10–30),
  2.3% (> 30 cm).

### Chess-only first pass (296 pairs; kept for the record)

`src/s7_counterfactual.py --scenes chess --n 300 --out outputs/S7/results_chess.csv` (pairs drawn from S4 chess
real rows, up to 60 per baseline bin; the < 1 cm bin has only 56 → 296 pairs; 280 s). Keep I, replace J with:
I itself; I mirrored left-right; a zoomed crop of I (80% window, shifted right by 10% of the width, resized back);
a random frame of another scene; a constant grey image. Change = median |d_X − d_J| / d_J after normalising each
depth map by its median. Figure `outputs/S7/s7_summary_chess.png`, table `outputs/S7/s7_summary_chess.csv`
(`src/s7_figure.py`; medians, bootstrap 95% CI).

| Second view | AbsRel of I | conf (view 1) | depth change vs real J | worse than real J | worse than I alone |
| --- | --- | --- | --- | --- | --- |
| real J | 0.061 | 4.96 | – | – | – |
| I itself (= F(I,I)) | 0.073 | 4.95 | 0.016 | 79% | – |
| mirrored I | 0.074 | 2.01 | 0.020 | 81% | 54% |
| zoomed crop of I | 0.100 | 1.74 | 0.041 | 94% | 88% |
| other scene | 0.074 | 1.41 | 0.020 | 81% | 56% |
| grey | 0.075 | 1.02 | 0.028 | 83% | 62% |

- Every counterfactual is worse than the real second view. Mirror / other scene / grey are about as good as no
  second view (0.074–0.075 vs 0.073): DUSt3R then falls back to single-image depth.
- The zoomed crop is the only one that clearly hurts (0.100; worse than I alone in 88% of pairs). It looks like a
  plausible second view but implies wrong geometry (a zoom read as forward motion), and DUSt3R uses it.
- **Confidence separates garbage from real views, but not "no stereo" from stereo:** obvious fakes drop view-1
  confidence from ~5 to 1.0–2.0, but J = I itself keeps 4.95, the same as a real J (4.96). This is the key input
  for S8.
- How much the real J moves view-1 depth (change_self, by baseline): 0.8% (< 1 cm), 1.3% (1–3 cm),
  1.3% (3–10 cm), 2.3% (10–30 cm), 2.6% (> 30 cm).

## Explainer page updated
https://claude.ai/artifact/FnP1mbcBbTUpwEE9hsZEWU now also has the chess results (S4–S6) and the S7 counterfactuals.

## S8: Does DUSt3R know? (2026-12-05) — DONE

`python src/s8_knows.py --tag all --exclude_pose_jump` → `outputs/S8/s8_all.png`, `auroc_all.csv`,
`auroc_within_bin_all.csv`. 1913 real pairs (pairs with a pose failure or pose jump dropped).
**Label "low gain"**: gain_I < τ, τ = 0.0134 = the 95th percentile of gain on the 300 synthetic pure-rotation pairs
(a gain that zero baseline reaches by chance). 1326 of 1913 pairs (69%) are low gain. Also checked at τ = 0.005, 0.01,
0.02. Each score is oriented so that higher should mean "low gain": AUROC 0.5 = no information, below 0.5 = the
signal points the wrong way. Bootstrap 95% CI, 2000 resamples, seed 0.

| Signal (available to DUSt3R at test time) | AUROC [95% CI], τ = 0.0134 | τ = 0.005 / 0.01 / 0.02 |
| --- | --- | --- |
| low mean confidence F(I,J), view 1 | **0.36** [0.33, 0.38] | 0.40 / 0.36 / 0.32 |
| low mean confidence F(I,J), view 2 | 0.33 [0.31, 0.36] | 0.39 / 0.34 / 0.30 |
| confidence drop vs F(I,I) | 0.52 [0.49, 0.55] | 0.50 / 0.52 / 0.53 |
| pair-order agreement (low (I,J) vs (J,I) disagreement) | 0.67 [0.65, 0.70] | 0.63 / 0.66 / 0.70 |
| DUSt3R's own estimated motion (small \|t\| / depth from PnP) | **0.76** [0.74, 0.78] | 0.74 / 0.76 / 0.77 |
| *reference, not available: GT baseline (small)* | 0.73 [0.70, 0.75] | 0.71 / 0.73 / 0.75 |

AUROC within baseline bins (baseline held roughly fixed; < 1 / 1–3 / 3–10 / 10–30 / > 30 cm):
pair-order agreement 0.79 / 0.70 / 0.65 / 0.73 / 0.63; estimated motion 0.85 / 0.53 / 0.66 / 0.60 / 0.59;
mean confidence 0.38 / 0.28 / 0.30 / 0.31 / 0.32.

**Findings**
1. **Confidence does not reveal guessing; it points the wrong way.** Pairs where the second view adds nothing have
   *higher* mean confidence (AUROC 0.36, i.e. 0.64 the other way), in every baseline bin. Confidence lost by adding J
   (vs F(I,I)) carries no information (0.52).
2. **DUSt3R "knows" it barely moved, but only in its pose output.** Its own estimated translation tracks the GT baseline
   over three orders of magnitude (panel C) and detects low-gain pairs best (0.76), a bit better than the GT baseline
   itself (0.73).
3. **Pair-order consistency is a usable second signal** (0.67 overall), and it still works when baseline is held fixed
   (0.63–0.79 within bins), so it is not just a baseline proxy. When (I,J) and (J,I) agree closely, the second view was
   probably not used.
4. Practical rule: ignore DUSt3R's confidence for "is this real stereo?"; look at its estimated camera motion and
   the agreement between the two pair orders.

## S9: Results freeze (2026-12-05) — DONE

`python src/s9_freeze.py` (reads CSVs only) → `outputs/S9/`:
- `results_tables.md` + `table1_gain_vs_baseline.csv`, `table2_counterfactual.csv`, `table3_auroc.csv`
- `fig1_main_gain_vs_baseline.png/.pdf` (S5), `fig2_counterfactual.png` (S7), `fig3_does_dust3r_know.png` (S8),
  `figA_depth_alignment.png` (S1), `figA_baseline_distribution.png` (S2).
Final data: `outputs/S4/results.csv` (2274 pairs), `outputs/S6/classical_all.csv`, `outputs/S7/results.csv`.
Summary at the top of this report.

Cleanup left to the student (nothing deleted): the 30.5 GB archive `data/downloads/7scenes_rendered_depth.tar.gz`
(extracted; re-download takes ~1 h), the empty `data/downloads/parts/`, and the backup
`outputs/S4/results_backup_before_keyfix.csv`.

## Extra check: black borders of the synthetic turns (2026-12-06)

Question from the student: do the black (unseen) areas of synthetic J change the result?
`python -u src/synth_clean.py --out outputs/check_clean_synth/results.csv` (same 300 frames/axes/angles as S4,
~2 min). View A = I turned by −angle/2, view B = I turned by +angle/2 (B = A turned by the full angle, zero baseline);
both cut to the same largest centred 4:3 window that is black-free in both, resized to 512×384. GT depth of A recomputed
from the rendered depth (z_A = z_I / (R_h r_A)_z, nearest); AbsRel F(A,A) is 0.058–0.065 vs 0.055–0.058 for F(I,I) in S4,
and the depth maps line up visually (`outputs/check_clean_synth/examples.png`).

| Angle | crop (width) | gain, black borders (S4) | gain, black-free [95% CI] | black-free, % of error | conf F(A,B) | rot err |
| --- | --- | --- | --- | --- | --- | --- |
| 2° | 96% | +0.0005 | −0.0002 [−0.0008, +0.0003] | 0% | 5.02 | 0.19° |
| 5° | 89% | −0.0001 | +0.0003 [−0.0009, +0.0010] | 1% | 5.89 | 0.18° |
| 10° | 79% | +0.0017 | +0.0014 [+0.0007, +0.0029] | 3% | 6.06 | 0.37° |
| 20° | 60% | +0.0020 | **+0.0070** [+0.0029, +0.0107] | 12% | 3.96 | 1.29° |
| 30° | 42% | −0.0011 | +0.0029 [+0.0009, +0.0063] | 7% | 2.79 | 6.34° |
| all | | +0.0011 [+0.0001, +0.0018] | +0.0011 [+0.0006, +0.0017] | 2% | | 0.31° |

- Up to 10° the black borders change nothing. At 20–30° the black-free pairs show a small, significant gain (12% of the
  error at 20°) that the borders had hidden. With zero baseline this cannot be triangulation; at 30° the two centred
  windows hardly overlap (~0%) and there is still gain, so it is **context** (seeing more of the room), not stereo.
  It is about half the 10–30 cm gain (21%). Real near-pure turns agree (< 1 cm, ≥ 20°: +0.008, n = 20).
- Caveat of this design: bigger angles need smaller crops (more zoom, less overlap), so angle and overlap are mixed.
- S8 threshold: the 95th percentile of the black-free gains is 0.023 (vs 0.0134). S8 at τ = 0.02 gives the same
  conclusions (confidence 0.32, swap 0.70, estimated motion 0.77), so S8 stands.
- Why confidence points the wrong way in S8 (Spearman, 1913 real pairs): conf vs baseline 0.06 (unrelated);
  conf vs AbsRel F(I,J) −0.33 (it forecasts accuracy); gain vs AbsRel F(I,I) +0.43 (pairs with a good single-image guess
  have little to gain). High-confidence pairs are those already good alone, hence "low gain".

Explainer: S3 plot redrawn with the outlier off-chart (`src/explainer_figs2.py`), new all-pairs scatter
(`outputs/explainer/gain_all_scatter.png`), and plain-language notes on S1, S2 sampling, panels E/F, confidence and
S8 added.

## Extra check 2: does turning (without moving) add anything? (2026-12-06)

Follow-up to the black-free result (+0.0070 at 20°). Two tests, ~13 min GPU (`src/run_turn_checks.ps1`),
analysis `src/turn_checks_analysis.py` → `outputs/check_real_turns/turns.png`, `by_rotation.csv`.

**(1) Controls on the black-free synthetic turns** (`synth_clean.py --control` →
`outputs/check_clean_synth/results_control.csv`; the earlier gains reproduce exactly). Same view A, second view:

| Angle | turned view B | B mirrored (same content, broken geometry) | A's window shifted (same photo, no turn) | conf of 2nd view B / mirrored / shifted |
| --- | --- | --- | --- | --- |
| 2° | −0.0002 | +0.0004 | −0.0013 | 5.2 / 1.0 / 4.7 |
| 5° | +0.0003 | +0.0007 | −0.0007 | 6.3 / 1.0 / 3.3 |
| 10° | +0.0014 [+0.0007, +0.0029] | −0.0002 | −0.0050 | 6.8 / 1.0 / 1.9 |
| 20° | **+0.0070** [+0.0033, +0.0107] | +0.0015 [−0.0009, +0.0035] | −0.0051 | 3.8 / 1.0 / 2.0 |
| 30° | +0.0029 [+0.0010, +0.0066] | +0.0035 [−0.0008, +0.0076] | +0.0020 | 1.4 / 1.0 / 3.0 |

- The shifted window is not a neutral control: DUSt3R reads a shifted copy of the same pixels as wrong geometry (like
  the S7 zoomed crop) and depth gets worse.
- At 20° the gain needs a geometrically consistent view: the same content mirrored gives ~0.0015 (n.s.).
- At 30° DUSt3R largely rejects B (conf 1.4, ~0 overlap) and the mirrored B gives the same +0.003: a generic
  "any different second image" effect, not geometry.
- That generic effect also exists on full photos (S7, paired, 300 pairs): AbsRel(I with I) − AbsRel(I with X) =
  +0.0004 [−0.0003, +0.0013] for another room, −0.0007 for grey, +0.0012 [+0.0004, +0.0018] for mirrored I. So the
  ~+0.001 "gain" of pure turns / < 1 cm in S5 is the size of this effect: F(I,I) is a very slightly pessimistic
  reference.

**(2) Real near-pure turns** (`src/real_turn_pairs.py` → `data/pairs_real_turns.csv`, 732 pairs, baseline < 2 cm,
up to 80 per rotation bin × {< 1 cm, 1–2 cm}, seed 0, train sequences only; `depth_eval.py` →
`outputs/check_real_turns/results.csv`). CI = cluster bootstrap over "moments" (scene, seq, frame // 30), since
big turns come from few moments of the videos.

| Turn | < 1 cm: gain [95% CI] (n, moments) | % of error | 1–2 cm: gain [95% CI] (n, moments) | % of error |
| --- | --- | --- | --- | --- |
| 0–2° | +0.0006 [0.0000, +0.0013] (80, 64) | 1% | +0.0007 [+0.0003, +0.0020] (80, 72) | 2% |
| 2–5° | +0.0017 [+0.0005, +0.0026] (80, 55) | 3% | +0.0029 [+0.0008, +0.0043] (80, 61) | 5% |
| 5–10° | +0.0018 [−0.0002, +0.0060] (80, 22) | 2% | +0.0028 [+0.0013, +0.0050] (80, 30) | 6% |
| 10–20° | +0.0096 [−0.0133, +0.0159] (72, 5) | 12% | +0.0024 [−0.0001, +0.0070] (80, 14) | 4% |
| > 20° | +0.0079 [−0.0108, +0.0160] (20, 4) | 10% | +0.0053 [−0.0070, +0.0103] (80, 5) | 6% |

Spearman(rotation, gain): < 1 cm +0.23 [−0.44, +0.66]; 1–2 cm +0.22 [−0.14, +0.39] (cluster bootstrap).
Reference: real pairs moved 10–30 cm gain +0.0114 (21%).

**Verdict: no strong finding.** The medians rise a little with rotation (to ~5–12% of the error at ≥ 10°), but in
real data every ≥ 10° cell comes from only 4–14 moments and all their CIs include 0; the trend is not significant.
Also, big-turn pairs have a worse single-image error (AbsRel F(I,I) 0.078–0.087 vs 0.058), and gain grows with that
(S8 note), so part of the rise is "more room to improve". In synthetic data the 20° effect is real but small and needs
consistent geometry; its second view only re-shows parts of the same photo, so it is not new information.
Reading: a big turn may add a little *context* (at most about half of what 10–30 cm of movement gives); it is not
stereo, and nothing here suggests "reasoning" beyond learned priors. The project title and main claim stand.
For the presentation: one "open observation" slide at the end, with `outputs/check_real_turns/turns.png`.

## Paper draft v1 (2026-12-08)
Course change: the presentation is cancelled; the final deliverable is a paper-format report (>= 5 A4 pages, 10 pt, two columns), due 2026-12-24.
- `paper/main.tex`: Abstract, 1 Introduction, 2 Related work, 3 Method, 4 Experiments (4.1 gain vs baseline, 4.2 pose vs classical, 4.3 counterfactuals, 4.4 does DUSt3R know, 4.5 open observation: large pure turns), 5 Discussion and limitations, 6 Conclusion, 18 references.
- 4 tables (gain, counterfactual, AUROC, black-free turns) and 4 figures (copies of `outputs/S9/fig1-3`, `outputs/check_real_turns/turns.png` in `paper/figures/`).
- About 3,000 words of body text. Not compiled here (no LaTeX on this PC), so the page count is an estimate; compile on Overleaf.
- Every number was taken from the sections of this report; nothing new was computed.
- Author name is a placeholder.


## Phone capture: test recording (2026-12-08) — format check PASS
`python src/phone_check.py --rec test` (loader `src/phone_data.py`) -> `outputs/phone_check/test/` (trajectory.png, alignment.png, pairs.csv, summary.json).
- Stray Scanner export: rgb.mp4 1920x1440 @ 30 fps (478 frames, 16 s), LiDAR depth 256x192 uint16 mm + confidence 0/1/2 per frame, odometry.csv (camera-to-world, per-frame intrinsics).
- **Pose convention:** the odometry is already in OpenCV camera axes. A first run with an OpenGL->OpenCV flip gave rotation errors of 12-48 deg and translation direction ~170 deg vs DUSt3R; testing all 8 conventions on 4 pairs, only 'as stored' fits (0.6-1.1 deg, 0.1-2.8 deg). Fixed.
- **Alignment:** LiDAR depth edges vs RGB Canny edges 1.81 / 2.38 / 4.07 px (best shift <= 3 px), the same quality as the DSAC* rendered depth in S1. High-confidence depth covers 53-63% of pixels.
- **Pose vs ARKit (12 pairs):** rotation error 0.15-1.1 deg (3.7 deg at a 68 deg turn); translation direction 0.1-3 deg for baselines >= 4 cm, 11-104 deg below 0.4 cm (physical limit, as in S6). DUSt3R focal 422-438 px vs ARKit 379 px (+12-15%).
- Depth: AbsRel F(I,I) 0.072 and 0.173 at the two start frames; gains -0.027 to +0.019 (12 pairs only, not a result).
- **Problems for the real recordings:** the test was filmed with the phone upright, so frames are rotated 90 deg (DUSt3R expects upright scenes) -> film in landscape. The test was a close-up (median depth 0.34 m) -> film at room scale. Both added to `data/phone/FILMING_GUIDE.md`.


## Phone capture: desk scene, 3 recordings (2026-12-08)
Recordings (iPhone 15 Pro, Stray Scanner, 30 fps, landscape): `data/phone/desk_turn` (634 frames; lens moved <= 3 cm, turned 50 deg), `desk_side` (629; 23 cm sideways, 4 deg), `desk_walk` (621; 32 cm forward, 8 deg). Identified from the ARKit paths. Median LiDAR depth 0.65 m (7-Scenes: 1.50 m). The last video frame of each recording does not decode; `phone_data.Recording` now keeps only frames present in all streams.

`python src/phone_eval.py` -> `data/phone_pairs.csv` (gap <= 300 frames, up to 60 pairs per recording x baseline bin, spread over rotation bins, seed 0; 720 pairs) -> `outputs/phone/results.csv` (7.1 min). `python src/phone_analysis.py` -> `outputs/phone/{by_bin,by_rec_bin,turn_by_rot,auroc}.csv`, `phone.png`. CIs: cluster bootstrap over 1-s moments. All 720 PnP poses succeeded.

| Baseline | n (moments) | gain [95% CI] | % of error | AbsRel I,I / I,J | rot err | t-dir err |
| --- | --- | --- | --- | --- | --- | --- |
| < 1 cm | 180 (47) | 0.0073 [0.0026, 0.0111] | 11% | 0.068 / 0.053 | 0.21 deg | 23 deg |
| 1-3 | 180 (43) | 0.0121 [0.0091, 0.0142] | 22% | 0.056 / 0.046 | 0.26 | 7.7 |
| 3-10 | 180 (43) | 0.0225 [0.0139, 0.0299] | 36% | 0.062 / 0.036 | 0.38 | 3.1 |
| 10-30 | 120 (29) | 0.0394 [0.0323, 0.0452] | 55% | 0.072 / 0.030 | 0.35 | 0.73 |
| > 30 | 60 (2) | 0.0189 [0.0188, 0.0220] | 25% | 0.076 / 0.057 | 0.28 | 0.37 |

The > 30 cm bin comes from only 2 moments of the walk recording: not readable.

**Confound check: relative baseline** (`python src/parallax_compare.py` -> `outputs/phone/parallax_compare.{csv,png,pdf}`; baseline / median GT depth of I; 7-Scenes = the 1956 S5 real pairs):

| baseline / depth | 7-Scenes gain [95% CI] (% err) | phone gain [95% CI] (% err) |
| --- | --- | --- |
| < 0.5% | 0.0000 [-0.0020, 0.0021] (0%) | 0.0008 [-0.0008, 0.0044] (1%) |
| 0.5-1.5% | 0.0029 [0.0011, 0.0063] (4%) | 0.0097 [0.0055, 0.0123] (13%) |
| 1.5-5% | 0.0037 [0.0023, 0.0056] (6%) | 0.0121 [0.0094, 0.0150] (22%) |
| 5-15% | 0.0088 [0.0051, 0.0121] (15%) | 0.0253 [0.0223, 0.0341] (35%) |
| > 15% | 0.0150 [0.0129, 0.0167] (26%) | 0.0255 [0.0204, 0.0415] (35%) |

**Turn recording:** gain by rotation 0-2 deg -0.001 (lens moved 0.09 cm), 2-5 / 5-10 deg 0.007 (1.0 cm), 10-20 deg 0.016 (1.0 cm), > 20 deg 0.015 (3.0 cm). Rotation and lens movement are confounded (Spearman 0.85), so this recording cannot separate them.

**S8 on phone pairs** (tau = 0.0134, 294 of 720 low gain; cluster-bootstrap CI): mean confidence 0.46 [0.37, 0.56], confidence drop 0.47, pair-order agreement 0.66 [0.57, 0.74], DUSt3R's estimated motion 0.82 [0.75, 0.87], GT baseline 0.83.

**Findings**
1. Same pattern as 7-Scenes once baseline is measured relative to scene depth: no gain at < 0.5% (no parallax), and the gain grows with relative baseline. The 'gain at < 1 cm' on the phone is mostly because the desk is close (0.65 m): 1 cm there is ~1.5% of depth.
2. At the same relative baseline the phone gains about 2-3x more than 7-Scenes (e.g. 1.5-5%: 22% vs 6% of the error). One scene cannot say why (sharper 1920x1440 iPhone images vs 640x480 Kinect RGB, LiDAR GT on high-confidence pixels only, or this textured desk).
3. A hand-held 'turn' is not a pure rotation: the lens moved 1-3 cm, which at desk range is real parallax, and DUSt3R uses it. Only frames that barely moved (0.09 cm) give zero gain.
4. S8 holds in the wild: confidence says nothing (0.46), DUSt3R's own estimated motion detects low-gain pairs (0.82), pair-order agreement helps (0.66).
Limitations: one scene, close range, 2-3 recordings' worth of moments; the student plans more scenes (room scale).


## Phone capture: room scene (2026-12-08)
Recordings: `data/phone/room_turn` (632 frames; lens <= 3 cm, turned 28 deg), `room_side` (625; 31 cm, 5 deg), `room_walk` (332; 49 cm forward, 4 deg). Median LiDAR depth 1.39 m (7-Scenes 1.50 m). `src/phone_eval.py --recs room_turn,room_side,room_walk --pairs data/phone_pairs_room.csv` (759 pairs, same results CSV); analysis scripts now split by scene (`outputs/phone/*.csv`, `phone.png`, `parallax_compare.*`).

| baseline / depth | 7-Scenes % err (gain) | desk % err (gain) | room % err (gain) |
| --- | --- | --- | --- |
| < 0.5% | 0% (0.0000) | 1% (0.0008) | 3% (0.0008) |
| 0.5-1.5% | 4% (0.0029) | 13% (0.0097) | 13% (0.0023) |
| 1.5-5% | 6% (0.0037) | 22% (0.0121) | 4% (0.0020) |
| 5-15% | 15% (0.0088) | 35% (0.0253) | 20% (0.0036) |
| > 15% | 26% (0.0150) | 35% (0.0255) | 18% (0.0071) |

- The room's single-view error is very low (AbsRel F(I,I) ~0.02 vs 0.06 for 7-Scenes and the desk), so absolute gains are small; as a share of the error the room sits near 7-Scenes, not at the desk's 2-3x. The desk's large gains look scene-specific (close range, harder single-view depth).
- room_turn: 85 pairs turned toward a cluttered desk/PC corner (frames 123-276, ~39 deg) have AbsRel F(I,I) 0.15 and gain ~0; elsewhere the turn gains 0.0016-0.0038 at ~1 cm lens movement (~0.7% of depth).
- S8 per scene (tau 0.0134): desk conf 0.46 / order 0.66 / motion 0.82 / GT 0.83; room conf 0.18 / order 0.89 / motion 0.75 / GT 0.73 (room: 621 of 759 low gain). Pooled over scenes conf 0.22, but that mixes scenes with different confidence levels (room conf ~11 vs desk ~5.5), so report per scene.


## Phone capture: shelf scene (2026-12-08)
Recordings: `data/phone/shelf_turn` (652 frames; lens path 24 cm but <= 4 cm from start, turned up to 56 deg), `shelf_side` (623; 44 cm sideways, 7 deg), `shelf_walk` (652; 21 cm forward, 5 deg). Storage shelf with boxes, a paper cutter, cables; median LiDAR depth 1.12 m. Checks (`src/phone_check.py`): depth edges vs image edges 0.9-2.2 px chamfer; rotation error vs ARKit 0.17-0.28 deg (median). `src/phone_eval.py --recs shelf_turn,shelf_side,shelf_walk --pairs data/phone_pairs_shelf.csv` (720 pairs; same results CSV, 2,199 rows in total).

Bug found and fixed: when PnP fails, `Evaluator.pair` returns no pose fields, and the row was appended with 6 columns missing, so the fields shifted. It never happened on desk/room; on the shelf 5 turn pairs failed (73-82 deg apart, little overlap). `phone_eval.py` now reindexes each row to the file's columns; the 5 rows were repaired in place (backup `outputs/phone/results_before_rowfix.csv`). `phone_analysis.py` now also writes `outputs/phone/auroc_by_scene.csv` (desk and room values unchanged).

| baseline / depth | 7-Scenes | desk | room | shelf |
| --- | --- | --- | --- | --- |
| < 0.5% | 0% (0.0000) | 1% (0.0008) | 3% (0.0008) | 2% (0.0010) |
| 0.5-1.5% | 4% (0.0029) | 13% (0.0097) | 13% (0.0023) | 5% (0.0029) |
| 1.5-5% | 6% (0.0037) | 22% (0.0121) | 4% (0.0020) | 12% (0.0062) |
| 5-15% | 15% (0.0088) | 35% (0.0253) | 20% (0.0036) | 45% (0.0265) |
| > 15% | 26% (0.0150) | 35% (0.0255) | 18% (0.0071) | 74% (0.0520) |

(% of single-view error removed; median gain in brackets. Single-view AbsRel: 7-Scenes ~0.06, desk ~0.06, room ~0.02, shelf ~0.05.)

- All four datasets: no gain below 0.5% relative baseline, gain grows with it. That part is robust.
- How much it grows is scene-dependent. The shelf matches 7-Scenes up to 5% and then gains far more (45%, 74%); the desk is higher early; the room is lowest. No single "phone vs Kinect" factor explains this, so finding 2 of the desk section (phone gains 2-3x) does not hold as a general claim.
- shelf_turn: gain ~0 at every rotation bin (0.0025 at 0-2 deg down to -0.0034 at > 20 deg), lens moved ~1-3 cm (~1-3% of depth). 5 of 180 turn pairs at 73-82 deg: PnP failed.
- S8 per scene (AUROC, cluster-bootstrap 95% CI), tau 0.0134:

| signal | desk | room | shelf |
| --- | --- | --- | --- |
| low confidence | 0.46 [0.37, 0.56] | 0.18 [0.09, 0.29] | 0.31 [0.25, 0.37] |
| confidence drop | 0.47 | 0.48 | 0.54 |
| pair-order agreement | 0.66 [0.57, 0.74] | 0.89 [0.83, 0.94] | 0.61 [0.53, 0.68] |
| DUSt3R's estimated motion | 0.82 [0.75, 0.87] | 0.75 [0.57, 0.88] | 0.89 [0.84, 0.93] |
| GT baseline (reference) | 0.83 | 0.73 | 0.89 |

  Confidence is uninformative or points the wrong way in all three scenes (2 of 3 wrong way, like 7-Scenes). DUSt3R's own estimated motion is the most reliable signal (0.75-0.89); pair-order agreement helps everywhere but varies (0.61-0.89).


## S10: two more 7-Scenes scenes, fire and pumpkin (2026-12-08)
Why: the instructor asked for more experiments; this answers the "only 3 scenes" limitation (MASt3R was dropped: it is other students' work).
- Data: `src/fetch_data.py rgb --scenes fire pumpkin` (Microsoft zips 2.3 + 2.9 GB) and `depth --scenes fire pumpkin` (from the kept 30.5 GB archive; 6,004 files). Rendered depth exists for fire seq 01-02 and pumpkin seq 02/03/06/08 (= train split).
- Alignment (`src/s1_alignment.py`, frames 0/400/800, `outputs/S10/align_{fire,pumpkin}/`): fire 2.8-4.1 px (chess 2.3-4.3); pumpkin 6.4-6.6 px, frame 0 29.7 px. By eye the pumpkin depth edges sit on the sofa, pumpkin, cabinets and machines; frame 0 is blurry with few image edges, so the score is high, not the alignment. Raw depth visibly off, as in chess.
- Single-view AbsRel (`src/s1_mono_absrel.py`, 5 frames): fire 0.044, pumpkin 0.031.
- Pairs: `src/s2_pairs.py --scenes fire pumpkin --train_only --n_sample 1300 --synth_per_cell 20` (new flag `--train_only`: sequences with rendered depth, so no top-up step) -> `data/pairs_sweep_fp.csv` (1300; 130 per scene x baseline bin) + `data/pairs_synth_rot_fp.csv` (200). No real pairs < 1 cm with rotation >= 10 deg in these scenes.
- Run: `src/run_s10.ps1` (S4 depth_eval + S6 classical) -> `outputs/S10/results.csv`, `classical.csv` (1500 rows each; 0.51 s/pair, ~13 min GPU). Real-pair pose success 99.6% (5 failures).
- 5-scene analysis (frozen 3-scene CSVs untouched): `outputs/S10/results_5scenes.csv` (3774 rows) and `classical_5scenes.csv`; `src/s5_figure.py ... --tag 5scenes_nojump --exclude_pose_jump --out outputs/S10/S5`; `src/s8_knows.py ... --tau 0.0134 --exclude_pose_jump --tag 5scenes --out outputs/S10/S8` (tau kept at the frozen value; fire+pumpkin synthetic pairs alone give 0.0081).

**Stereo gain, median [95% CI], pose-jump pairs excluded:**

| baseline | 3 scenes (frozen) | 5 scenes |
| --- | --- | --- |
| 0 (synthetic) | 0.0011 [0.0002, 0.0017] | 0.0013 [0.0006, 0.0017] |
| < 1 cm | 0.0010 [0.0002, 0.0019] | 0.0009 [0.0005, 0.0012] |
| 1-3 | 0.0031 [0.0022, 0.0038] | 0.0027 [0.0021, 0.0033] |
| 3-10 | 0.0050 [0.0040, 0.0062] | 0.0047 [0.0040, 0.0057] |
| 10-30 | 0.0114 [0.0097, 0.0130] | 0.0084 [0.0073, 0.0095] |
| > 30 | 0.0151 [0.0137, 0.0166] | 0.0116 [0.0104, 0.0130] |

Per scene, gain as % of single-view error (< 1 / 1-3 / 3-10 / 10-30 / > 30 cm): chess 1/5/12/28/31, heads 0/6/11/23/33, office 4/4/6/14/12, fire 4/13/16/16/21, pumpkin 0/2/5/10/11. Single-view AbsRel: chess 0.073, fire 0.061, heads 0.054, office 0.054, pumpkin 0.034.

Pose (5 scenes): DUSt3R translation-direction error 52.7 / 30.9 / 8.4 / 4.5 / 2.7 deg per bin (3 scenes: 53.7 / 28.9 / 8.2 / 4.4 / 2.6); classical 72.3 / 50.6 / 14.8 / 6.9 / 5.1. DUSt3R beats classical in every bin, as before.

**S8, 5 scenes (AUROC [95% CI], 3199 real pairs, 2386 low gain):** low confidence 0.32 [0.30, 0.34] (3 scenes 0.36), confidence drop 0.57, pair-order agreement 0.71 [0.69, 0.73] (0.67), DUSt3R's own estimated motion 0.75 [0.73, 0.76] (0.76), GT baseline 0.70. Per scene (conf / order / motion): chess 0.32/0.72/0.82, fire 0.40/0.70/0.67, heads 0.63/0.43/0.77, office 0.27/0.76/0.65, pumpkin 0.24/0.72/0.71.

**Findings**
1. The main result holds on 5 scenes: no gain at zero baseline (synthetic) or < 1 cm, gain grows with baseline. Narrower CIs.
2. The large-baseline gains are smaller with 5 scenes (> 30 cm: 0.0116 vs 0.0151), because pumpkin (easiest single-view depth, AbsRel 0.034) and fire gain less. How much the second view helps depends on the scene, as in the phone study.
3. Pose results unchanged; DUSt3R beats SIFT + essential matrix in every bin.
4. S8 unchanged in direction: confidence points the wrong way overall and in 4 of 5 scenes (heads is the exception, 0.63); DUSt3R's own estimated motion is the best signal (0.65-0.82 in every scene). Pair-order agreement is good except in heads (0.43).


## Paper draft v3: five scenes + three phone scenes (2026-12-08)
`paper/main.tex` updated (about 4,050 words, up from 3,380; not compiled here, no LaTeX installed). `paper/overleaf_upload.zip` rebuilt with main.tex and the 5 figures it uses.
- Main results (Sec. 4.1, Table 1, Fig. 1), pose (4.2) and "does DUSt3R know" (4.4, Table 3, Fig. 3) now use five scenes (3,247 real + 500 synthetic pairs; S10). New paragraph: gain depends on the scene (11-33% of the error above 30 cm).
- Counterfactual (4.3) and large turns (4.5) stay on the first three scenes; the text and limitations say so.
- Phone section (4.6) rewritten for desk, room and shelf: relative-baseline table vs 7-Scenes (5 scenes), per-scene "does it know" table, turn result per scene. New figure `figures/parallax_compare_5scenes.pdf` (`src/parallax_compare.py --s4 outputs/S10/results_5scenes.csv --tag _5scenes`; the script now extends its depth cache and takes `--tag`).
- Data checks run on all 9 phone recordings (`src/phone_check.py`, `outputs/phone_check/<rec>/`): depth edges 0.8-2.2 px from image edges; DUSt3R vs ARKit rotation 0.15-0.33 deg (median).
- New discussion paragraph "Whether vs how much"; limitations and conclusion updated; abstract numbers: 1-2% / 22%, AUROC 0.32 / 0.75 / 0.71.
- Checks: no undefined refs or cites, environments balanced, every number traced to `outputs/S10/` or `outputs/phone/` CSVs. The old 3-scene figures stay in `paper/figures/`.

## Local LaTeX setup (2026-12-17)
Overleaf login failed, so LaTeX now runs on this PC.
- Compiler: Tectonic 0.15 in its own conda env `tex` (`conda create -n tex -c conda-forge tectonic`); fetches only the packages the paper needs. It uses the XeTeX engine, not pdfLaTeX; fonts come out as TeX Gyre Termes (same Times look).
- Editor: VS Code + LaTeX Workshop; `.vscode/settings.json` points it at Tectonic, builds on save, PDF in a tab, SyncTeX (Ctrl+click jumps between source and PDF).
- Manual build: `C:/Users/xrlab/miniconda3/envs/tex/Library/bin/tectonic.exe --synctex --keep-logs main.tex` in `paper/`.
- Result: `paper/main.pdf`, **7 pages**, no undefined references or citations. Minor: three slightly overfull lines (main.tex ~240, ~432, ~484; up to 25 pt); text in Fig. 4 and Fig. 5 is small at column width. Not changed (waiting for the student's read-through).

## Paper fixes (2026-12-17)
- Author line: "Islam Salikh (202688589), Pusan National University". Code link left as is (student: on hold).
- Overfull lines: none left. Table 1: two-line "AbsRel" header, column gap 2 pt; Table 5: column gap 2 pt; Table 6: shorter row labels ("Low conf. (view 1)", "Pair order", "Small est. motion", "GT baseline (ref.)").
- Figs. 4 and 5 are now full width (`figure*`), drawn at paper size (7.1 x 2.7 in, 8 pt text) so text is readable 1:1. New `--paper` flag in `src/turn_checks_analysis.py` (also got argparse + `--seed`) and `src/parallax_compare.py`; outputs `outputs/check_real_turns/turns_paper.{pdf,png}` and `outputs/phone/parallax_compare_5scenes_paper.{pdf,png}`, copied to `paper/figures/`. Fig. 4 labels now "pairs/moments" (one series above its CI, the other below). The rerun rewrote `by_rotation.csv` and `parallax_compare_5scenes.csv` byte-identically (git shows no change).
- References: all 18 checked online (authors, venue, year, volume/pages where given): no errors found. Hartley & Zisserman 2nd ed. is dated 2003 by libraries and 2004 by the publisher; 2004 kept.
- Number check: Sec. 4.4 Spearman values (0.11 / -0.43 / +0.50) recomputed with new `src/s8_spearman.py --results outputs/S10/results_5scenes.csv --exclude_pose_jump` on the 3,199 pairs: +0.113 / -0.427 / +0.501, so the paper is right (the 0.06 / -0.33 / +0.43 in the S8 notes are the 3-scene values). Table 5 checked against `outputs/phone/parallax_compare_5scenes.csv`: matches.
- Build: 7 pages, no overfull boxes, no undefined references.
- Noticed, not changed: Fig. 2's figure title still says "S7: ..." (internal session name), and Figs. 1-3 have small text (Fig. 1 subtitle, Fig. 3 legend).


## Paper fixes, student re-read round 1 (2026-12-17)

- Code link moved from the author block to a footnote at the end of Intro paragraph 2. `\newpage` before
  "We ask three questions", so the question list starts the right column and Section 3 Method starts on page 2.
- Abstract: the AUROC sentence rewritten in plain words (0.5 = chance; estimated motion, pair-order swap).
- 3.3 Pair sampling rewritten: rotation ranges named (0-2, 2-5, 5-10, 10-20, >20 deg); per-scene counts checked in
  `outputs/S10/results_5scenes.csv` (fire, pumpkin 130 per bin; chess 708, heads 495, office 771; 3,274 real pairs).
- H = K R K^-1 explained where it is used (3.3); Related Work now says "depth-independent warp (homography)".
- 3.4: new example figure (now Fig. 1) `src/s7_examples.py` -> `outputs/S7/examples_paper.{pdf,png}`, copied to
  `paper/figures/fig_cf_examples.pdf`. One chess pair (chess/6, frames 70-88, 31 cm); AbsRel values in the titles
  are read from `outputs/S7/results.csv`.
- Counterfactual result figure (now Fig. 3): `src/s7_figure.py --paper` (no thumbnail row, no "S7:" title,
  paper size) -> `outputs/S7/s7_summary_all_paper.{pdf,png}`. Run from `src/`:
  `python s7_figure.py --results ../outputs/S7/results.csv --tag all --paper`. `s7_summary_all.csv` unchanged.
- 3.5 rewritten: why we ask, what "low gain" / tau means and where 0.0134 comes from, the four signals in plain
  words, and how to read AUROC.
- Section 4 renamed "Results" (setup is all in Section 3).
- Build: 8 pages (was 7; page 8 = tail of references), no overfull boxes, no undefined references.

## Paper fixes, student re-read round 2 (2026-12-17)

- Fig. 4 ("Does DUSt3R know?") redrawn at paper size by the new `src/s8_paper_figure.py` (reads
  `outputs/S10/results_5scenes.csv` and `outputs/S10/S8/auroc_5scenes.csv`, asserts the same 3,199 pairs / 2,386 low
  gain as s8_knows.py) -> `outputs/S10/S8/s8_5scenes_paper.{pdf,png}`, copied to
  `paper/figures/fig3_does_dust3r_know_paper.pdf`. A: AUROC bars with CI instead of six ROC curves. B: median
  confidence per baseline bin, J helped vs not (new, bootstrap CI, seed 0): "did not help" is higher in every bin
  (5.63-7.55 vs 3.98-5.46). C: estimated motion vs GT baseline (as before).
- Captions rewritten for plain reading: Table 1 (95% CI, t-dir), Fig. 3 (left/right panels explained), Fig. 4,
  Table 3 (what AUROC means; ranking of DUSt3R's own signals stable over tau).
- Build: 8 pages, no overfull boxes, no undefined references.

## Paper fixes, student re-read round 3 (2026-12-17)

- Fig. 2 (main gain figure) redrawn at paper size: `src/s5_figure.py --paper` (same panels, shorter titles and
  legends, plain-degree log ticks, no suptitle). Run from the project root:
  `python src/s5_figure.py --results outputs/S10/results_5scenes.csv --classical outputs/S10/classical_5scenes.csv
  --tag 5scenes_nojump --exclude_pose_jump --out outputs/S10/S5 --paper` ->
  `outputs/S10/S5/main_figure_5scenes_nojump_paper.{pdf,png}`, copied to
  `paper/figures/fig1_main_gain_vs_baseline_paper.pdf`. `bins_5scenes_nojump.csv` regenerated identically.
- Build: 8 pages, no overfull boxes, no undefined references.

## Paper fixes, student re-read round 4 (2026-12-17)

- Fig. 2D relabelled (`src/s5_figure.py --paper`): "$I$, seen alone" (conf_II), "$I$, seen with $J$" (conf_IJ,
  view 1), "$J$, seen with $I$" (conf2_IJ, view 2). Same command as round 3; `bins_5scenes_nojump.csv` byte-identical.
  Caption D now says what each line is.
- Fig. 4C (`src/s8_paper_figure.py`): both axes now in the same unit, motion as % of depth. x = GT baseline / median GT
  depth of I (from the cache `outputs/phone/depth_I_7scenes.csv`, which already covered all 3,199 pairs; no frames added),
  y = DUSt3R's |t|/med(d). Dashed y = x line. Est/GT ratio median 1.02 (IQR 0.93-1.27), Spearman 0.96. 2 pairs with
  GT baseline exactly 0 cannot be drawn on a log axis (they were not drawn before either). Caption explains the
  unit and why red points appear at large motion (gain > 0 but < tau, mostly easy scenes).
- Answered in chat (no paper change): helped / not helped = G >= tau / G < tau (defined in 3.5); Fig. 5 explained.
- Build: 8 pages, no overfull boxes, no undefined references.

## Paper fixes after two independent TA-style reviews (2026-12-17)

Two fresh Opus reviewers (medium effort, no shared context) both scored the paper 84/100 (91-93 after fixes). Every
point below was checked against the CSVs/code before acting. Groups 1-2 of the merged list were done; group 3
(related work: CroCo, El Banani et al., Torr GRIC, Stray Scanner cite; qualitative error-map figure) is NOT done.

Data / analysis fixes (no model rerun; originals kept, new files carry `_v2`):
- **Bug, GT rotation** (`src/s2_pairs.py`): 7-Scenes rotation blocks are not orthonormal (det ~0.9995), and
  trace(R_j^T R_i) added a false 0.7-1.75 deg (heads seq-02 37/38 are identical images: 1.75 -> 0.009 deg). Fixed in
  s2_pairs.py (SVD projection) and `src/fix_v2.py` (rewrites rot_deg/rbin, keeps rot_deg_old). 232/3,274 sweep pairs
  and 91/732 real-turn pairs change rotation bin. All-pairs stats rerun into `outputs/S2_v2/`, `outputs/S10/S2_v2/`
  (sample CSVs written there, `data/` untouched): <1 cm & >=10 deg 157 -> 153; >20 deg 25 (6 moments); share of <1 cm
  pairs with rot < 2 deg 69% -> 85%.
- **Duplicate frames**: 26 sweep pairs (heads 18, fire 6, office 2; 25 in <1 cm) have pixel-identical frames
  (`dup_frame`, md5 of decoded pixels; byte md5 finds only 15). Also 7 real-turn pairs and 6 S7 counterfactual pairs.
  All dropped: sweep 3,247 -> 3,221 real pairs, S8 3,199 -> 3,175, S7 300 -> 294, real turns 732 -> 725.
- **Cluster bootstrap** (moments = scene, seq, i // 30) now everywhere: `s5_figure.py --cluster --exclude_dup`,
  `s8_knows.py --cluster --exclude_dup`, `s8_paper_figure.py --cluster --exclude_dup`, `s7_figure.py --cluster
  --dup_from`. Table 1 <1 cm: 0.0010 [.0000, .0031] (was 0.0009 [.0005, .0012]); >30: 0.0116 [.0090, .0141].
- **S8 additions** (`outputs/S10/S8/auroc_*_5scenes_v2.csv`): GT baseline / median GT depth reference 0.74 [.67, .80]
  (= estimated motion 0.74 [.69, .79]); relative label (gain < 10% of AbsRel F(I,I), 1,659/3,175): conf 0.39, order
  0.62, motion 0.75, GT rel 0.76; tau sweep .005/.0113/.02/.023; per scene; within bins (pair order beats motion in
  3/5 bins). Reversed confidence = 0.68.
- **Synthetic turns** (`turn_checks_analysis.py --results .../results_v2.csv --exclude_dup --tag _v2`,
  `outputs/check_real_turns/synth_turns_v2.csv`): bootstrap CIs for mirrored B; paired turned - mirrored:
  20 deg 0.0049 [0.0029, 0.0077], 10 deg 0.0017 [0.0007, 0.0032], 30 deg 0.0002 [-0.0019, 0.0032]. Different source
  frames per angle; 20-deg set has the hardest single-view depth (0.065). Real-turn CIs with 4-5 moments are
  seed-dependent (<1 cm >20 deg lower end -0.011 .. +0.004).
- **Phone/7-Scenes** (`parallax_compare.py --s4 outputs/S10/results_5scenes_v2.csv --exclude_dup --tag _5scenes_v2
  --paper`): 7-Scenes <0.5% row is now 0.0002 (was exactly 0 because of duplicates).

Text fixes (group 1): estimated-motion vs GT claim rewritten; sign of the control differences; zoomed crop described
as a valid zero-baseline view DUSt3R misreads (+32%, ratio of medians; motion not measured, stated as hypothesis);
Fig 2D "weakly (0.11)"; phone over-claims softened (room non-monotone, pair order best in room, "more on the scene
than on the camera"); "at most half" -> 21-86% with few moments; view-2 conf 1.4; "% err" = median gain / median
AbsRel(I,I) everywhere (per-scene 30/32/20/14/13%); Table 1 header cm; "other scene" everywhere; "garbage" removed;
"black-free" out of the abstract; J=I confidence "about as high" (per scene within 0.5); sanity AbsRel for all five
scenes; tau choice explained (fixed before fire/pumpkin); "low gain" label renamed in Fig. 4; F(J,J) noted as unused.
- Figures redrawn and copied to `paper/figures/` (same file names): Fig 2, 3, 4, 5, 6.
- Build: 8 pages (reference list now \footnotesize), no overfull boxes, no undefined references.

## TA-review group 3 (2026-12-18)
- Related Work: CroCo (DUSt3R's cross-view-completion pretraining, NeurIPS 2022), El Banani et al. (probing 3D
  awareness, CVPR 2024), Torr (homography vs fundamental-matrix model selection, CVPR 1997). Stray Scanner cited in
  §4.6. Torr/Fitzgibbon/Zisserman IJCV 1999 was checked but dropped for space.
- New script `src/error_maps.py` (DUSt3R F(I,I) and F(I,J) on one pair, per-pixel |s d - gt|/gt after median
  scaling, difference map; `--layout row|column`). GPU run ~seconds.
  - Pair chosen as the >30 cm pair whose gain is closest to the bin median (0.01163; 652 pairs, no pose jumps, no
    duplicates): chess seq 6, frames 67->88, 36.5 cm, gain 0.0115. AbsRel 0.0533 -> 0.0418 (matches
    results_5scenes_v2.csv). J lowers error on 74.9% of valid pixels; by >0.05 on 8.0%; raises it by >0.05 on 1.1%.
  - Fig. 1's pair (70->88, 31 cm) checked first: AbsRel 0.0450 -> 0.0416 (matches S7 CSV), gain 0.0034, below the
    bin median, so not used. Outputs in `outputs/error_maps/` (+ .json stats).
  - Paper: new single-column Fig. 3 (`paper/figures/fig_error_maps.pdf`) + one sentence in §4.1.
- Space: float gaps tightened (\dbltextfloatsep, \floatsep, caption skip), "et al." for author lists of 5 or more, journal
  volume/pages dropped, four one-word last lines on page 2 trimmed. Back to 8 pages; 0 overfull, 0 undefined.
- Float placement: every figure now on the page of its first citation or the next page.

## Second TA review (2 independent reviewers: geometry, contribution) and top-3 revisions (2026-12-18)
Reviews: no fatal flaw; B grade 85/100. Shared main point: no reference for how much J *could* help.
Old main.tex saved as `outputs/main_before_top3.tex`.

### R1 stereo reference: `src/s11_reference.py`, `src/s11_summary.py` -> `outputs/S11/`
- Per real pair (3,221, GPU 0.42 s/pair): co-visible pixels (GT point projects into J, agrees with J's GT depth
  within 10%), parallax = image motion minus rotation homography (px at 512), ideal triangulation error
  sigma/parallax (sigma 0.5 / 1 px, capped at 1), GT floor (GT depth disagreement of the two frames on co-visible
  pixels), DUSt3R AbsRel on co-visible / non-co-visible pixels. All-pixel AbsRel reproduces results_5scenes_v2 (<1e-6).
- Per bin (<1, 1-3, 3-10, 10-30, >30 cm), medians: co-visible 94/88/86/78/61%; parallax 1.5/4.6/14.3/34/79 px;
  GT floor 0.14-0.27%; ideal tri (0.5 px) 0.36/0.12/0.038/0.016/0.0066, (1 px) 0.67/0.23/0.076/0.031/0.013;
  DUSt3R AbsRel(I,J) co-visible 0.059/0.052/0.043/0.037/0.032; gain co-visible 0.0011/0.0027/0.0053/0.0091/0.0127,
  non-co-visible 0.0009/0.0014/0.0022/0.0055/0.0090. Share of reachable reduction achieved (ratio of medians,
  cluster CI): 10-30 cm 28% [23,33] (0.5 px) / 48% [37,74] (1 px); >30 cm 33% [28,37] / 40% [34,45].
  >30 cm: 95% of pairs above the 0.5 px reference. One heads pair (2, 466->520) has no co-visible pixels.
- Reading: below 3 cm relying on one image is right (triangulation would be worse); above 10 cm DUSt3R
  under-uses parallax (about a third of what is reachable). GT error and missing overlap do not explain it.

### R2 "Does DUSt3R know?": `src/s12_know_extra.py`, `src/s12_hf_detector.py` -> `outputs/S12/`
- Within quintiles of AbsRel F(I,I): confidence view 1 0.46 [0.38,0.54] (chance), motion 0.81, pair order 0.59.
- Loss derivation in paper: min_C C*l - alpha log C -> C* = alpha / l (confidence = inverse expected error).
- Classical GRIC H vs F (SIFT, sigma 1 px; 3,163 pairs with a fit): AUROC 0.74 [0.71,0.77]; taus .005/.0113/.02/.023
  0.72/0.74/0.72/0.73; relative label 0.73. Same as DUSt3R's estimated motion.
- Natural mix (all pairs j-i<=60: <1 cm 1.5%, >10 cm 78%): 64% low gain; AUROC motion 0.67 [0.63,0.71], pair order
  0.71, classical 0.63, confidence 0.30.
- Operating point motion <= 6.1% of depth (Youden): precision 87% (natural 86%), recall 66% (natural 29%).
- Within bins, pair order minus motion: only 10-30 cm excludes 0 (0.14 [0.07,0.22]).

### R3 focal test: `src/s13_focal.py` -> `outputs/S13/` (AbsRel reproduces stored values <1e-6)
- Black-free turns (300): true focal 420/crop_frac. 20 deg: true 703 px, F(A,A) 560, F(A,B) 683, F(A,mirrored B) 585.
  10 deg: 529 / 503 / 533 / 506. Spearman(gain, drop in |log f error|) 0.38 (mirrored 0.05). 20 deg: 41/60 pairs with
  log-f error drop > 0.1 gain 0.0106 (median), others 0.0004. -> large-turn gain = focal (self-calibration).
- Zoomed crop (294 S7 pairs, 6 dups dropped): view-1 focal up in 91% (median 452 -> 507 px, true 420), depth relief
  (std log depth) down in 93%; PnP ok on 113/294: translation along optical axis (median |t_z|/|t| 0.995), forward
  (t_z < 0) in all 113. -> zoom read as forward motion.

### Paper
- New Method paragraph "How much could J help?"; §4.1 paragraph with R1 numbers; §4.2 <1 cm wording (parallax ~1.5 px,
  GT pose noise); §4.3 crop explained (measured); §4.4 rewritten (loss derivation, within-quintile, classical row in
  Table 3, natural mix, operating point, pair-order ambiguity and within-bin CIs); §4.5 retitled "a focal-length gain";
  Discussion (regimes, beyond two views), limitation (8), Conclusion, Abstract updated. Removed a stale \newpage.
- Build: 9 pages, 0 overfull, 0 undefined.



## Fresh verification and paper rebuild from the Dec 17 version (2026-12-18/19)

- Reran every post-review analysis into new folders: `outputs/error_maps_rerun/`, `outputs/S11_rerun/`,
  `outputs/S12_rerun/` (+ `with_hf/`), `outputs/S13_rerun/`. All CSV/JSON outputs identical to the stored ones;
  error-map PNGs pixel-identical. Main-table scripts rerun with v2 settings (`outputs/S10_rerun/`, `*_v2rerun*` files in
  `outputs/S7/`, `outputs/check_real_turns/`, `outputs/phone/`): identical CSVs, paper figures pixel-identical.
  `fix_v2.py` rerun to the scratchpad: identical to `results_5scenes_v2.csv`.
- Caveats found by reading the code (numbers right, wording must be careful): crop "forward motion in all 113" is forced
  by PnP reusing the view-1 focal (not used in the paper); "GT floor" is mesh-vs-mesh consistency, not mesh error;
  6% motion threshold is in-sample; confidence within quintiles 0.46 on average but 0.32 in the hardest fifth.
- Spearman on the 3,175 S8 pairs without duplicates: conf vs baseline +0.112, conf vs AbsRel(I,J) -0.429, gain vs
  AbsRel(I,I) +0.504.
- Paper: `paper/main.tex` rebuilt from `handoff/main_checked_dec17.tex` (old main.tex = handoff/main_current_unverified.tex).
  Subtitle kept: "How Much Does DUSt3R Use the Second Image?" (student's choice). Added: ideal-triangulation reference
  (new Table 1), confidence within fifths + loss derivation, classical GRIC row and natural mix + operating point,
  focal-length explanation for large turns and the crop; all numbers updated to v2 (dups dropped, cluster CI).
  Removed: the 3-scene >30 cm sentence, a stale \newpage, "context" reading. Error-map figure left out (space).
- Build: 9 pages, 0 overfull, 0 undefined references.

## Dec 19 round: highlight off, page-1 fix, expert review

- Stripped all 93 `\new{}` marks and the colour macro from `paper/main.tex` (marked copy: `handoff/main_marked_dec19.tex`).
- Page 1: "more than it moves.¹" and its footnote now end in column 1. Five small paraphrases in the abstract/intro (no numbers changed).
- Build: 9 pages, 0 Overfull, 0 undefined.
- DL4CV-expert subagent review (read-only). Checked by hand: `src/error_maps.py` never plots confidence; `fig_cf_examples` uses chess 70->88, the error-map pair is 67->88 (gain 0.0115; closest to the >30 cm median among chess pairs; not checked against the other scenes).
  Proposal: (1) new full-width qualitative figure, 2 rows (<1 cm pair, >30 cm pair; median-gain pair per bin): I, J, depth F(I,J), conf F(I,I), conf F(I,J), error difference; (2) drop fig_cf_examples (thumbnails into the counterfactual plot); (3) tables 7 -> 2: merge tab:gain into tab:ref, merge tab:auroc + tab:phoneknow, drop tab:cf, tab:turns, tab:phone (their key numbers into text/captions). Estimated net space: positive.

### Dec 19, part 2: review plan applied (student said "Go ahead")
- **New Fig. 1 (qualitative)**: `src/qual_figure.py` (GPU, a few seconds) -> `outputs/qual/qual_fig.{pdf,png,json}`, copied to
  `paper/figures/fig_qual.pdf`. Rule: in each bin, the chess pair (no pose jump, no duplicate frame) with gain closest to the
  bin median (<1 cm: 609 pairs, median 0.00104 -> chess 2 872->877, 0.50 cm, gain 0.00103; >30 cm: 652 pairs, median 0.01163
  -> chess 6 67->88, 36.5 cm, gain 0.01151). Rerun values match the CSV: AbsRel 0.0597->0.0586, conf 5.93/6.04;
  AbsRel 0.0533->0.0418, conf 3.78/5.08.
- **Counterfactual figure** with thumbnails beside the bars: `s7_figure.py --results ../outputs/S7/results.csv --tag all_v2thumbs
  --paper --cluster --dup_from ../outputs/S10/results_5scenes_v2.csv --thumbs chess,6,67,88 --height 2.4`
  -> `paper/figures/fig2_counterfactual_thumbs_paper.pdf`. Medians identical to `s7_summary_all_v2rerun.csv`. fig_cf_examples removed from the paper.
- **Fig. 4A GRIC bar**: `s8_paper_figure.py ... --cluster --exclude_dup --gric ../outputs/S12_rerun/with_hf/auroc_taus_rel.csv
  --out ../outputs/S10/S8/s8_5scenes_v2gric_paper` -> `paper/figures/fig3_does_dust3r_know_gric_paper.pdf`; GRIC 0.738 [0.705, 0.770].
- **Tables 7 -> 2**: Table 1 = old gain + ideal-reference tables (sigma=1, co-vis. and t-dir columns dropped; co-vis. 94->61% in
  caption). Table 2 = 7-Scenes AUROC [CI] + range over other labels (min-max of the old table) + iPhone per scene. Dropped
  tab:cf, tab:turns, tab:phone; key numbers moved to text/captions (worse-than-I 42-55%, 20 deg CI, crop widths, phone AbsRel).
- Wording: confidence-scale sentence (C = 1 + e^x, from dust3r `reg_dense_conf`), "low gain" in place of "useless"/"no help"/"added nothing" in 4 places.
- Build: `main.pdf` 9 pages, 0 Overfull, 0 undefined. `main_changes.tex` -> `main_changes.pdf` shows all Dec 19 changes in blue (same build checks).

