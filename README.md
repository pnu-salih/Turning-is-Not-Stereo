# Turning Your Head Is Not Stereo: How Much Does DUSt3R Use the Second Image?

Final project for *Deep Learning for Computer Vision*, Pusan National University, 2026.

DUSt3R reconstructs 3D from two images. A second image can only add depth information through parallax, which
requires the camera to *move*, not just turn. This project measures how much DUSt3R's depth actually improves when the
second image is added, how that depends on the camera baseline, and whether DUSt3R can tell when the second image
contributed nothing. No training: inference with the public DUSt3R ViT-L/512 checkpoint and analysis only.

The report is in [`paper/main.tex`](paper/main.tex) (figures in `paper/figures/`).

## Method in brief

- **Stereo gain** of a pair (I, J), measured on the depth of image I:
  G = AbsRel(F(I, I)) − AbsRel(F(I, J)),
  where F(I, I) is DUSt3R given the same image twice (single-view depth); both depths are median-scaled to ground
  truth. G ≈ 0 means the second image added nothing.
- **Data:** Microsoft 7-Scenes (chess, heads, office, fire, pumpkin) with the DSAC* rendered depth aligned to RGB;
  3,247 real pairs sampled evenly over five baseline bins, plus 500 synthetic pure rotations (zero baseline).
- **Case study:** three scenes (desk, room, shelf) recorded with an iPhone 15 Pro, with LiDAR depth and ARKit poses
  as ground truth; each scene filmed turning in place, stepping sideways and walking forward (2,199 pairs).

## Main results

Share of DUSt3R's single-view depth error removed by the second image (median over pairs, five 7-Scenes scenes):

| Camera moved | pure turn (synthetic) | < 1 cm | 1–3 cm | 3–10 cm | 10–30 cm | > 30 cm |
| --- | --- | --- | --- | --- | --- | --- |
| error removed | 2% | 1.5% | 5% | 9% | 16% | 22% |

1. **Turning is not stereo.** Without camera translation the second image barely changes the depth; the gain grows
   with baseline. At a fixed baseline, more rotation does not add gain. The phone recordings show the same pattern
   once baseline is measured relative to scene depth (no gain below 0.5%), although how much the gain grows depends
   on the scene.
2. **Fake second views.** A grey image, a mirrored copy or a photo of another room give the same depth as no second
   view; a plausible-but-wrong view (a zoomed crop) makes depth worse (+33% error).
3. **DUSt3R's confidence does not reveal when it is guessing.** Pairs where the second image added nothing get
   *higher* confidence (AUROC 0.32, the wrong direction). DUSt3R's own estimated camera motion (AUROC 0.75) and the
   agreement between the two pair orders (0.71) do detect these pairs.
4. **Pose.** DUSt3R beats SIFT + essential matrix on translation direction at every baseline; below 1 cm both fail,
   which is the physical limit.

## Repository layout

| Path | Contents |
| --- | --- |
| `paper/` | the report (LaTeX) and its figures |
| `src/` | all code; one script per experiment, settings as command-line arguments, fixed seeds |
| `outputs/` | per-pair result CSVs, summary tables and figures for each experiment (analysis never needs a model rerun) |
| `data/pairs_*.csv`, `data/phone_pairs*.csv` | the exact image pairs used |
| `REPORT.md` | full experiment log: every run, number, problem and decision, in order |
| `requirements-lock.txt` | exact package versions |

Not included: the model checkpoint, the DUSt3R code, the 7-Scenes images and depth (third-party, large), and the
phone recordings (private).

## Reproducing

1. Python 3.11 with PyTorch + CUDA:
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, then
   `pip install -r requirements-lock.txt`.
2. DUSt3R code: `git clone --recursive https://github.com/naver/mast3r third_party/mast3r`
   (used: mast3r `f5209afc300cec36239a7ac992263f36847bbba0`, dust3r submodule
   `3cc8c88c413bb9e34c41db0e0eef99c2ee010b12`; only the DUSt3R submodule is used). The compiled RoPE kernel
   (`curope`) is not needed.
3. Checkpoint `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` (Hugging Face) →
   `checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth`. With torch ≥ 2.6, loading needs
   `torch.serialization.add_safe_globals([argparse.Namespace])` (done in `src/common.py`).
4. Data: `python src/fetch_data.py rgb --scenes chess heads office fire pumpkin` (Microsoft 7-Scenes) and
   `python src/fetch_data.py depth --scenes chess heads office fire pumpkin` (DSAC* rendered depth, a 30.5 GB
   archive from heidata.uni-heidelberg.de, file 4037; only the training sequences have rendered depth).

Run scripts from the repository root, e.g. `python src/s5_figure.py --tag all_nojump --exclude_pose_jump`.
The order of experiments and the exact commands are in `REPORT.md`.
