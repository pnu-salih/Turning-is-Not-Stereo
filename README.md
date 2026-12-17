# Turning Your Head Is Not Stereo

Master's course project (Deep Learning for Computer Vision): how much of DUSt3R's 3D output comes from the
second image, how this depends on how far the camera moved (baseline), and whether DUSt3R knows when it is
only guessing. Inference and analysis only, no training.

**Start here:** [`REPORT.md`](REPORT.md). Its first line ("NEXT: …") says what to do next; below it are a summary
and one section per session (S1–S9 plus extra checks) with every number, figure path, problem and decision.

## Main results (frozen 2026-12-05, 7-Scenes chess/heads/office)

| Camera moved | pure turn (synthetic) | < 1 cm | 1–3 cm | 3–10 cm | 10–30 cm | > 30 cm |
| --- | --- | --- | --- | --- | --- | --- |
| depth error removed by the 2nd photo | 2% | 2% | 5% | 10% | 21% | 28% |

- Turning gives almost no stereo; the benefit grows with sideways movement.
- DUSt3R's confidence does not reveal when the second view added nothing (AUROC 0.36, the wrong direction);
  its own estimated camera motion (0.76) and pair-order agreement (0.67) do.
- Extra checks (2026-12-06): a big turn may add a little context, but it is not proven on real photos.

Tables: `outputs/S9/results_tables.md`. Figures: `outputs/S9/fig1–3`, `outputs/check_real_turns/turns.png`.
Plain-language explainer page: `outputs/explainer/index.html` (open it in a browser; images are next to it).

## What is in the repository

| Path | Contents |
| --- | --- |
| `src/` | all code (one script per session; settings as CLI arguments, fixed seeds) |
| `outputs/<session>/` | per-pair CSVs, summary tables and figures; analysis never needs a model rerun |
| `data/pairs_*.csv` | the exact pair lists used (sweep, top-up, synthetic, real turns) |
| `requirements-lock.txt` | exact package versions of the conda env `heads` |

Not in the repository (too large or third-party): model checkpoint, the cloned MASt3R/DUSt3R code, the
7-Scenes images and the rendered depth.

## Rebuild the local data (on a new machine)

1. Conda env: Python 3.11, `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`,
   then `pip install -r requirements-lock.txt`.
2. Code: `git clone --recursive https://github.com/naver/mast3r third_party/mast3r`
   (used: mast3r `f5209afc300cec36239a7ac992263f36847bbba0`, dust3r submodule `3cc8c88c413bb9e34c41db0e0eef99c2ee010b12`).
   Skip the compiled RoPE kernel (`curope`); the PyTorch fallback is used.
3. Checkpoint: `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` (Hugging Face) →
   `checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth`. With torch ≥ 2.6 loading needs
   `torch.serialization.add_safe_globals([argparse.Namespace])` (done in `src/common.py`).
4. Data: `python src/fetch_data.py rgb --scenes chess heads office` (Microsoft 7-Scenes) and
   `python -I src/fetch_parallel.py --n 8` (DSAC* rendered depth, 30.5 GB, from heidata.uni-heidelberg.de file 4037;
   only the TRAIN sequences have rendered depth).

Run scripts from the repository root, e.g. `python src/s5_figure.py --tag all_nojump --exclude_pose_jump`.
