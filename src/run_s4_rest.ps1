# S4 on all sequences with depth (resumes), then the top-up pairs, then the S5 figures. One status line / 30 s.
$py = 'C:/Users/xrlab/miniconda3/envs/heads/python.exe'
$env:PYTHONWARNINGS = 'ignore::FutureWarning'
& $py -u src/depth_eval.py --out outputs/S4/results.csv
if ($LASTEXITCODE -ne 0) { exit 1 }
& $py -u src/depth_eval.py --pairs data/pairs_sweep_topup.csv --synth data/pairs_synth_rot_topup.csv --out outputs/S4/results.csv
if ($LASTEXITCODE -ne 0) { exit 1 }
& $py -u src/s5_figure.py --tag all
& $py -u src/s5_figure.py --tag all_nojump --exclude_pose_jump
Write-Output "[done] $(Get-Date -Format HH:mm) S4 + top-up complete, S5 figures redrawn"
