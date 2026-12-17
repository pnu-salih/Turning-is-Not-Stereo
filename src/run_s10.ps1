# S10: S4 (DUSt3R depth + pose) and S6 (classical SIFT) on the fire + pumpkin pairs. Resumable; one status line / 30 s.
$py = 'C:/Users/xrlab/miniconda3/envs/heads/python.exe'
$env:PYTHONWARNINGS = 'ignore::FutureWarning'
& $py -u src/depth_eval.py --pairs data/pairs_sweep_fp.csv --synth data/pairs_synth_rot_fp.csv --scenes fire pumpkin --out outputs/S10/results.csv
if ($LASTEXITCODE -ne 0) { exit 1 }
& $py -u src/classical.py --pairs data/pairs_sweep_fp.csv --synth data/pairs_synth_rot_fp.csv --out outputs/S10/classical.csv
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Output "[done] $(Get-Date -Format HH:mm) S10 depth + classical complete"
