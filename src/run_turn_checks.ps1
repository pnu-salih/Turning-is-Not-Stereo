# Extra checks on turning: (1) black-free synthetic turns with two controls, (2) real near-pure turns.
$py = 'C:/Users/xrlab/miniconda3/envs/heads/python.exe'
& $py -W ignore -u src/synth_clean.py --control --out outputs/check_clean_synth/results_control.csv
if ($LASTEXITCODE -ne 0) { exit 1 }
& $py -W ignore -u src/depth_eval.py --pairs data/pairs_real_turns.csv --skip_synth --out outputs/check_real_turns/results.csv
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Output "[done] $(Get-Date -Format HH:mm) both turn checks finished"
