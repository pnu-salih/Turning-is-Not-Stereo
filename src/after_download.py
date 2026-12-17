"""Wait until the rendered-depth archive is fully downloaded and extracted, then run S4 on all scenes (resumes:
pairs already in the results CSV are skipped) and redraw the S5 figure.

"Extracted" = the archive has its full size and fetch_data.py wrote data/7scenes_rendered_depth/EXTRACTED_OK.txt.
python -u src/after_download.py
"""
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
TAR = os.path.join(ROOT, 'data', 'downloads', '7scenes_rendered_depth.tar.gz')
SIZE = 30458267947
PY = sys.executable
MARKER = os.path.join(ROOT, 'data', '7scenes_rendered_depth', 'EXTRACTED_OK.txt')  # written by fetch_data.py
stable, last_n, since, last_print = 300, -1, time.time(), 0

while True:
    size = os.path.getsize(TAR) if os.path.exists(TAR) else 0
    n = len(glob.glob(os.path.join(ROOT, 'data', '7scenes_rendered_depth', '7scenes_*', '*', 'depth', '*.tiff')))
    if n != last_n:
        last_n, since = n, time.time()
    if size == SIZE and os.path.exists(MARKER):
        break
    if time.time() - last_print >= 600:
        print(f'[wait] {time.strftime("%H:%M")}  archive {size / 1e9:.1f}/{SIZE / 1e9:.1f} GB, {n} depth files '
              f'extracted; S4 starts when both are complete', flush=True)
        last_print = time.time()
    time.sleep(20)

print(f'[go] {time.strftime("%H:%M")} depth ready ({last_n} files). Running S4 on all scenes (~20 min GPU).', flush=True)
for cmd in ([PY, '-u', 'src/depth_eval.py', '--out', 'outputs/S4/results.csv'],
            [PY, 'src/s5_figure.py', '--tag', 'all'],
            [PY, 'src/s5_figure.py', '--tag', 'all_nojump', '--exclude_pose_jump']):
    print('[run]', ' '.join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        sys.exit(f'failed: {cmd}')
print(f'[done] {time.strftime("%H:%M")} S4 complete, figures in outputs/S5/', flush=True)
