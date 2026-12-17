"""Finish the rendered-depth download with N parallel HTTP range requests, then extract (fetch_data.py depth).

The part already in data/downloads/7scenes_rendered_depth.tar.gz is kept. The rest [size, total) is split into N
pieces, each fetched by its own curl into data/downloads/parts/part_XX (resumable: rerun and each piece continues
where it stopped). When all pieces are complete they are appended to the main file in order, the size is checked,
and extraction starts.

python -I -u src/fetch_parallel.py --n 8
"""
import argparse
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
URL = 'https://heidata.uni-heidelberg.de/api/access/datafile/4037'
TOTAL = 30458267947
MAIN = os.path.join(ROOT, 'data', 'downloads', '7scenes_rendered_depth.tar.gz')
PARTS = os.path.join(ROOT, 'data', 'downloads', 'parts')

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=8)
a = ap.parse_args()
os.makedirs(PARTS, exist_ok=True)

plan_f = os.path.join(PARTS, 'plan.txt')
if os.path.exists(plan_f):  # resume with the same split
    start0 = int(open(plan_f).read().split()[0])
    n = int(open(plan_f).read().split()[1])
else:
    start0, n = os.path.getsize(MAIN), a.n
    open(plan_f, 'w').write(f'{start0} {n}')
edges = [start0 + (TOTAL - start0) * k // n for k in range(n + 1)]
pieces = [(k, edges[k], edges[k + 1] - 1) for k in range(n)]
part = lambda k: os.path.join(PARTS, f'part_{k:02d}')
have = lambda k: os.path.getsize(part(k)) if os.path.exists(part(k)) else 0
print(f'[plan] keep {start0 / 1e9:.2f} GB already on disk; fetch {(TOTAL - start0) / 1e9:.2f} GB in {n} pieces',
      flush=True)


def worker(k, lo, hi):
    need = hi - lo + 1
    for attempt in range(50):
        got = have(k)
        if got >= need:
            return
        with open(part(k), 'ab') as fh:
            # --fail: never write an HTTP error page (e.g. 503) into the piece. Without it the server's 503 pages
            # ended up inside 4 pieces on the first run (repaired with src/repair_parts.py).
            r = subprocess.run(['curl.exe', '-sS', '-f', '-L', '--retry', '5', '--retry-delay', '10',
                                '-r', f'{lo + got}-{hi}', URL], stdout=fh)
        if have(k) < need:
            print(f'[retry] piece {k}: curl exit {r.returncode}, {have(k) / 1e6:.0f}/{need / 1e6:.0f} MB', flush=True)
            time.sleep(10)


threads = [threading.Thread(target=worker, args=p, daemon=True) for p in pieces]
for t in threads:
    t.start()
t0, last = time.time(), sum(have(k) for k in range(n))
first = last
while any(t.is_alive() for t in threads):
    time.sleep(30)
    cur = sum(have(k) for k in range(n))
    speed = (cur - last) / 30
    left = (TOTAL - start0 - cur) / speed / 60 if speed > 0 else float('inf')
    print(f'[progress] {time.strftime("%H:%M")}  {(start0 + cur) / 1e9:.2f} of {TOTAL / 1e9:.1f} GB '
          f'({100 * (start0 + cur) / TOTAL:.1f}%), {speed / 1e6:.1f} MB/s over {n} connections, ~{left:.0f} min left',
          flush=True)
    last = cur

bad = [k for k, lo, hi in pieces if have(k) != hi - lo + 1]
if bad:
    sys.exit(f'pieces incomplete: {bad}; rerun this script to resume')
if os.path.getsize(MAIN) != start0:
    sys.exit(f'main file changed size ({os.path.getsize(MAIN)} != {start0}); is another download still running?')
print('[join] appending pieces to the main file', flush=True)
with open(MAIN, 'ab') as out:
    for k in range(n):
        with open(part(k), 'rb') as fh:
            while True:
                b = fh.read(64 << 20)
                if not b:
                    break
                out.write(b)
size = os.path.getsize(MAIN)
print(f'[check] {size} bytes, expected {TOTAL}: {"OK" if size == TOTAL else "MISMATCH"}', flush=True)
if size != TOTAL:
    sys.exit(1)
for k in range(n):
    os.remove(part(k))  # our own temporary pieces, now inside the main file
os.remove(plan_f)
print('[extract] running fetch_data.py depth (download is complete, so it only extracts)', flush=True)
subprocess.run([sys.executable, '-I', '-u', os.path.join(ROOT, 'src', 'fetch_data.py'), 'depth', '--scenes',
                'chess', 'heads', 'office'], check=True)
