"""Repair download pieces that got HTTP error pages (503) written into them by fetch_parallel.py.

curl without --fail writes the 503 page body to the output; with --retry it retries the same range in the same
process, so a bad piece = [error pages][real data ending exactly at the piece end]. For each bad piece:
  1. J = end of the last error page in the file; extra = file size - expected size.
  2. The real data file[J:] is archive[lo + J - extra : hi + 1]. Check this on 3 probe ranges (fresh downloads
     with --fail) before changing anything.
  3. Download the missing head archive[lo : lo + J - extra] with --fail, write head + file[J:] to a new file,
     check its size, and replace the piece.

python -I -u src/repair_parts.py
"""
import os
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
URL = 'https://heidata.uni-heidelberg.de/api/access/datafile/4037'
TOTAL = 30458267947
PARTS = os.path.join(ROOT, 'data', 'downloads', 'parts')
s0, n = map(int, open(os.path.join(PARTS, 'plan.txt')).read().split())
edges = [s0 + (TOTAL - s0) * k // n for k in range(n + 1)]


def fetch(a, b):
    """Archive bytes [a, b] inclusive, failing on HTTP errors; retried."""
    for attempt in range(20):
        r = subprocess.run(['curl.exe', '-sS', '-f', '-L', '-r', f'{a}-{b}', URL], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == b - a + 1:
            return r.stdout
        time.sleep(5)
    sys.exit(f'could not fetch {a}-{b}')


def last_junk_end(path, scan=10 << 20):
    head = open(path, 'rb').read(scan)
    end, i = 0, 0
    while True:
        s = head.find(b'<!DOCTYPE', i)
        if s < 0:
            return end
        t = head.find(b'</html>', s)
        end = t + len(b'</html>')
        while head[end:end + 1] in (b'\n', b'\r'):
            end += 1
        i = end


for k in range(n):
    lo, hi = edges[k], edges[k + 1] - 1
    need = hi - lo + 1
    p = os.path.join(PARTS, f'part_{k:02d}')
    have = os.path.getsize(p)
    J = last_junk_end(p)
    if have == need and J == 0:
        print(f'[ok] piece {k}: size right, no error pages', flush=True)
        continue
    extra = have - need
    a0 = lo + J - extra  # archive offset of file byte J
    print(f'[fix] piece {k}: {have - need:+d} bytes, error pages in the first {J} bytes; real data starts at '
          f'archive offset {a0} (piece start {lo})', flush=True)
    if extra < 0 or a0 < lo:
        sys.exit(f'piece {k}: unexpected layout (extra {extra}, J {J}); not touching it')
    with open(p, 'rb') as fh:
        for off in (J + 1000, J + (have - J) // 2, have - 5000):  # probes: file offset -> archive offset
            fh.seek(off)
            mine = fh.read(4096)
            ref = fetch(a0 + off - J, a0 + off - J + len(mine) - 1)
            if mine != ref:
                sys.exit(f'piece {k}: probe at file offset {off} does not match the server; not touching it')
    print(f'      3 probes match the server', flush=True)
    headb = fetch(lo, a0 - 1) if a0 > lo else b''
    tmp = p + '.fixed'
    with open(p, 'rb') as src, open(tmp, 'wb') as out:
        out.write(headb)
        src.seek(J)
        while True:
            b = src.read(64 << 20)
            if not b:
                break
            out.write(b)
    if os.path.getsize(tmp) != need:
        sys.exit(f'piece {k}: repaired size {os.path.getsize(tmp)} != {need}')
    os.replace(tmp, p)
    print(f'      repaired: {need} bytes', flush=True)
print('[done] all pieces have the right size; rerun fetch_parallel.py to join and extract', flush=True)
