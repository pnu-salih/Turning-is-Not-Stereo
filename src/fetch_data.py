"""Download + extract 7-Scenes data with visible progress (curl's own progress bar). Resumable: rerun the
same command after an interruption and curl continues the partial file (-C -); extraction skips what exists.

  python -u src/fetch_data.py rgb   --scenes chess heads office
  python -u src/fetch_data.py depth --scenes chess heads office

rgb:   Microsoft zip per scene -> data/7scenes/<scene>/seq-XX/ (frame-XXXXXX.color.png / depth.png / pose.txt)
depth: DSAC* rendered depth (30.5 GB tar.gz, kept in data/downloads/) -> data/7scenes_rendered_depth/7scenes_<scene>/
"""
import argparse
import os
import subprocess
import sys
import tarfile
import time
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
MS_URL = 'http://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/{}.zip'
DEPTH_URL = 'https://heidata.uni-heidelberg.de/api/access/datafile/4037'
DEPTH_SIZE = 30458267947


def curl(url, out, expected=None):
    if expected and os.path.exists(out) and os.path.getsize(out) == expected:
        print(f'[skip] {out} already complete')
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(20):
        print(f'[download] {url} -> {out} (attempt {attempt + 1})', flush=True)
        # curl's own meter redraws with \r, which the app's terminal panel shows as one new line per second.
        # Run curl silently and print our own one-line status every `every` seconds instead.
        p = subprocess.Popen(['curl.exe', '-sS', '-L', '-C', '-', '--retry', '5', '--retry-delay', '10',
                              '-o', out, url])
        every, last_size, last_t = 30, (os.path.getsize(out) if os.path.exists(out) else 0), time.time()
        while p.poll() is None:
            time.sleep(1)
            if time.time() - last_t >= every:
                size = os.path.getsize(out) if os.path.exists(out) else 0
                speed = (size - last_size) / (time.time() - last_t)
                msg = f'[progress] {time.strftime("%H:%M")}  {size / 1e9:.2f} GB'
                if expected:
                    left = (expected - size) / speed / 60 if speed > 0 else float('inf')
                    msg += f' of {expected / 1e9:.1f} GB ({100 * size / expected:.1f}%), {speed / 1e6:.1f} MB/s, ' \
                           f'~{left:.0f} min left'
                print(msg, flush=True)
                last_size, last_t = size, time.time()
        r = p
        if r.returncode == 0 and (expected is None or os.path.getsize(out) == expected):
            return
        print(f'[retry] curl exit {r.returncode}, size {os.path.getsize(out) if os.path.exists(out) else 0}', flush=True)
        time.sleep(15)
    sys.exit(f'download failed: {url}')


def safe_extract_zip(zpath, dest):
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            t = os.path.normpath(os.path.join(dest, n))
            if not t.startswith(os.path.normpath(dest)):
                sys.exit(f'unsafe path in {zpath}: {n}')
        for n in z.namelist():
            if os.path.basename(n).lower() == 'thumbs.db':  # Windows thumbnail junk; heads seq-01 has a bad CRC
                continue
            try:
                z.extract(n, dest)
            except zipfile.BadZipFile as e:
                print(f'[warn] {zpath}: {e}', flush=True)


def size_of(url):
    out = subprocess.run(['curl.exe', '-sIL', url], capture_output=True, text=True).stdout
    sizes = [int(l.split(':')[1]) for l in out.splitlines() if l.lower().startswith('content-length')]
    return sizes[-1] if sizes else None


def rgb(scenes):
    base = os.path.join(ROOT, 'data', '7scenes')
    for s in scenes:
        zp = os.path.join(base, f'{s}.zip')
        curl(MS_URL.format(s), zp, expected=size_of(MS_URL.format(s)))
        with zipfile.ZipFile(zp) as z:
            inner = sorted(n for n in z.namelist() if n.endswith('.zip'))
        for n in inner:
            seq = os.path.splitext(os.path.basename(n))[0]
            seq_dir = os.path.join(base, s, seq)
            if os.path.isdir(seq_dir) and len(os.listdir(seq_dir)) >= 3:
                print(f'[skip] {s}/{seq} extracted')
                continue
            if not os.path.exists(os.path.join(base, n)):
                print(f'[extract] {s}.zip -> {n}', flush=True)
                with zipfile.ZipFile(zp) as z:
                    z.extract(n, base)
            print(f'[extract] {n} -> {s}/{seq}/', flush=True)
            safe_extract_zip(os.path.join(base, n), os.path.join(base, s))
            print(f'[done] {s}/{seq}: {len(os.listdir(seq_dir))} files', flush=True)


def depth(scenes, partial=False):
    """partial=True: do not download; extract what the (still growing) archive holds so far, skipping files that
    already exist, and stop cleanly at the current end of the file."""
    tp = os.path.join(ROOT, 'data', 'downloads', '7scenes_rendered_depth.tar.gz')
    if not partial:
        curl(DEPTH_URL, tp, expected=DEPTH_SIZE)
    dest = os.path.join(ROOT, 'data', '7scenes_rendered_depth')
    keep = tuple(f'7scenes_{s}/' for s in scenes)
    n = skipped = 0
    t0 = time.time()
    try:
        with tarfile.open(tp, 'r|gz') as tf:
            for m in tf:
                if not m.name.startswith(keep):
                    continue
                out = os.path.join(dest, m.name)
                if m.isfile() and os.path.exists(out) and os.path.getsize(out) == m.size:
                    skipped += 1
                    continue
                tf.extract(m, dest, filter='data')
                n += 1
                if n % 500 == 0:
                    print(f'[extract] {n} files (+{skipped} already there), now in {os.path.dirname(m.name)}, '
                          f'{time.time() - t0:.0f}s', flush=True)
    except (EOFError, tarfile.ReadError, OSError) as e:
        if not partial:
            raise
        print(f'[partial] reached the end of the downloaded part ({type(e).__name__}); the last file may be cut',
              flush=True)
    print(f'[done] extracted {n} files, {skipped} already there, for {scenes}', flush=True)
    if not partial:  # marker read by after_download.py
        with open(os.path.join(dest, 'EXTRACTED_OK.txt'), 'w') as f:
            f.write(f'{time.strftime("%Y-%m-%d %H:%M")} {scenes} {n + skipped} files\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['rgb', 'depth'])
    ap.add_argument('--scenes', nargs='+', default=['chess', 'heads', 'office'])
    ap.add_argument('--partial', action='store_true', help='depth only: extract from the partial download now')
    a = ap.parse_args()
    rgb(a.scenes) if a.what == 'rgb' else depth(a.scenes, a.partial)
