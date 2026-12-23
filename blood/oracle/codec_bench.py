"""Alternates the Rust and Blood codec benchmarks and reports the best wall and CPU time.

    codec_bench.py RUST BLOOD MEDIA [--runs N] [--threads N] [--only SUBSTR]

CPU time is that of the whole process divided by its iterations. `diff` marks outputs that differ.
"""
import argparse
import os
import resource
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("rust")
p.add_argument("blood")
p.add_argument("media")
p.add_argument("--runs", type=int, default=5)
p.add_argument("--threads", type=int, default=1)
p.add_argument("--only", default="")
a = p.parse_args()

CASES = [(f"{k}-{s}.jpg", "img") for k in ("base", "prog") for s in ("1mp", "3mp", "12mp")]
CASES += [("full444-3mp.jpg", "img"), ("rst-3mp.jpg", "img"), ("gray-3mp.jpg", "img"),
          ("base-3mp.jpg", "luma")]
CASES += [(f"rgb-{s}.png", "img") for s in ("1mp", "3mp", "12mp")]
CASES += [("rgba-3mp.png", "img"), ("rgb-3mp.png", "luma"),
          ("rgb-3mp.png", "pngenc"), ("base-3mp.jpg", "jpgenc")]
CASES += [(f"{c}-{h}p.mp4", "video") for c in ("avc", "hevc", "mpeg4") for h in (720, 1080)]

env = dict(os.environ, SIGHT_THREADS=str(a.threads), BLOOD_THREADS=str(a.threads))


def run(binary, mode, path, iters):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    res = subprocess.run([binary, mode, path, str(iters)], env=env, capture_output=True, text=True)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    words = res.stdout.split()
    if res.returncode != 0 or len(words) != 2:
        sys.exit(f"{binary} {mode} {path}: {res.stdout}{res.stderr}")
    return float(words[0]), cpu * 1000 / iters, words[1]


print(f"threads={a.threads} runs={a.runs}")
print(f"{'case':24}{'rust wall':>10}{'blood wall':>11}{'ratio':>7}{'rust cpu':>10}{'blood cpu':>10}")
for name, mode in CASES:
    label = f"{name} {mode}"
    if a.only not in label:
        continue
    path = os.path.join(a.media, name)
    iters = 2 if mode == "video" else (4 if "12mp" in name else 10)
    best = {a.rust: [1e30, 1e30, None], a.blood: [1e30, 1e30, None]}
    for r in range(a.runs):
        order = (a.rust, a.blood) if r % 2 == 0 else (a.blood, a.rust)
        for binary in order:
            wall, cpu, digest = run(binary, mode, path, iters)
            b = best[binary]
            b[0], b[1], b[2] = min(b[0], wall), min(b[1], cpu), digest
    r, b = best[a.rust], best[a.blood]
    flag = "" if r[2] == b[2] else "  diff"
    print(f"{label:24}{r[0]:10.2f}{b[0]:11.2f}{b[0] / r[0]:7.2f}{r[1]:10.2f}{b[1]:10.2f}{flag}", flush=True)
