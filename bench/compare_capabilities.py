"""Regression probes for video inputs. FFmpeg builds fixtures and runs the old CLI only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

CASES = {
    "idr.mp4": ["-c:v", "libx264", "-g", "1"],
    "fragmented.mp4": ["-c:v", "libx264", "-g", "3", "-bf", "0", "-movflags",
                       "+frag_keyframe+empty_moov+default_base_moof"],
    "long-gop.mov": ["-c:v", "libx264", "-g", "60", "-bf", "2", "-sc_threshold", "0"],
    "hevc.mp4": ["-c:v", "libx265", "-x265-params", "pools=none:frame-threads=1:log-level=error"],
    "mpeg4.mp4": ["-c:v", "mpeg4"],
    "avc10.mp4": ["-c:v", "libx264", "-pix_fmt", "yuv420p10le"],
}


def grab(binary, source, out, native):
    env = dict(os.environ)
    if native:
        env["PATH"] = str(out / "empty")
    cmd = [binary, "grab", source, "--at", "0.25,0.5,0.75", "--out", out]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=90, env=env)
    if p.returncode:
        return {"error": (p.stderr or p.stdout)[-450:].strip()}, []
    frames = json.loads((out / "inputs.json").read_bytes())["frames"]
    images = []
    for entry in frames:
        with Image.open(out / entry["file"]) as im:
            images.append(np.asarray(im.convert("RGB"), dtype=np.int16))
    return {"times": [x["timestampS"] for x in frames]}, images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    bins = [b.resolve(strict=True) for b in (args.baseline, args.candidate)]
    print(json.dumps({"hashes": [hashlib.sha256(b.read_bytes()).hexdigest() for b in bins]}))
    passed = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, options in CASES.items():
            video = root / name
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=160x96:rate=12", "-t", "1", *options,
                            "-threads", "1", video], check=True, timeout=90)
            old, a = grab(bins[0], video, root / (name + ".old"), False)
            new, b = grab(bins[1], video, root / (name + ".new"), True)
            error = [float(np.abs(x - y).mean()) for x, y in zip(a, b) if x.shape == y.shape]
            ok = (len(a) == len(b) == len(error) == 3 and old["times"] == new["times"]
                  and max(error) < 5)
            print(json.dumps(dict(case=name, old=old, new=new, mae=error, passed=ok)), flush=True)
            passed &= ok
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
