"""Time video through meshing and CAD. This workload has no independent geometry truth."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct
import tempfile

import paired


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(out, native, elapsed):
    result = json.loads((out / "result.json").read_bytes())
    runtime = result["runtime"]
    if runtime.get("denseQuality") != "draft":
        raise ValueError("Video trial did not run at draft quality")
    mesh, cad = result["mesh"], result["cad"]
    glb = (out / mesh["path"]).read_bytes()
    if struct.unpack_from("<4sII", glb) != (b"glTF", 2, len(glb)) or mesh["triangles"] <= 0:
        raise ValueError("invalid GLB")
    step = (out / cad["step"]).read_bytes().strip()
    if not step.startswith(b"ISO-10303-21;") or not step.endswith(b"END-ISO-10303-21;"):
        raise ValueError("invalid STEP envelope")
    return dict(native=native, seconds=elapsed, stages=runtime["stageSeconds"],
                frames=runtime["frames"], registered=runtime["registered"],
                points=runtime["geometryPoints"], geometrySource=runtime["geometrySource"],
                triangles=mesh["triangles"], primitives=sum(cad["counts"].values()),
                units=cad["units"], cloud=digest(out / result["geometry"]["path"]))


def main():
    parser = argparse.ArgumentParser()
    for name in ("baseline", "candidate", "video"):
        parser.add_argument(name, type=lambda p: Path(p).resolve(strict=True))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=2)
    args = parser.parse_args()
    if min(args.jobs, args.blocks) < 1:
        parser.error("positive jobs and blocks required")
    binaries = [args.baseline, args.candidate]
    print(json.dumps(dict(hashes=list(map(digest, binaries)), video=digest(args.video),
                          threads=args.jobs)), flush=True)
    samples = [[], []]
    with tempfile.TemporaryDirectory() as root:
        driver = paired.build(Path(root))
        options = ["--video", args.video, "--start", "1", "--end", "4", "--video-height", "240",
                   "--max-frames", "8", "--quality", "draft", "--mesh", "--cad"]
        runs = paired.trials(driver, binaries, Path(root) / "runs", args.jobs, args.blocks, options)
        for _, side, out, elapsed in runs:
            trial = measure(out, bool(side), elapsed)
            print(json.dumps(trial), flush=True)
            samples[side].append(trial)
    times = [[s["seconds"] for s in group] for group in samples]
    old, new = map(statistics.median, times)
    wins = sum(a > b for a, b in zip(*times))
    stable = all(len({s["cloud"] for s in group}) == 1 for group in samples)
    complete = all(s["frames"] == s["registered"] == 8 and s["primitives"] > 0
                   and s["geometrySource"] == "stereo" for group in samples for s in group)
    print(json.dumps(dict(median=[old, new], ratio=new/old, wins=wins, pairs=len(times[0]),
                          stable=stable, complete=complete, accuracy="unknown")), flush=True)
    return stable and complete and new < old and wins > len(times[0]) / 2


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
