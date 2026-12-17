"""Replay historic CPU detail, measurement and CAD gates against two Sight binaries.

    python bench/replay.py ./old/sight ./new/sight --out artifacts/replay

Requires bench/requirements.txt. Use a fresh output directory per comparison.
The reference renderer runs once per scene. Both CAD runs use the old dense cloud.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import detail_replay
from optics_replay import digest, packet_digest
import reference


def write(path, record):
    with path.open("a", encoding="utf8") as stream:
        print(json.dumps(record, allow_nan=False), file=stream)


def detail(binaries, out, root, seed, scale, quality):
    name = f"{seed}-{scale}x-{quality}"
    reference.W, reference.H, reference.F = (scale * value for value in CAMERA)
    truth = reference.rig()
    passed = True
    for degraded in (False, True):
        packet = root / f"{name}-{degraded}"
        reference.render(packet, truth, seed, degraded)
        expected = packet_digest(packet)
        records = []
        for label, exe in binaries.items():
            target = root / f"{packet.name}-{label}"
            poses, cloud = reference.reconstruct(exe, packet, target, quality)
            if packet_digest(packet) != expected:
                raise ValueError(f"{label} modified the input packet")
            scores, transform = reference.align(poses, truth, True)
            scores.update(reference.surface(transform(cloud)))
            row = dict(seed=seed, size=[reference.W, reference.H], quality=quality,
                       degraded=degraded, packet=expected, sight=scores)
            records.append(row)
            write(out / f"{name}-{label}.jsonl", row)
        comparison = detail_replay.compare(*records)
        write(out / "detail.jsonl", comparison)
        print(name, "degraded" if degraded else "clean", comparison["regressions"] or "pass", flush=True)
        passed &= not comparison["regressions"]
    return passed


CAMERA = reference.W, reference.H, reference.F


def metrology(binaries, out, root):
    truth = reference.rig()
    cloud = root / "cloud"
    packet = root / "cad-input"
    reference.render(packet, truth, 73, False)
    reference.reconstruct(binaries["baseline"], packet, cloud, "standard")
    script = Path(__file__).with_name("metrology_replay.py")
    baseline = out / "baseline.json"
    for label, exe in binaries.items():
        cmd = [sys.executable, script, exe, cloud]
        if label == "candidate":
            cmd.extend(["--baseline", baseline])
        with (out / f"{label}.json").open("w", encoding="utf8") as stream:
            subprocess.run(cmd, stdout=stream, check=True, timeout=900)
    print("metrology and CAD pass", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--metrology-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    binaries = {key: getattr(args, key).resolve(strict=True) for key in ("baseline", "candidate")}
    args.out.mkdir(parents=True)
    os.environ.update(SIGHT_THREADS=str(args.jobs), RAYON_NUM_THREADS=str(args.jobs), SIGHT_DEVICE="cpu")
    write(args.out / "run.json", dict(jobs=args.jobs, metrologyOnly=args.metrology_only,
                                      binaries={k: digest(v) for k, v in binaries.items()}))
    passed = True
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        metrology(binaries, args.out, root)
        if not args.metrology_only:
            for fixture in [(589, 1, "standard"), (73, 1, "ultra"), (73, 2, "ultra")]:
                passed &= detail(binaries, args.out, root, *fixture)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
