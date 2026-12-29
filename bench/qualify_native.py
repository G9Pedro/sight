"""Run every comparison, keeping failures and fingerprints in a new directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    binaries = [args.baseline, args.candidate]
    jobs = str(args.jobs)
    pair_options = ["--jobs", jobs, "--blocks", str(args.blocks)]
    probes = [
        ("compare_native", [*binaries, *pair_options]),
        ("compare_video", [*binaries, args.video, *pair_options]),
        ("compare_capabilities", binaries),
        ("lens_truth", [args.candidate]),
        ("shutter_truth", [args.candidate, "--jobs", jobs]),
    ]
    files = [*binaries, args.video, HERE / "reference.py", HERE / "paired.rs", HERE / "paired.py", HERE / "qualify_native.py",
             HERE / "driver/Cargo.toml", HERE / "driver/Cargo.lock",
             *(HERE / (name + ".py") for name, _ in probes)]
    hashes = {str(p): fingerprint(p) for p in files}
    if hashes[str(args.baseline)] == hashes[str(args.candidate)]:
        raise ValueError("Expected two different executable builds")
    manifest = {
        "host": platform.platform(), "jobs": args.jobs, "blocks": args.blocks,
        "sha256": hashes, "probes": {}, "complete": False,
        "limits": "Uncalibrated real video has no dimensional ground truth. "
                  "Passing these probes alone cannot establish full format coverage.",
    }
    report = root / "manifest.json"

    def save():
        report.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")

    save()
    env = dict(os.environ, SIGHT_THREADS=jobs, RAYON_NUM_THREADS=jobs,
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name, options in probes:
        cmd = [sys.executable, str(HERE / (name + ".py")), *map(str, options)]
        with (root / (name + ".jsonl")).open("wb") as out, (root / (name + ".log")).open("wb") as err:
            code = subprocess.run(cmd, stdout=out, stderr=err, env=env).returncode
        manifest["probes"][name] = {"command": cmd, "exit": code}
        save()
        print(name, "passed" if code == 0 else f"failed ({code})", flush=True)
    manifest["changed"] = [str(p) for p in files if fingerprint(p) != hashes[str(p)]]
    manifest["complete"] = True
    manifest["probesPassed"] = (not manifest["changed"]
                                and all(p["exit"] == 0 for p in manifest["probes"].values()))
    save()
    return manifest["probesPassed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "video"):
        parser.add_argument(name, type=lambda s: Path(s).resolve(strict=True))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=2)
    options = parser.parse_args()
    if min(options.jobs, options.blocks) < 1:
        parser.error("jobs and blocks must be positive")
    raise SystemExit(0 if run(options) else 1)
