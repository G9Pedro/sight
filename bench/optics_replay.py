"""Replay calibrated sensor perturbations against a real Sight CPU binary.

The PNG cases reproduce amplitudes from the phone audit using a published rig,
not its unavailable original frames. The JPEG cases repeat lens_truth.py's
seed, focal sequence and encoder settings. Compare packet hashes before scores.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

import reference


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packet_digest(packet):
    manifest = {str(p.relative_to(packet).as_posix()): digest(p)
                for p in sorted(packet.rglob("*")) if p.is_file()}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def png_cases(root, truth, seed=73):
    for name in ("fixed", "focus", "shift", "shear"):
        # Transform camera-space rays before rendering. Ground-truth camera poses
        # remain unchanged. Shear approximates row displacement, not full motion.
        render_rig = {}
        for i, (center, rotation) in truth.items():
            transform = np.eye(3)
            if name == "shift":
                transform[0, 2] = -15 * math.sin(2.1 * i) / reference.F
            if name == "shear":
                transform[0, 1] = -0.025
            render_rig[i] = center, rotation @ transform
        focals = None
        if name == "focus":
            focals = {i: reference.F * (1 + 0.03 * math.sin(2.1 * i)) for i in truth}
        packet = root / name
        reference.render(packet, render_rig, seed, False, focals=focals)
        yield name, seed, packet, "draft", []


def jpeg_cases(root, truth, seed=119):
    packet = root / "zoom"
    focals = {i: reference.F * (1 + 0.015 * math.sin(2.1 * i)) for i in truth}
    reference.render(packet, truth, seed, False, focals=focals)
    contract = packet / "intrinsics.json"
    fixed = json.loads(contract.read_bytes())
    contract.unlink()
    for path in sorted((packet / "frames").glob("*.png")):
        with Image.open(path) as img:
            img.save(path.with_suffix(".jpg"), quality=95, subsampling=2)
        path.unlink()
    yield "shared", seed, packet, "standard", []
    yield "separate", seed, packet, "standard", ["--frame-lenses"]
    for path in sorted((packet / "frames").glob("*.jpg")):
        data = path.read_bytes()
        focal = focals[int(path.stem)]
        app = (b"http://ns.adobe.com/xap/1.0/\0"
               b'<x xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
               + f'drone-dji:CalibratedFocalLength="{focal}"/>'.encode())
        path.write_bytes(data[:2] + b"\xff\xe1" + (len(app) + 2).to_bytes(2, "big") + app + data[2:])
    yield "metadata", seed, packet, "standard", ["--frame-lenses"]
    contract.write_text(json.dumps(fixed))
    yield "nominal", seed, packet, "standard", []
    fixed["focalSource"] = "calibratedXmp"
    contract.write_text(json.dumps(fixed))
    yield "measured", seed, packet, "standard", []


def score(exe, truth, packet, out, quality, flags):
    cmd = [exe, "auto", "--input", packet, "--out", out, "--device", "cpu",
           "--quality", quality, *flags]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    record = {"exit": proc.returncode}
    result_path = out / "result.json"
    if not result_path.exists():
        return dict(record, error=(proc.stderr or proc.stdout)[-600:])
    result = json.loads(result_path.read_bytes())
    runtime = result.get("runtime") or {}
    record.update(status=result.get("status", "ok"), reason=result.get("reason"),
                  warnings=result.get("warnings"), registered=len(result.get("cameras") or []),
                  reliability=result.get("reliability"), notes=runtime.get("notes"))
    if proc.returncode or record["status"] != "ok":
        return record
    try:
        poses, cloud = reference.read_reconstruction(out, expected_quality=quality)
        scores, align = reference.align(poses, truth, True)
        scores.update(reference.surface(align(cloud)))
    except ValueError as error:
        return dict(record, error=str(error))
    record.update(scores=scores, ply=digest(out / result["geometry"]["path"]))
    try:
        reference.check(scores)
        record["passesReference"] = True
    except ValueError as error:
        record.update(passesReference=False, failedLimits=str(error))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=lambda p: Path(p).resolve(strict=True))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="require all nine reference accuracy checks")
    parser.add_argument("--seed", type=int, help="override both texture seeds for an independent replay")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("expected a nonnegative seed")
    if args.jobs <= 0:
        parser.error("expected positive thread count")
    os.environ.update(SIGHT_THREADS=str(args.jobs), RAYON_NUM_THREADS=str(args.jobs))
    truth = reference.rig()
    binary = digest(args.exe)
    complete = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for cases, default in ((png_cases, 73), (jpeg_cases, 119)):
            for name, seed, packet, quality, flags in cases(root, truth, default if args.seed is None else args.seed):
                packet_hash = packet_digest(packet)
                result = score(args.exe, truth, packet, root / (name + "-out"), quality, flags)
                complete &= "scores" in result
                if args.check:
                    complete &= result.get("passesReference") is True
                print(json.dumps(dict(case=name, seed=seed, quality=quality, flags=flags,
                                      binary=binary, packet=packet_hash, jobs=args.jobs, **result),
                                 allow_nan=False), flush=True)
    return complete


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
