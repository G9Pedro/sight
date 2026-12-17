"""Independent zoom stress test. Vary the physical projection before rendering."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
import reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=lambda s: Path(s).resolve(strict=True))
    parser.add_argument("--seed", type=int, default=119)
    parser.add_argument("--fraction", type=float, default=0.015)
    parser.add_argument("--quality", default="standard")
    args = parser.parse_args()
    if not 0 < args.fraction < 0.25:
        parser.error("expected focal variation between zero and 25 percent")
    truth = reference.rig()
    focals = {i: reference.F * (1 + args.fraction * math.sin(2.1*i)) for i in truth}
    print(json.dumps(dict(seed=args.seed, focalPx=focals)), flush=True)
    measurements = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        packet = root / "input"
        reference.render(packet, truth, args.seed, False, focals=focals)
        contract = packet / "intrinsics.json"
        fixed = json.loads(contract.read_bytes())
        # Compare two fixed calibrations on identical tagged JPEGs. Without
        # this lock, automatic drift selection can use the measured series
        # even in the nominal arm. optics_replay.py tests that selection.
        fixed["fixed"] = True
        contract.unlink()
        for path in sorted((packet / "frames").glob("*.png")):
            with Image.open(path) as im:
                im.save(path.with_suffix(".jpg"), quality=95, subsampling=2)
            path.unlink()
        for mode in ("shared", "separate", "metadata", "nominal", "measured"):
            if mode == "metadata":
                # Only the APP1 segment changes. The entropy-coded scans stay identical.
                for path in sorted((packet / "frames").glob("*.jpg")):
                    original = path.read_bytes()
                    f = focals[int(path.stem)]
                    app = (b"http://ns.adobe.com/xap/1.0/\0" +
                           f'<x xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" drone-dji:CalibratedFocalLength="{f}"/>'.encode())
                    path.write_bytes(original[:2] + b"\xff\xe1" + (len(app)+2).to_bytes(2, "big") + app + original[2:])
            if mode in ("nominal", "measured"):
                if mode == "measured":
                    fixed["focalSource"] = "calibratedXmp"
                contract.write_text(json.dumps(fixed))
            out = root / mode
            cmd = [args.exe, "auto", "--input", packet, "--out", out,
                   "--device", "cpu", "--quality", args.quality]
            if mode in ("separate", "metadata"):
                cmd.append("--frame-lenses")
            subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True, timeout=900)
            result = json.loads((out / "result.json").read_bytes())
            if mode in ("nominal", "measured"):
                diagnostics = result["runtime"]["captureDiagnostics"]
                if diagnostics["opticalDriftAdjusted"] or not diagnostics["fixedIntrinsicsAssumed"]:
                    raise ValueError(f"{mode} did not keep the calibration locked")
                lenses = {int(v["id"]): v["lens"] for v in diagnostics["views"]}
                for i in truth:
                    expected = focals[i] if mode == "measured" else fixed["focal"]
                    fx, fy = lenses[i]["focalPx"]
                    if not (math.isclose(fx, expected) and math.isclose(fy, expected)):
                        raise ValueError(f"{mode} used the wrong focal length for frame {i}")
            poses, cloud = reference.read_reconstruction(out, expected_quality=args.quality)
            score, align = reference.align(poses, truth, True)
            score.update(reference.surface(align(cloud)))
            measurements[mode] = score
            print(json.dumps(dict(mode=mode, scores=score, notes=result["runtime"]["notes"]),
                             allow_nan=False), flush=True)

    measured = measurements["measured"]
    reference.check(measured)
    for metric in ("centerRmseMm", "p90Mm", "stepErrorMm"):
        if not measured[metric] < measurements["nominal"][metric]:
            raise ValueError(f"Measured focal lengths failed to improve {metric}")


if __name__ == "__main__":
    main()
