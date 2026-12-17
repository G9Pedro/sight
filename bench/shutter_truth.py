"""Simulate row exposure in a known 3D scene, then run the real video CLI twice."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation
import reference


def words(*values):
    return struct.pack(f">{len(values)}I", *values)


def atom(tag, *parts):
    body = b"".join(parts)
    return words(8 + len(body)) + tag + body


def add_gyro(video, omega):
    # The fixture uses an ordinary non-faststart MP4, with moov last.
    raw = video.read_bytes()
    start = 0
    while raw[start+4:start+8] != b"moov":
        size = int.from_bytes(raw[start:start+4], "big")
        if size < 8:
            raise ValueError("unexpected test encoder layout")
        start += size
    if start + int.from_bytes(raw[start:start+4], "big") != len(raw):
        raise ValueError("expected a trailing movie box")
    # Two seconds at 120 Hz, 12 frames at 6 Hz. Constant camera-frame angular rate.
    packet = (b"SIUNc\x05\x00\x01rad/s\0\0\0" + b"GYROf\x0c\x00\xf0"
              + struct.pack(">fff", *omega)*240)
    offset = start + 8
    table = atom(b"stbl", atom(b"stsd", words(0, 1), atom(b"gpmd", words(0, 1))),
                 atom(b"stts", words(0, 1, 1, 240)), atom(b"stsc", words(0, 1, 1, 1, 1)),
                 atom(b"stsz", words(0, len(packet), 1)), atom(b"stco", words(0, 1, offset)))
    media = atom(b"mdia", atom(b"mdhd", words(0, 0, 0, 120, 240, 0)),
                 atom(b"hdlr", words(0, 0), b"meta", words(0, 0, 0), b"Gyro\0"),
                 atom(b"minf", atom(b"nmhd", words(0)), table))
    track = atom(b"trak", atom(b"tkhd", words(3, 0, 0, 2, 0, 2000) + bytes(60)), media)
    video.write_bytes(raw[:start] + atom(b"mdat", packet) + atom(b"moov", raw[start+8:], track))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=lambda p: Path(p).resolve(strict=True))
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    truth = reference.rig()
    # Pan across the panels to avoid the CLI's near-duplicate frame filter.
    truth = {i: (c, r @ Rotation.from_rotvec([0, 0.015*(i-5.5), 0]).as_matrix())
             for i, (c, r) in truth.items()}
    omega = np.array([0.75, -1.25, 0.5])
    readout = 0.024
    dt = np.linspace(-0.5, 0.5, reference.H) * readout
    rotations = Rotation.from_rotvec(dt[:, None] * omega).as_matrix()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference.render(root, truth, args.seed, False, row_rotations=rotations)
        video = root / "sweep.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-framerate", "6", "-i",
                        root / "frames" / "%02d.png", "-pix_fmt", "yuv420p", "-c:v",
                        "libx264", "-threads", "1", "-crf", "12", "-g", "1", video], check=True)
        add_gyro(video, omega)
        k = root / "intrinsics.json"
        contract = json.loads(k.read_bytes())
        scores = []
        for corrected in (False, True):
            if corrected:
                contract["rollingShutter"] = {"readoutS": readout, "gyroTimeOffsetS": 0,
                    "gyroToCamera": [1, 0, 0, 0, 1, 0, 0, 0, 1]}
                k.write_text(json.dumps(contract))
            out = root / str(corrected)
            cmd = [args.exe, "auto", "--video", video, "--out", out, "--quality", "standard",
                   "--device", "cpu", "--intrinsics", k, "--requests", root / "inputs.json",
                   "--max-frames", "12"]
            env = dict(os.environ, SIGHT_THREADS=str(args.jobs), PATH=str(root / "no-tools"))
            run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, timeout=900)
            if run.returncode:
                raise RuntimeError(run.stdout.decode(errors="replace"))
            result = json.loads((out / "result.json").read_bytes())
            if result["runtime"]["frames"] != len(truth):
                raise ValueError(result["warnings"])
            poses, cloud = reference.read_reconstruction(
                out, lambda s: int(s.split("-")[-1])-1, expected_quality="standard")
            score, align = reference.align(poses, truth, True)
            score.update(reference.surface(align(cloud)))
            print(json.dumps(dict(corrected=corrected, scores=score, warnings=result["warnings"]),
                             allow_nan=False), flush=True)
            scores.append(score)
        check_improvement(*scores)


def check_improvement(before, after):
    reference.check(after)
    for score in (before, after):
        if score["registered"] != 12 or score["scored"] != 8:
            raise ValueError("Shutter comparison requires the full rig and all held-out poses")
    for metric in ("centerRmseMm", "stepErrorMm", "p90Mm"):
        if not after[metric] < before[metric]:
            raise ValueError(f"Calibrated correction failed to improve {metric}")


if __name__ == "__main__":
    main()
