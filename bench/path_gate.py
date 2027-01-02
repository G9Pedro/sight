"""Check that `sight auto` blocks a folded camera path in a periodic tunnel.

Renders a drive through a lined tunnel whose joints and lights repeat every
two rings, solves it, and compares the reliability verdict with the truth.
A path that runs backward against the drive must be blocked. A path that
follows the drive must not be.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage

RADIUS, PITCH, FLOOR = 1.829, 1.524, 1.209
WIDTH, HEIGHT, FOCAL = 960, 540, 560.0
RING = 160  # texels per ring, so that rings are identical
TEXEL = PITCH / RING
AROUND = int(round(2 * math.pi * RADIUS / TEXEL))
CIRCUMFERENCE = 2 * math.pi * RADIUS


def cover(distance):
    return np.clip(0.5 - distance / TEXEL, 0, 1)


def noise(rng, shape, cell):
    grid = rng.standard_normal((shape[0] // cell + 3, shape[1] // cell + 3))
    field = ndimage.zoom(grid, cell, order=3, grid_mode=True, mode="grid-wrap")[:shape[0], :shape[1]]
    return field / field.std()


def lining(length, unique, rng):
    """Radiance of the wall, indexed [along, around]."""
    rows = 2 * RING * math.ceil(length / (2 * PITCH))
    index = np.arange(rows)[:, None]
    along = (index + 0.5) * TEXEL
    around = np.arange(AROUND)[None, :] * CIRCUMFERENCE / AROUND
    segment = CIRCUMFERENCE / 6
    u = (index % RING + 0.5) * TEXEL
    v = (around + (index // RING % 2) * segment / 2) % segment  # staggered joints
    albedo = np.full((rows, AROUND), 0.55)
    joint = np.minimum(np.minimum(u, PITCH - u), np.minimum(v, segment - v))
    albedo += (0.18 - albedo) * cover(joint - 0.012)
    for cu in (0.25, PITCH - 0.25):
        for cv in (0.35, segment - 0.35):
            albedo += (0.25 - albedo) * cover(np.maximum(abs(u - cu) - 0.07, abs(v - cv) - 0.05))
    albedo += (0.3 - albedo) * cover(np.hypot(u - PITCH / 2, v - segment / 2) - 0.05)
    texture = 0.6 * noise(rng, albedo.shape, 6) + 0.8 * noise(rng, albedo.shape, 20)
    albedo = np.clip(albedo * (1 + unique * texture / texture.std()), 0.02, 1)
    period = 2 * PITCH
    offset = np.maximum(abs((along - 0.7) % period - period / 2) - 0.6, 0)
    light, glow = np.full_like(albedo, 0.45), np.zeros_like(albedo)
    for angle in (1.25 * math.pi, 1.75 * math.pi):
        across = around - angle * RADIUS
        light += 0.9 * np.exp(-(offset ** 2 + across ** 2) / 1.2)
        glow = np.maximum(glow, cover(np.maximum(offset - 1e-9, abs(across) - 0.03)))
    return albedo * light + 3 * glow


def pyramid(image, levels=6):
    out = [image]
    for _ in range(levels - 1):
        a = ndimage.gaussian_filter(out[-1], 1.0, mode="wrap")
        out.append(a[::2, ::2])
    return out


def sample(levels, row, col, lod):
    lod = np.clip(lod, 0, len(levels) - 1.001)
    base = np.floor(lod).astype(int)
    frac = lod - base
    result = np.zeros_like(row)
    for k, level in enumerate(levels):
        weight = np.where(base == k, 1 - frac, 0) + np.where(base + 1 == k, frac, 0)
        used = weight > 0
        if used.any():
            coords = [(row[used] + 0.5) / 2 ** k - 0.5, (col[used] + 0.5) / 2 ** k - 0.5]
            result[used] += weight[used] * ndimage.map_coordinates(level, coords, order=1, mode="grid-wrap")
    return result


def drive(step, frames):
    k = np.arange(1, frames)
    z = 0.37 + np.concatenate([[0], np.cumsum(step * (1 + 0.08 * np.sin(k / 5 + 0.5)))])
    return np.stack([0.12 + 0.04 * np.sin(z / 7), 0.05 + 0.01 * np.sin(z / 3), z], 1)


def rotation(z):
    yaw, pitch = math.radians(1 + 0.3 * math.sin(z / 5)), math.radians(-0.8 + 0.2 * math.sin(z / 4))
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])


def render(center, rays, wall, road):
    d = rays @ rotation(center[2]).T
    a = d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-12
    b = 2 * (center[0] * d[..., 0] + center[1] * d[..., 1])
    c = center[0] ** 2 + center[1] ** 2 - RADIUS ** 2
    t = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    down = np.where(d[..., 1] > 1e-6, (FLOOR - center[1]) / np.maximum(d[..., 1], 1e-6), np.inf)
    floor = down < t
    t = np.minimum(np.where(floor, down, t), 65)
    p = center + t[..., None] * d
    lod = np.log2(np.maximum(t * t / (FOCAL * RADIUS) / TEXEL, 1))
    row = p[..., 2] / TEXEL
    col = (np.arctan2(p[..., 1], p[..., 0]) % (2 * math.pi)) / (2 * math.pi) * AROUND
    value = np.where(floor, sample(road, row, (p[..., 0] + 1.5) / TEXEL, lod), sample(wall, row, col, lod))
    return value * np.exp(-t / 40)


def write_packet(root, step, frames, unique, seed):
    rng = np.random.default_rng(seed)
    centers = drive(step, frames)
    wall = lining(centers[-1, 2] + 70, unique, rng)
    road = 0.12 * (1 + 2 * unique * noise(rng, (len(wall), 300), 8))
    road[:, 20:26] = road[:, 274:280] = 0.6
    wall, road = pyramid(wall), pyramid(road)
    x, y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    rays = np.stack([(x - (WIDTH - 1) / 2) / FOCAL, (y - (HEIGHT - 1) / 2) / FOCAL, np.ones_like(x, float)], -1)
    (root / "frames").mkdir(parents=True)
    names = []
    for i, center in enumerate(centers):
        image = np.clip(1.1 * render(center, rays, wall, road), 0, 1) ** (1 / 2.2) * 255
        image = np.clip(image + rng.normal(0, 1.5, image.shape), 0, 255).astype(np.uint8)
        names.append(f"f_{i:04d}.jpg")
        Image.fromarray(image).convert("RGB").save(root / "frames" / names[-1], quality=90)
    clip = {"take": "drive", "startS": 0.0, "sampleFramesPerSecond": 30, "frames": names}
    (root / "inputs.json").write_text(json.dumps({"clips": [clip]}))
    return centers


def forward(q):
    x, y, z, w = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def backward_steps(cameras, truth):
    """Solved steps that run against the true direction of travel.

    Steps under a quarter of the median step are treated as noise.
    """
    cameras = sorted(cameras, key=lambda c: c["id"])
    index = [int(c["id"].rsplit("_", 1)[1]) for c in cameras]
    axis = np.mean([forward(c["qxyzw"]) for c in cameras], 0)
    solved = np.diff(np.array([c["center"] for c in cameras]) @ axis)
    actual = np.diff(truth[index, 2])
    return int((solved * np.sign(actual) < -0.25 * np.median(abs(solved))).sum())


def judge(backward, reliability):
    """Two or more backward steps must block, and a clean path must not."""
    blocked = "foldedPath" in reliability.get("blockers", [])
    if backward >= 2:
        return blocked
    return backward == 1 or not blocked


def run(exe, root, args):
    truth = write_packet(root / "in", args.step, args.frames, args.texture, args.seed)
    cmd = [exe, "auto", "--input", root / "in", "--out", root / "out", "--quality", "draft", "--device", "cpu"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    output = root / "out" / "result.json"
    if not output.exists():
        return {"passed": False, "error": (proc.stderr or proc.stdout)[-600:]}
    result = json.loads(output.read_bytes())
    cameras = result.get("cameras") or []
    if len(cameras) < 6:
        return {"passed": False, "error": result.get("reason") or "too few cameras"}
    backward = backward_steps(cameras, truth)
    reliability = result["reliability"]
    path = result["runtime"]["captureDiagnostics"].get("path", {})
    return {"step": args.step, "registered": len(cameras), "reprojPx": result["runtime"]["meanReprojPx"],
            "backwardSteps": backward, "status": reliability["status"], "blockers": reliability["blockers"],
            "verdict": path.get("verdict"), "folds": path.get("folds"), "passed": judge(backward, reliability)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=lambda p: Path(p).resolve(strict=True))
    parser.add_argument("--step", type=float, default=0.8, help="metres travelled per frame")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--texture", type=float, default=0.03, help="contrast of the non-repeating texture")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--keep", type=Path, help="new directory that keeps the frames and the result")
    parser.add_argument("--check", action="store_true", help="exit nonzero when the verdict is wrong")
    args = parser.parse_args()
    if args.step <= 0 or args.frames < 8 or args.texture < 0 or args.seed < 0:
        parser.error("expected a positive step, at least 8 frames, and nonnegative texture and seed")
    if args.keep:
        args.keep.mkdir(parents=True)
        record = run(args.exe, args.keep, args)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            record = run(args.exe, Path(tmp), args)
    print(json.dumps(record))
    return 1 if args.check and not record["passed"] else 0


if __name__ == "__main__":
    sys.exit(main())
