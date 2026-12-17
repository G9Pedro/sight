"""Render a calibrated step target, run unmodified reconstruction tools and score their outputs."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


W, H, F = 512, 384, 550.0
PANELS = [(-0.48, 2.30), (-0.16, 2.2873), (0.16, 2.00), (0.48, 2.50)]
HALF_W, HALF_H = 0.1425, 0.36
STEP_MM = 1000 * (PANELS[0][1] - PANELS[1][1])
ANCHORS = [0, 3, 8, 11]
HOLDOUT = [i for i in range(12) if i not in ANCHORS]


def unit(v):
    return v / np.linalg.norm(v)


def rig():
    poses = {}
    for i, t in enumerate(np.linspace(-1, 1, 12)):
        center = np.array([0.38 * t, 0.15 * np.sin(np.pi * t), 0.05 * (1 - t * t)])
        forward = unit(np.array([0, 0, 2.25]) - center)
        right = unit(np.cross([0, 1, 0], forward))
        poses[i] = center, np.column_stack([right, np.cross(forward, right), forward])
    return poses


def render(packet, truth, seed, degraded, focals=None, row_rotations=None):
    frames = packet / "frames"
    frames.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    textures = []
    for _ in PANELS:
        field = np.zeros((800, 384))
        for sigma, gain in [(2, 26), (6, 30), (18, 24)]:
            band = gaussian_filter(rng.normal(size=field.shape), sigma)
            field += gain * band / band.std()
        textures.append(np.clip(128 + field, 10, 245))
    y, x = np.mgrid[:H, :W]
    rays = np.stack([(x - (W-1)/2)/F, (y - (H-1)/2)/F, np.ones_like(x)], axis=-1)
    for i, (center, rotation) in truth.items():
        if focals is not None:
            f = focals[i]
            rays = np.stack([(x - (W-1)/2)/f, (y - (H-1)/2)/f, np.ones_like(x)], axis=-1)
        local = rays if row_rotations is None else np.einsum("yij,yxj->yxi", row_rotations, rays)
        direction = local @ rotation.T
        image = np.full((H, W), 32.0)
        for j in sorted(range(len(PANELS)), key=lambda k: -PANELS[k][1]):
            cx, z = PANELS[j]
            p = center + direction * ((z - center[2]) / direction[:, :, 2:3])
            u, v = p[:, :, 0] - cx, p[:, :, 1]
            inside = (abs(u) <= HALF_W) & (abs(v) <= HALF_H)
            uv = [400 + 1000*v[inside], 192 + 1000*u[inside]]
            image[inside] = map_coordinates(textures[j], uv, order=1)
        image = gaussian_filter(image, 1.15 if degraded else 0.6)
        if degraded:
            image *= 1 + 0.14 * np.sin(i)
        image += rng.normal(0, 6 if degraded else 1, image.shape)
        pixels = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        Image.fromarray(pixels).convert("RGB").save(frames / f"{i:02}.png")
    k = {"size": [W, H], "focal": F, "principal": [(W-1)/2, (H-1)/2]}
    (packet / "intrinsics.json").write_text(json.dumps(k))
    baseline = np.linalg.norm(truth[0][0] - truth[11][0])
    hints = [{"kind": "baseline-0-11", "valueM": baseline, "sigmaM": 0.0}]
    (packet / "inputs.json").write_text(json.dumps({"scaleHints": hints}))


def reconstruct(exe, packet, out, quality):
    subprocess.run([exe, "auto", "--input", packet, "--out", out, "--quality", quality],
                   check=True, timeout=1800, stdout=subprocess.DEVNULL)
    return read_reconstruction(out, expected_quality=quality)


def read_reconstruction(out, camera_id=int, *, expected_quality=None):
    result = json.loads((out / "result.json").read_text())
    if result.get("frame") != "local" or result.get("runtime", {}).get("geometrySource") != "stereo":
        raise ValueError(f"Expected metric stereo output: {result.get('reason', result.get('warnings'))}")
    # Legacy binaries predate the quality selector and only support standard.
    actual_quality = result["runtime"].get("denseQuality", "standard")
    if expected_quality is not None and actual_quality != expected_quality:
        raise ValueError(f"Requested {expected_quality} quality, got {actual_quality}")
    poses = {camera_id(p["id"]): (np.array(p["center"]), Rotation.from_quat(p["qxyzw"]).as_matrix())
             for p in result["cameras"]}
    raw = (out / result["geometry"]["path"]).read_bytes()
    header, body = raw.split(b"end_header\n", 1)
    count = int(header.split(b"element vertex ")[1].splitlines()[0])
    dtype = np.dtype([("xyz", "<3f4"), ("normal", "<3f4"), ("rgb", "3u1")])
    points = np.frombuffer(body, dtype=dtype, count=count)["xyz"]
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Missing or nonfinite stereo points")
    return poses, points


def colmap(packet, root):
    import pycolmap as pc

    db, images = root / "features.db", packet / "frames"
    reader = pc.ImageReaderOptions(camera_model="PINHOLE", camera_params=f"{F},{F},{W/2},{H/2}")
    pc.extract_features(db, images, camera_mode=pc.CameraMode.SINGLE, reader_options=reader,
                        extraction_options=pc.FeatureExtractionOptions(num_threads=4), device=pc.Device.cpu)
    pc.match_exhaustive(db, matching_options=pc.FeatureMatchingOptions(num_threads=4), device=pc.Device.cpu)
    options = pc.IncrementalPipelineOptions(num_threads=4, random_seed=42, ba_refine_focal_length=False,
                                            ba_refine_principal_point=False, ba_refine_extra_params=False)
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    models = pc.incremental_mapping(db, images, root / "models", options=options)
    model = max(models.values(), key=lambda m: m.num_reg_images())
    return {int(Path(im.name).stem): (im.projection_center(), im.cam_from_world().rotation.matrix().T)
            for im in model.images.values()}


def align(estimated, truth, metric):
    if set(estimated) != set(truth):
        raise ValueError(f"Expected all cameras, got {sorted(estimated)}")

    def centers(poses):
        return np.stack([poses[i][0] for i in ANCHORS])

    a, b = centers(estimated), centers(truth)
    scale = 1 if metric else np.linalg.norm(b[0]-b[-1]) / np.linalg.norm(a[0]-a[-1])
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    rot = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T

    def transform(x):
        return (x - a.mean(0)) @ rot.T * scale + b.mean(0)

    distances, angles = [], []
    for i in HOLDOUT:
        c, r = estimated[i]
        distances.append(np.linalg.norm(transform(c) - truth[i][0]))
        angles.append(Rotation.from_matrix(truth[i][1].T @ rot @ r).magnitude())
    metrics = {"registered": len(estimated), "scored": len(distances),
               "centerRmseMm": 1000 * np.mean(np.square(distances)) ** 0.5,
               "rotationMedianDeg": np.degrees(np.median(angles))}
    return metrics, transform


def surface(points):
    tree = cKDTree(points)
    error = np.full(len(points), np.inf)
    coverage, depths = [], []
    for cx, z in PANELS:
        delta = np.maximum(np.abs(points - [cx, 0, z]) - [HALF_W, HALF_H, 0], 0)
        error = np.minimum(error, np.linalg.norm(delta, axis=1))
        x, y = np.meshgrid(np.linspace(cx-HALF_W, cx+HALF_W, 58), np.linspace(-HALF_H, HALF_H, 145))
        samples = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])
        coverage.append(tree.query(samples)[0])
        interior = (abs(points[:, 0] - cx) < HALF_W - 0.02) & (abs(points[:, 1]) < HALF_H - 0.02)
        if not interior.any():
            raise ValueError("Panel interior missing")
        depths.append(np.median(points[interior, 2]))
    step = 1000 * (depths[0] - depths[1])
    report = {"points": len(points), "p90Mm": 1000 * np.quantile(error, 0.9),
              "stepMm": step, "stepErrorMm": abs(step - STEP_MM)}
    for mm in (5, 12.7, 25.4):
        precision = float(np.mean(error <= mm / 1000))
        recall = float(np.mean(np.array(coverage) <= mm / 1000))
        report[f"at{mm}mm"] = {"precision": precision, "recall": recall,
                               "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0}
    return report


def check(scores):
    limits = {"centerRmseMm": 5, "rotationMedianDeg": 0.5, "p90Mm": 25.4, "stepErrorMm": STEP_MM / 2}
    failures = [f"{key} exceeds {limit:g}" for key, limit in limits.items() if not scores[key] <= limit]
    if not scores["at25.4mm"]["f1"] >= 0.90:
        failures.append("surface F1 below 90% at 25.4 mm")
    if failures:
        raise ValueError(", ".join(failures))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--colmap", action="store_true")
    parser.add_argument("--check", action="store_true", help="fail on reconstruction regressions")
    parser.add_argument("--quality", default="standard", choices=["draft", "standard", "high", "ultra"])
    parser.add_argument("--scale", type=int, default=1, help="multiply the rendered image size and focal length")
    args = parser.parse_args()
    global W, H, F
    W, H, F = W * args.scale, H * args.scale, F * args.scale
    truth = rig()
    for degraded in (False, True):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            packet = root / "input"
            render(packet, truth, args.seed, degraded)
            poses, cloud = reconstruct(args.exe.resolve(), packet, root / "output", args.quality)
            scores, transform = align(poses, truth, True)
            scores.update(surface(transform(cloud)))
            report = {"seed": args.seed, "degraded": degraded, "size": [W, H], "quality": args.quality, "sight": scores}
            if args.colmap:
                report["colmap"] = align(colmap(packet, root), truth, False)[0]
            print(json.dumps(report, allow_nan=False), flush=True)
            if args.check:
                check(scores)


if __name__ == "__main__":
    main()
