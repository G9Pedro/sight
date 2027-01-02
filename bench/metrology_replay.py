"""Replay the cross-media fixture, refusal controls and CAD exports through two CLIs.

Run with bench/requirements.txt installed. Each CLI receives identical pixel picks
and the same reconstructed cloud. A change in reconstruction is scored separately
by reference.py. Distances here use the CLI's millimetre-rounded output.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import reference


CAMERAS = [
    ("ground_a", [-5, -7.5, 2.2], 52),
    ("video_b", [11.5, -5.5, 5.8], 46),
    ("oblique_c", [12.5, 9.5, 7.2], 58),
    ("aerial_d", [1, -2.5, 16.5], 64),
]
LANDMARKS = {
    "k0": [0, 0, 0], "k1": [6.058, 0, 0], "k2": [6.058, 2.438, 0],
    "k3": [0, 2.438, 0], "k4": [0, 0, 2.591], "k5": [6.058, 0, 2.591],
    "b0": [1.2, 5.2, 0], "b1": [9.65, 5.2, 0], "b2": [9.65, 5.2, 4.32],
    "b3": [1.2, 5.2, 4.32], "t0": [4.2, -2.1, 0], "t1": [4.2, -2.1, 3.15],
    "tie1": [3, 3.6, 1.4], "tie2": [7.8, 1.2, 1.8],
    "tie3": [2.1, -1.5, 2.2], "tie4": [8.5, 3.8, .9],
}
TARGETS = [
    ("building_span", "distance", "b0", "b1", 8.45),
    ("building_rise", "rise", "b1", "b2", 4.32),
    ("truss_diag", "distance", "b0", "b2", math.hypot(8.45, 4.32)),
    ("mast_height", "rise", "t0", "t1", 3.15),
]


def noise(seed):
    """Match the xorshift and Box-Muller stream in tests/metrology_bench.rs."""
    mask = (1 << 64) - 1
    state = (seed * 0x9E3779B97F4A7C15 & mask) | 1

    def uniform():
        nonlocal state
        state ^= state >> 12
        state ^= (state << 25) & mask
        state ^= state >> 27
        return ((state * 0x2545F4914F6CDD1D & mask) >> 11) / (1 << 53)

    while True:
        yield math.sqrt(-2 * math.log(max(uniform(), 1e-300))) * math.cos(math.tau * uniform())


def cross_media(samples):
    points = {}
    for label, xyz in LANDMARKS.items():
        picks = {}
        for i, (name, eye, fov) in enumerate(CAMERAS):
            if (label.startswith("k") and i >= 2) or (label.startswith("b") and i == 0):
                continue
            forward = reference.unit(np.array([3.5, 2, 1.5]) - eye)
            right = reference.unit(np.cross(forward, [0, 0, 1]))
            down = np.cross(forward, right)
            x, y, z = np.array([right, down, forward]) @ (np.array(xyz) - eye)
            focal = 960 / math.tan(math.radians(fov / 2))
            picks[name] = [960 + focal * x / z + .35 * next(samples),
                           540 + focal * y / z + .35 * next(samples)]
        points[label] = dict(picks, sigmaPx=.35)
    length, width, height = [x + .004 * next(samples) for x in (6.058, 2.438, 2.591)]
    return dict(version=1, clickPx=.35, snap=False, robust="huber", points=points,
                views={v: dict(size=[1920, 1080], fovDeg=fov, fovSigmaDeg=1.2)
                       for v, _, fov in CAMERAS},
                rects=[dict(name="container_base", points=["k0", "k1", "k2", "k3"],
                            width=length, height=width, orientation="horizontal", sigma=.005),
                       dict(name="container_side", points=["k0", "k1", "k5", "k4"],
                            width=length, height=height, orientation="vertical", sigma=.005)],
                level={"ground": ["k0", "k1", "k2", "k3", "b0", "b1", "t0"]},
                vertical=[["b1", "b2"], ["t0", "t1"]],
                measures=[dict(name=n, kind=k, a=a, b=b) for n, k, a, b, _ in TARGETS])


def run(exe, *args):
    result = subprocess.run([exe, *args], capture_output=True, text=True, timeout=180)
    if result.returncode not in (0, 1, 2, 3):
        raise RuntimeError(f"{args}: exit {result.returncode}: {result.stderr}")
    return result.returncode, json.loads(result.stdout)


def measurements(exe, root, trials):
    rows = []
    for i, scene in enumerate(trials):
        path = root / "trial.json"
        path.write_text(json.dumps(scene))
        status, result = run(exe, "solve", path, "--dry")
        if status:
            raise ValueError(f"Trial {i} refused: {result}")
        for item, (name, _, _, _, truth) in zip(result["measures"], TARGETS, strict=True):
            miss = abs(item["value"] - truth)
            error = item["errorM"]
            if not 0 < error < math.inf or not math.isfinite(miss):
                raise ValueError(item)
            rows.append(dict(trial=i, target=name, value=item["value"], missMm=1000 * miss,
                             sigmaMm=1000 * error, z=miss / error, ready=item["subInchReady"]))
    errors = sorted(r["missMm"] for r in rows)
    n = len(rows)
    return dict(n=n, medianMm=errors[n // 2], p90Mm=errors[9 * n // 10], maxMm=errors[-1],
                ready=sum(r["ready"] for r in rows), withinInch=sum(e < 25.4 for e in errors),
                oneSigma=sum(r["z"] <= 1 for r in rows), twoSigma=sum(r["z"] <= 2 for r in rows),
                rmsZ=math.sqrt(sum(r["z"]**2 for r in rows) / n), rows=rows)


def withheld_as_expected(name, measure):
    """No control carries held-out checks. Only the clean fit is withheld for that alone."""
    why = (measure.get("subInch") or {}).get("withheld", "")
    reason = "0 independent held-out checks" if name == "clean" else "the fit does not support"
    return measure["subInchReady"] is False and reason in why


def controls(exe, root, fixture):
    results = {}
    for case in ("clean", "zero", "one_ray", "catalog", "conflict", "reverse"):
        scene = copy.deepcopy(fixture)
        if case == "zero":
            scene["measures"][0]["b"] = "p4"
        elif case == "one_ray":
            del scene["points"]["p7"]["c"]
        elif case == "catalog":
            scene.update(rects=[], level={"floor": ["p0", "p1", "p2", "p3"]},
                         bars=[dict(a="p0", b="p1", length="pickup-f150-supercrew-55.wheelbase", sigma=.001)])
        elif case in ("conflict", "reverse"):
            bars = [dict(name="container", a="p0", b="p1", length=6.058, sigma=.005),
                    dict(name="truck", a="p1", b="p0", length=4.800, sigma=.010)]
            scene.update(rects=[], bars=bars if case == "conflict" else bars[::-1])
        path = root / "control.json"
        path.write_text(json.dumps(scene))
        status, result = run(exe, "solve", path, "--dry")
        explain_status, explanation = run(exe, "explain", path)
        keys = ("value", "errorM", "subInchReady", "subInch", "cannotTell")
        solved = result.get("measures", [{}])[0]
        explained = explanation.get("explain", [{}])[0]
        results[case] = dict(exit=status, explainExit=explain_status,
                             error=result.get("error"), warnings=result.get("warnings"),
                             measure={k: solved.get(k) for k in keys},
                             explain={k: explained.get(k) for k in keys})
    return results


def inside(x, y, ring):
    """Even-odd fill of a world-space outline projected on the panel plane."""
    mask = np.zeros(x.shape, dtype=bool)
    ax, ay = ring[-1, :2]
    for bx, by in ring[:, :2]:
        if by != ay:
            mask ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * (bx - ax) / (by - ay))
        ax, ay = bx, by
    return mask


def outline_mask(plane, world, x, y):
    outline = plane["outline3d"]
    mask = inside(x, y, world(np.asarray(outline["outer"])))
    for hole in outline["holes"]:
        mask &= ~inside(x, y, world(np.asarray(hole)))
    return mask


def silhouette(planes, world):
    """Score both empty space and panel interiors in the target XY frame.

    A 2.5 mm pitch places cell centres away from the known panel edges.
    Coverage by multiple overlapping fragments counts only once.
    """
    pitch = .0025
    x, y = np.meshgrid(np.arange(-.75 + pitch / 2, .75, pitch),
                       np.arange(-.45 + pitch / 2, .45, pitch))
    truth = np.logical_or.reduce([(abs(x - cx) < reference.HALF_W) & (abs(y) < reference.HALF_H)
                                  for cx, _ in reference.PANELS])
    estimated = np.zeros_like(truth)
    for plane in planes:
        estimated |= outline_mask(plane, world, x, y)
    hits = int((truth & estimated).sum())
    return dict(precision=hits / max(1, int(estimated.sum())),
                recall=hits / int(truth.sum()), iou=hits / int((truth | estimated).sum()))


def panel_coverage(planes, world):
    """Measure union coverage including holes on the known 5 mm grid.

    A duplicate fragment earns no extra credit. Scores are recall on the four
    reference panels, not precision in surrounding space.
    """
    scores = []
    for cx, z in reference.PANELS:
        x, y = np.meshgrid(
            cx + np.arange(-reference.HALF_W + .0025, reference.HALF_W, .005),
            np.arange(-reference.HALF_H + .0025, reference.HALF_H, .005))
        miss = np.full_like(x, np.inf)
        for plane in planes:
            point = np.asarray(plane["point"])
            center = world(point)
            normal = world(point + plane["normal"]) - center
            if abs(normal[2]) < 1e-9:
                continue
            mask = outline_mask(plane, world, x, y)
            depth = center[2] - ((x-center[0])*normal[0] + (y-center[1])*normal[1])/normal[2]
            miss[mask] = np.minimum(miss[mask], 1000 * abs(depth[mask] - z))
        scores.append({str(mm): float(np.mean(miss <= mm)) for mm in (5, 12.7, 25.4)})
    return scores


def cad(exe, root, source):
    out = root / "cad"
    status, result = run(exe, "cad", source, "--step", "--dxf", "--out", out)
    if status:
        raise ValueError(result)
    model = json.loads((out / "cad.json").read_text())
    poses, _ = reference.read_reconstruction(source)
    _, world = reference.align(poses, reference.rig(), True)
    panels = [None] * len(reference.PANELS)
    planes = [p for p in model["primitives"] if p["type"] == "plane"]
    for plane in sorted(planes, key=lambda p: -p["inliers"]):
        point = np.asarray(plane["point"])
        center = world(point)
        normal = world(point + plane["normal"]) - center
        # Intersect each plane with the reference ray through the panel centre.
        # Count duplicate fragments separately; select the best supported per panel.
        for index, (x, z) in enumerate(reference.PANELS):
            if abs(center[0] - x) > reference.HALF_W or abs(normal[2]) < 0.9:
                continue
            if panels[index] is None:
                depth = center[2] - ((x-center[0])*normal[0] - center[1]*normal[1])/normal[2]
                panels[index] = dict(depthM=depth, depthErrorMm=1000 * abs(depth-z),
                                     rmsMm=1000 * plane["rms"], areaM2=plane["area"],
                                     inliers=plane["inliers"])
    step_error = None
    if panels[0] and panels[1]:
        step = 1000 * (panels[0]["depthM"] - panels[1]["depthM"])
        step_error = abs(step - reference.STEP_MM)
    step_data = (out / "cad.step").read_text().strip()
    dxf_data = (out / "cad.dxf").read_text().strip()
    return dict(planes=len(planes), panels=panels, stepErrorMm=step_error,
                coverage=panel_coverage(planes, world), silhouette=silhouette(planes, world),
                unassigned=model["unassignedFraction"], primitives=len(model["primitives"]),
                stepComplete=step_data.startswith("ISO-10303-21;") and step_data.endswith("END-ISO-10303-21;"),
                dxfComplete=dxf_data.endswith("EOF"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def regressions(new, old):
    for key in ("fixtureSha", "cloudSha", "trialsSha"):
        if new[key] != old[key]:
            raise ValueError(f"Input mismatch: {key}")
    if new["crossMedia"]["n"] != old["crossMedia"]["n"]:
        yield "trial count"
    if new["controls"].keys() != old["controls"].keys():
        yield "control set"
    for key in ("medianMm", "p90Mm", "maxMm"):
        if not 0 <= new["crossMedia"][key] <= old["crossMedia"][key]:
            yield key
    for key in ("withinInch", "twoSigma"):
        if new["crossMedia"][key] < old["crossMedia"][key]:
            yield key
    for name, item in new["controls"].items():
        if item["measure"] != item["explain"]:
            yield f"{name} solve and explain disagree"
        if name in ("conflict", "reverse"):
            if not (item["exit"] and item["explainExit"] and "conflicting scale" in (item["error"] or "")):
                yield f"{name} conflicting scale ignored"
        elif not withheld_as_expected(name, item["measure"]):
            yield f"{name} readiness"
    for i, (before, after) in enumerate(zip(old["cad"]["coverage"], new["cad"]["coverage"], strict=True)):
        for mm, recall in before.items():
            if not recall <= after[mm] <= 1:
                yield f"panel {i+1} recall at {mm} mm"
    if "silhouette" in old["cad"]:
        for key in ("precision", "recall", "iou"):
            if not old["cad"]["silhouette"][key] <= new["cad"]["silhouette"][key] <= 1:
                yield f"silhouette {key}"
    if "planes" in old["cad"] and abs(new["cad"]["planes"] - len(reference.PANELS)) > abs(
            old["cad"]["planes"] - len(reference.PANELS)):
        yield "plane count"
    for key in ("stepComplete", "dxfComplete"):
        if not new["cad"][key]:
            yield key
    step = new["cad"]["stepErrorMm"]
    previous = old["cad"]["stepErrorMm"]
    if step is None or not math.isfinite(step) or step < 0 or (previous is not None and step > previous):
        yield "step error"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("cloud", type=Path, help="standard-quality reference.py output directory")
    parser.add_argument("--baseline", type=Path, help="previous JSON report, exits nonzero on regression")
    parser.add_argument("--fixture", type=Path,
                        default=Path(__file__).resolve().parents[1] / "web" / "prove.json")
    args = parser.parse_args()
    exe = args.exe.resolve()
    samples = noise(777)
    trials = [cross_media(samples) for _ in range(24)]
    fixture = json.loads(args.fixture.read_text())["scene"]
    model = json.loads((args.cloud / "result.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        report = dict(exeSha=sha(exe), fixtureSha=sha(args.fixture),
                      cloudSha=sha(args.cloud / model["geometry"]["path"]),
                      trialsSha=hashlib.sha256(json.dumps(trials).encode()).hexdigest(),
                      crossMedia=measurements(exe, root, trials),
                      controls=controls(exe, root, fixture), cad=cad(exe, root, args.cloud))
    if args.baseline:
        report["regressions"] = list(regressions(report, json.loads(args.baseline.read_text())))
    print(json.dumps(report, allow_nan=False, indent=2))
    if report.get("regressions"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
