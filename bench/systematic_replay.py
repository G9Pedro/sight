"""Score two-sigma coverage of `sight solve` under undeclared lens distortion.

Six 4K views orbit a 60 x 40 x 20 m site. Picks carry the survey lens
coefficient k1 and 0.7 px of noise, and the scene never declares k1. Each
trial is solved cold through the CLI. Only the standard library is needed.

    python bench/systematic_replay.py target/release/sight --check
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

WIDTH, HEIGHT = 3840, 2160
HALF_DIAGONAL = math.hypot(WIDTH / 2, HEIGHT / 2)
FOCAL = WIDTH / 2 / math.tan(math.radians(30))
VIEWS = 6
NOISE_PX = 0.7
MIN_COVERAGE = 0.90


class Rng:
    """The xorshift and Box-Muller stream of sight::geom::Rng."""

    MASK = (1 << 64) - 1

    def __init__(self, seed):
        self.state = (seed * 0x9E3779B97F4A7C15 & self.MASK) | 1

    def uniform(self):
        s = self.state
        s ^= s >> 12
        s ^= (s << 25) & self.MASK
        s ^= s >> 27
        self.state = s
        return ((s * 0x2545F4914F6CDD1D & self.MASK) >> 11) / (1 << 53)

    def gauss(self):
        u = max(self.uniform(), 1e-300)
        return math.sqrt(-2 * math.log(u)) * math.cos(math.tau * self.uniform())

    def range(self, a, b):
        return a + (b - a) * self.uniform()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(a):
    n = math.sqrt(dot(a, a))
    return [x / n for x in a]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def cameras():
    rig = []
    for i in range(VIEWS):
        az = 0.3 + i * math.tau / VIEWS
        el = math.radians(25 + 20 * ((i * 7) % 5) / 4)
        eye = [130 * math.cos(el) * math.cos(az), 130 * math.cos(el) * math.sin(az),
               10 + 130 * math.sin(el)]
        forward = unit([-eye[0], -eye[1], 10 - eye[2]])
        right = unit(cross(forward, [0, 0, 1]))
        rig.append((eye, (right, cross(forward, right), forward)))
    return rig


def project(camera, point, k1):
    eye, axes = camera
    d = [p - e for p, e in zip(point, eye)]
    x, y, z = (dot(axis, d) for axis in axes)
    dx, dy = FOCAL * x / z, FOCAL * y / z
    # Survey lens: ideal radius = r (1 + k1 r^2) in half diagonals.
    ideal = math.hypot(dx, dy) / HALF_DIAGONAL
    r = ideal
    for _ in range(10):
        r -= (r * (1 + k1 * r * r) - ideal) / (1 + 3 * k1 * r * r)
    scale = r / ideal if ideal > 1e-12 else 1.0
    return WIDTH / 2 + dx * scale, HEIGHT / 2 + dy * scale


def scene(ties, k1, seed):
    geometry, noise = Rng(12345), Rng(seed)
    points = {}
    for i, (x, y) in enumerate([(-30, -20), (30, -20), (30, 20), (-30, 20)]):
        points[f"g{i}"] = [x, y, 0]
        points[f"t{i}"] = [x, y, 20]
    for k in range(ties):
        z = geometry.range(0, 25)
        points[f"p{k}"] = [geometry.range(-30, 30), geometry.range(-20, 20), z]
    rig = cameras()
    picks = {}
    for k, (name, point) in enumerate(points.items()):
        picks[name] = {}
        for j in range(VIEWS):
            i = (k + j) % VIEWS
            u, v = project(rig[i], point, k1)
            picks[name][f"v{i}"] = [u + NOISE_PX * noise.gauss(), v + NOISE_PX * noise.gauss()]
    bars = [dict(a=a, b=b, length=length + 0.0005 * length * noise.gauss(), sigma=0.0005 * length)
            for a, b, length in [("g0", "g1", 60.0), ("g1", "g2", 40.0)]]
    names = list(points)
    pairs = [(0, 5), (2, 7)]
    count = min(ties // 2, 8)
    pairs += [(8 + i * ties // count, 8 + (i * ties // count + ties // 2) % ties) for i in range(count)]
    measures = [dict(name=f"m{a}_{b}", kind="distance", a=names[a], b=names[b],
                     truth=math.dist(points[names[a]], points[names[b]])) for a, b in pairs]
    return dict(version=1, clickPx=NOISE_PX, snap=False, points=picks, bars=bars, measures=measures,
                views={f"v{i}": dict(size=[WIDTH, HEIGHT], fovDeg=60, fovSigmaDeg=3) for i in range(VIEWS)},
                vertical=[[f"g{i}", f"t{i}"] for i in range(4)],
                level={"floor": [f"g{i}" for i in range(4)], "roof": [f"t{i}" for i in range(4)]},
                datum="floor")


def solve(exe, path, trial):
    path.write_text(json.dumps(trial))
    env = dict(os.environ, SIGHT_THREADS="1")
    done = subprocess.run([exe, "solve", str(path), "--dry"], capture_output=True, text=True,
                          timeout=300, env=env)
    if done.returncode:
        raise RuntimeError(f"{path.name}: exit {done.returncode}: {done.stdout}{done.stderr}")
    return json.loads(done.stdout)


def score(exe, root, ties, k1, trials):
    def one(t):
        return solve(exe, root / f"t{ties}_{t}.json", scene(ties, k1, 100 + t))

    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        results = list(pool.map(one, range(trials)))
    z = [(m["value"] - m["truth"]) / m["errorM"] for r in results for m in r["measures"]]
    n = len(z)
    return dict(ties=ties, k1=k1, trials=trials, n=n,
                oneSigma=round(sum(abs(v) <= 1 for v in z) / n, 3),
                twoSigma=round(sum(abs(v) <= 2 for v in z) / n, 3),
                rmsZ=round(math.sqrt(sum(v * v for v in z) / n), 3),
                varianceFactor=round(sum(r["fit"]["varianceFactor"] for r in results) / trials, 3),
                warned=sum(any(w.startswith("SYSTEMATIC ERROR") for w in r["warnings"]) for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--k1", type=float, default=0.02, help="undeclared radial coefficient")
    parser.add_argument("--ties", type=int, nargs="+", default=[10, 40, 160])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--check", action="store_true", help="fail below 90%% two-sigma coverage")
    args = parser.parse_args()
    exe = str(args.exe.resolve())
    failed = False
    with tempfile.TemporaryDirectory() as folder:
        for ties in args.ties:
            row = score(exe, Path(folder), ties, args.k1, args.trials)
            print(json.dumps(row), flush=True)
            failed |= row["twoSigma"] < MIN_COVERAGE
    if args.check and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
