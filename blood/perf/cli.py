# The command line's shared base: process start, small commands, scene JSON, inspect and mcp.
# Alternates the Rust release and the Blood build and keeps the best wall and CPU time of each;
# stdout, stderr, the exit status and every file written must be the same.
#   cli.py RUST BLOOD [--runs N] [--only a,b] [--points N] [--threads N]
import argparse, hashlib, json, math, os, random, shutil, subprocess, sys, tempfile, time


def scene(points, views=8):
    """Cameras on a ring around a box of points, every point marked in three of them."""
    r = random.Random(11)
    cams = []
    for v in range(views):
        a = 2 * math.pi * v / views
        cams.append((chr(ord("a") + v), math.cos(a), math.sin(a)))
    out = {"version": 1, "views": {}, "points": {}, "bars": [], "measures": []}
    for name, _, _ in cams:
        out["views"][name] = {"size": [1920, 1080], "fovDeg": 62.5, "frame": "frames/%s.jpg" % name}
    for i in range(points):
        p = (r.uniform(-2, 2), r.uniform(-2, 2), r.uniform(0, 2))
        marks = {}
        for name, c, s in (cams[(i + k) % views] for k in (0, 1, 2)):
            x, y = -s * p[0] + c * p[1], p[2] - 1
            depth = 8 - c * p[0] - s * p[1]
            marks[name] = [round(960 + 1586 * x / depth, 3), round(540 - 1586 * y / depth, 3)]
        out["points"]["p%d" % i] = marks
    for i in range(20):
        out["bars"].append({"a": "p%d" % i, "b": "p%d" % (i + 1), "length": 1.25})
        out["measures"].append({"kind": "distance", "a": "p%d" % i, "b": "p%d" % (i + 7)})
    return out


def mcp_session():
    calls = [
        ("tools/list", {}),
        ("resources/read", {"uri": "sight://priors"}),
        ("resources/read", {"uri": "sight://schema"}),
        ("tools/call", {"name": "sight_doctor", "arguments": {}}),
        ("tools/call", {"name": "sight_priors", "arguments": {"query": "container"}}),
        ("tools/call", {"name": "sight_schema", "arguments": {"command": "solve"}}),
        ("tools/call", {"name": "sight_guide", "arguments": {}}),
        ("tools/call", {"name": "sight_inspect", "arguments": {"path": "points.json"}}),
        ("ping", {}),
    ]
    lines = [{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}]
    for i in range(40):
        for k, (method, params) in enumerate(calls):
            lines.append({"jsonrpc": "2.0", "id": 1 + i * len(calls) + k, "method": method, "params": params})
    return "".join(json.dumps(x) + "\n" for x in lines)


def write_inputs(data, rust, points):
    os.makedirs(os.path.join(data, "frames"), exist_ok=True)
    with open(os.path.join(data, "raw.json"), "w") as f:
        json.dump(scene(points), f)
    with open(os.path.join(data, "small.json"), "w") as f:
        json.dump(scene(120), f)
    with open(os.path.join(data, "session.jsonl"), "w") as f:
        f.write(mcp_session())
    pts = [{"name": "q%d" % i, "image": [i % 1900 + 0.5, i % 1000 + 0.25]} for i in range(points)]
    for i in range(0, points, 4):
        pts[i]["lngLat"] = [-97.62 + i * 1e-6, 30.22 - i * 1e-6]
    with open(os.path.join(data, "few.json"), "w") as f:
        json.dump({"points": pts[:200], "image": "frame.jpg"}, f)
    with open(os.path.join(data, "points.json"), "w") as f:
        json.dump({"points": pts, "image": "frame.jpg"}, f)
    # The scene as sight writes it, pretty-printed.
    shutil.copy(os.path.join(data, "raw.json"), os.path.join(data, "s.json"))
    subprocess.run([rust, "note", "s.json", "bench", "--no-solve"], cwd=data, check=True, stdout=subprocess.DEVNULL)


# name: (arguments, the input files copied next to it, stdin file)
CASES = {
    "version": ("version", [], None),
    "help": ("help", [], None),
    "priors": ("priors", [], None),
    "priors-one": ("priors rail", [], None),
    "schema": ("schema", [], None),
    "doctor": ("doctor", [], None),
    "note": ("note s.json hello --no-solve", ["s.json"], None),
    "pick": ("pick s.json zz@a=1,2 --no-solve", ["s.json"], None),
    "save-compact": ("note s.json hello --no-solve", ["s.json=raw.json"], None),
    "solve-no-solve": ("solve s.json --no-solve", ["s.json"], None),
    "validate": ("validate s.json", ["s.json"], None),
    "import": ("import points.json new.json", ["points.json"], None),
    # inspect solves the scene, so this one is small.
    "inspect-scene": ("inspect s.json", ["s.json=small.json"], None),
    "mcp": ("mcp", ["points.json=few.json"], "session.jsonl"),
}


def once(exe, data, case, threads, keep):
    args, files, stdin = CASES[case]
    work = tempfile.mkdtemp(prefix="cli-")
    for name in files:
        to, _, source = name.partition("=")
        shutil.copy(os.path.join(data, source or to), os.path.join(work, to))
    env = dict(os.environ, SIGHT_DEVICE="cpu", SIGHT_THREADS=str(threads))
    feed = open(os.path.join(data, stdin), "rb") if stdin else subprocess.DEVNULL
    out, err = os.path.join(work, ".out"), os.path.join(work, ".err")
    with open(out, "wb") as o, open(err, "wb") as e:
        start = time.perf_counter()
        child = subprocess.Popen([exe] + args.split(), cwd=work, env=env, stdin=feed, stdout=o, stderr=e)
        _, status, use = os.wait4(child.pid, 0)
        wall = time.perf_counter() - start
    child.returncode = os.waitstatus_to_exitcode(status)
    if stdin:
        feed.close()
    seen = None
    if keep:
        seen = {"exit": child.returncode}
        for name in sorted(os.listdir(work)):
            with open(os.path.join(work, name), "rb") as f:
                body = f.read()
            if name == ".out" and case in ("doctor", "mcp"):
                body = body.replace(os.path.abspath(exe).encode(), b"SIGHT")
            seen[name] = (hashlib.sha1(body).hexdigest(), os.stat(os.path.join(work, name)).st_mode)
    shutil.rmtree(work)
    return wall, use.ru_utime + use.ru_stime, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rust"), ap.add_argument("blood")
    ap.add_argument("--runs", type=int, default=9)
    ap.add_argument("--only", default="")
    ap.add_argument("--points", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    exes = [os.path.abspath(a.rust), os.path.abspath(a.blood)]
    data = tempfile.mkdtemp(prefix="cli-data-")
    try:
        write_inputs(data, exes[0], a.points)
        names = [n for n in CASES if not a.only or n in a.only.split(",")]
        print("%-15s %8s %8s %8s %8s %6s %6s  (ms)" % ("case", "rust", "blood", "rustcpu", "bloodcpu", "wall x", "cpu x"))
        for case in names:
            # Commands of a few milliseconds need many more runs for the best one to mean something.
            runs = a.runs * 15 if case in ("version", "help", "priors", "priors-one", "schema", "doctor") else a.runs
            best = [[9e9, 9e9], [9e9, 9e9]]
            seen = [None, None]
            for run in range(runs):
                for side in ((0, 1) if run % 2 == 0 else (1, 0)):
                    wall, cpu, got = once(exes[side], data, case, a.threads, run < 2 and seen[side] is None)
                    best[side] = [min(best[side][0], wall), min(best[side][1], cpu)]
                    seen[side] = seen[side] or got
            diff = sorted(k for k in set(seen[0]) | set(seen[1]) if seen[0].get(k) != seen[1].get(k))
            print("%-15s %8.2f %8.2f %8.2f %8.2f %6.2f %6.2f%s" % (
                case, 1000 * best[0][0], 1000 * best[1][0], 1000 * best[0][1], 1000 * best[1][1],
                best[1][0] / best[0][0], best[1][1] / best[0][1], "  DIFFERS %s" % diff if diff else ""), flush=True)
    finally:
        shutil.rmtree(data)


main()
