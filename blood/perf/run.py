# Alternates the Rust release and the Blood build on the same files, at 1 and 4 threads, and keeps
# the best wall and CPU time of each. Outputs must be byte-identical (timings in JSON are masked).
#   run.py RUST BLOOD DATA [--runs N] [--only SUBSTR] [--threads 1,4]
import argparse, hashlib, json, os, re, shutil, subprocess, tempfile, time

CASES = {
    "tile": "tile --input {d}/big.ply --out t --normals",
    "splat": "splat {d}/mid.ply --out g",
    "render": "render {d}/mid.ply --out r.png",
    "render-modes": "render {d}/mid.ply --views modes --out r.png",
    "query-stats": "query {d}/mid.ply stats",
    "query-diff": "query {d}/mid.ply diff {d}/ref.ply --out-heatmap h.ply",
    "query-nearest": "query {d}/big.ply nearest 1,0.5,1 --k 12",
    "query-slice": "query {d}/big.ply slice up=1.0 --svg s.svg",
    "query-crop": "query {d}/big.ply crop --above 0.5 --out c.ply",
    "ply-ascii": "query {d}/ascii.ply crop --above 0.5 --out c.ply",
    "cad": "cad {d}/cad.ply --out c --step --dxf --section up=1.0",
    "mesh": "mesh {d}/mid.ply --out m.glb",
    "mesh-simplify": "mesh {d}/mid.ply --out m.ply --target-tris 20000",
    "report": "report {d}/mid.ply --out r.html",
    "map-draw": "map draw {d}/plan.json --out b",
    "map-inspect": "map inspect {d}/plan.json",
}

def once(exe, args, threads):
    work = tempfile.mkdtemp(dir=os.environ.get("BENCH_TMP"))
    env = dict(os.environ, SIGHT_THREADS=str(threads), RAYON_NUM_THREADS=str(threads), BLOOD_THREADS=str(threads))
    with open(os.path.join(work, ".out"), "wb") as out, open(os.path.join(work, ".err"), "wb") as err:
        start = time.perf_counter()
        child = subprocess.Popen([exe] + args, cwd=work, env=env, stdout=out, stderr=err)
        _, status, use = os.wait4(child.pid, 0)
        wall = time.perf_counter() - start
    child.returncode = os.waitstatus_to_exitcode(status)
    return work, wall, use.ru_utime + use.ru_stime, child.returncode

VOLATILE = {"seconds", "stageSeconds", "timings", "wallSeconds", "pointsPerSecond", "peakMemoryBytes", "ms"}

def masked(data):
    """A JSON document without its timings; anything else unchanged."""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items() if k not in VOLATILE}
        return [clean(x) for x in v] if isinstance(v, list) else v
    try:
        return json.dumps(clean(json.loads(data))).encode()
    except ValueError:
        return data

def digest(work):
    found = {}
    for root, _, files in os.walk(work):
        for name in files:
            path = os.path.join(root, name)
            data = open(path, "rb").read()
            if name == ".out" or name.endswith(".json"):
                data = masked(data)
            data = re.sub(rb"(FILE_NAME\('sight-cad.step',')[^']*", rb"\1", data)
            found[os.path.relpath(path, work)] = hashlib.sha1(data).hexdigest()
    return found
    return found

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rust"), ap.add_argument("blood"), ap.add_argument("data")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", default="1,4")
    a = ap.parse_args()
    names = [n for n in CASES if not a.only or n in a.only.split(",")]
    print("%-14s %2s %8s %8s %8s %8s %6s" % ("case", "t", "rust", "blood", "rustcpu", "bloodcpu", "ratio"))
    for name in names:
        args = CASES[name].format(d=os.path.abspath(a.data)).split()
        for threads in map(int, a.threads.split(",")):
            best = [[9e9, 9e9], [9e9, 9e9]]
            seen = [None, None]
            codes = [0, 0]
            for run in range(a.runs):
                for side, exe in enumerate((a.rust, a.blood)):
                    work, wall, cpu, codes[side] = once(os.path.abspath(exe), args, threads)
                    best[side] = [min(best[side][0], wall), min(best[side][1], cpu)]
                    if run == 0:
                        seen[side] = digest(work)
                    shutil.rmtree(work)
            diff = [k for k in set(seen[0]) | set(seen[1]) if seen[0].get(k) != seen[1].get(k)]
            note = "" if not diff and codes == [0, 0] else "  DIFFERS %s exit %s" % (sorted(diff)[:4], codes)
            print("%-14s %2d %8.3f %8.3f %8.3f %8.3f %6.2f%s" % (
                name, threads, best[0][0], best[1][0], best[0][1], best[1][1], best[1][0] / best[0][0], note), flush=True)

main()
