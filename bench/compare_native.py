"""Paired end-to-end comparison. Render once, time only real CLI invocations."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tempfile

import paired

import numpy as np
from PIL import Image
import reference


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    truth = reference.rig()
    binaries = [p.resolve(strict=True) for p in (args.baseline, args.candidate)]
    hashes = [digest(p) for p in binaries]
    order = [0, 1, 1, 0] * args.blocks
    passed = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        driver = paired.build(root)
        for case in args.cases:
            packet = root / case
            reference.render(packet, truth, args.seed, case.startswith("degraded"))
            if case.endswith("jpeg"):
                for p in sorted((packet / "frames").glob("*.png")):
                    with Image.open(p) as im:
                        im.save(p.with_suffix(".jpg"), quality=95, subsampling=2)
                    p.unlink()
            manifest = {str(p.relative_to(packet)): digest(p) for p in sorted(packet.rglob("*")) if p.is_file()}
            print(json.dumps(dict(case=case, seed=args.seed, hashes=hashes, inputs=manifest,
                                  threads=args.jobs, quality=args.quality)), flush=True)
            times = [[], []]
            geometry = [set(), set()]
            outputs = {}
            options = ["--input", packet, "--quality", args.quality]
            runs = paired.trials(driver, binaries, root / (case + "-runs"), args.jobs, args.blocks, options)
            for i, side, out, seconds in runs:
                result = json.loads((out / "result.json").read_bytes())
                cloud_hash = digest(out / result["geometry"]["path"])
                geometry[side].add(cloud_hash)
                times[side].append(seconds)
                outputs[i] = out
                print(json.dumps(dict(case=case, side=side, trial=i, seconds=seconds,
                                      stages=result["runtime"]["stageSeconds"], cloud=cloud_hash)), flush=True)
            scores = []
            clouds = []
            for i, side in enumerate(order):
                # Score the exact output of each timed run, outside the timing window.
                poses, cloud = reference.read_reconstruction(outputs[i], expected_quality=args.quality)
                score, align = reference.align(poses, truth, True)
                score.update(reference.surface(align(cloud)))
                clouds.append(cloud)
                scores.append(score)
                reference.check(score)
                if score["registered"] != 12:
                    raise ValueError("Missing camera")
            old, new = map(statistics.median, times)
            stable = all(len(v) == 1 for v in geometry) and all(
                s == scores[order[i]] for i, s in enumerate(scores))
            displacement = None
            if clouds[0].shape == clouds[1].shape:
                displacement = float(1000 * np.linalg.norm(
                    clouds[0].astype(float) - clouds[1], axis=1).max())
            # JPEG uses unrounded luma, so compare to measured truth as well as the
            # original. Report every regression; do not average errors into a win.
            regressions = [k for k in ("centerRmseMm", "rotationMedianDeg", "p90Mm", "stepErrorMm")
                           if scores[1][k] > scores[0][k] + 1e-6]
            for k in ("at5mm", "at12.7mm", "at25.4mm"):
                regressions.extend(f"{k}.{metric}" for metric in ("precision", "recall", "f1")
                                   if scores[1][k][metric] + 1e-9 < scores[0][k][metric])
            exact = geometry[0] == geometry[1] and all(s == scores[0] for s in scores)
            # Require a repeatable benefit across both orderings, not a single lucky timing.
            wins = sum(a > b for a, b in zip(*times))
            ok = (stable and not regressions and (case.endswith("jpeg") or exact)
                  and new < old and wins > len(times[0]) / 2)
            passed &= ok
            print(json.dumps(dict(case=case, median=[old, new], ratio=new/old, stable=stable,
                                  exact=exact, wins=wins, pairs=len(times[0]), passed=ok,
                                  maxIndexedDeltaMm=displacement, regressions=regressions, scores=scores[:2]), allow_nan=False), flush=True)
            if any(digest(packet / p) != h for p, h in manifest.items()):
                raise ValueError("input mutated")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--cases", nargs="+", default=["clean", "degraded", "clean-jpeg"],
                        choices=["clean", "degraded", "clean-jpeg", "degraded-jpeg"])
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--quality", choices=["draft", "standard", "high", "ultra"], default="standard")
    opts = parser.parse_args()
    if opts.jobs < 1 or opts.blocks < 1 or len(set(opts.cases)) != len(opts.cases):
        parser.error("use positive jobs and blocks, and unique cases")
    raise SystemExit(0 if run(opts) else 1)
