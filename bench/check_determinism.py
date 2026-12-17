"""Check reproducibility and geometry together on Sight's calibrated reference scene."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 8])
    parser.add_argument("--degraded", action="store_true")
    args = parser.parse_args()
    if len(set(args.threads)) < 2 or min(args.threads) < 1:
        parser.error("select at least two distinct positive thread counts")

    truth = reference.rig()
    os.environ["SIGHT_DEVICE"] = "cpu"
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        packet = root / "input"
        reference.render(packet, truth, args.seed, args.degraded)
        digests = set()
        for count in dict.fromkeys(args.threads):
            os.environ["SIGHT_THREADS"] = str(count)
            out = root / f"threads-{count}"
            poses, cloud = reference.reconstruct(args.exe.resolve(), packet, out, "standard")
            scores, transform = reference.align(poses, truth, True)
            scores.update(reference.surface(transform(cloud)))
            reference.check(scores)
            result = json.loads((out / "result.json").read_text())
            ply = out / result["geometry"]["path"]
            digest = hashlib.sha256(ply.read_bytes()).hexdigest()
            digests.add(digest)
            print(json.dumps(dict(seed=args.seed, degraded=args.degraded, threads=count,
                                  sha256=digest, scores=scores), allow_nan=False), flush=True)
        if len(digests) != 1:
            raise SystemExit("dense PLY bytes differ across thread counts")


if __name__ == "__main__":
    main()
