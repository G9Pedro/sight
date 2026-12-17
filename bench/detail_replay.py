"""Compare two matched clean/degraded JSONL runs from bench/reference.py.

Generate each file with the same reference.py, --seed, --scale and --quality settings.
Run this comparator separately for each fixture. It checks both absolute
reference limits and changes too small to cross those broad limits.

    python bench/reference.py old/sight --seed 589 > before.jsonl
    python bench/reference.py new/sight --seed 589 > after.jsonl
    python bench/detail_replay.py before.jsonl after.jsonl
"""

import argparse
import json
import math
from pathlib import Path

import reference


def load(path):
    cases = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        case = row["degraded"]
        if type(case) is not bool or case in cases:
            raise ValueError(f"{path}: invalid or duplicate degraded flag")
        cases[case] = row
    if len(cases) != 2:
        raise ValueError(f"{path}: expected both clean and degraded results")
    if any(cases[False][k] != cases[True][k] for k in ("seed", "quality", "size")):
        raise ValueError(f"{path}: mixed fixtures")
    return cases


def metrics(scores):
    """Direction is positive for higher-is-better and negative for errors."""
    for key in ("centerRmseMm", "rotationMedianDeg", "p90Mm", "stepErrorMm"):
        yield key, scores[key], -1
    for threshold in ("at5mm", "at12.7mm", "at25.4mm"):
        for name in ("precision", "recall", "f1"):
            yield f"{threshold}.{name}", scores[threshold][name], 1


def compare(before, after):
    fixture = {key: before[key] for key in ("seed", "quality", "size", "degraded")}
    if any(after[key] != value for key, value in fixture.items()):
        raise ValueError(f"mismatched fixtures for {fixture}")
    baseline, candidate = before["sight"], after["sight"]
    for scores in (baseline, candidate):
        if (scores["registered"] != len(reference.rig()) or scores["scored"] != len(reference.HOLDOUT)
                or scores["points"] <= 0):
            raise ValueError(f"incomplete reconstruction for {fixture}")
        for name, value, direction in metrics(scores):
            if not math.isfinite(value) or value < 0 or (direction > 0 and value > 1):
                raise ValueError(f"invalid {name} for {fixture}")
    regressions = []
    try:
        reference.check(candidate)
    except ValueError as error:
        regressions.append(str(error))
    deltas = {}
    for (name, old, sign), (_, new, _) in zip(metrics(baseline), metrics(candidate)):
        deltas[name] = new - old
        # Allow only numerical round-off. Point count alone says nothing about accuracy.
        if sign * deltas[name] < 0 and not math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-8):
            regressions.append(name)
    return dict(fixture, pointDelta=candidate["points"] - baseline["points"],
                deltas=deltas, regressions=regressions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    passed = True
    try:
        baseline, candidate = load(args.baseline), load(args.candidate)
        for case in (False, True):
            report = compare(baseline[case], candidate[case])
            print(json.dumps(report, allow_nan=False))
            passed &= not report["regressions"]
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(f"cannot compare reference runs: {error}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
