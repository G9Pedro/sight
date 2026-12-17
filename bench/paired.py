"""Run the same Rust timing driver for still and video qualification."""
import json
import os
from pathlib import Path
import subprocess


def build(root):
    binary = root / ("paired.exe" if os.name == "nt" else "paired")
    source = Path(__file__).with_suffix(".rs")
    subprocess.run(["rustc", "--edition=2021", "-O", source, "-o", binary], check=True)
    return binary


def trials(driver, binaries, root, jobs, blocks, options):
    cmd = [driver, *binaries, root, str(jobs), str(blocks), *options]
    run = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    rows = run.stdout.splitlines()
    for i, (line, expected) in enumerate(zip(rows, [0, 1, 1, 0] * blocks, strict=True)):
        row = json.loads(line)
        if row["trial"] != i or row["side"] != expected or not row["seconds"] > 0:
            raise ValueError("Invalid timing record")
        yield i, expected, root / str(i), row["seconds"]
