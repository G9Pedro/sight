"""Run the same Rust timing driver for still and video qualification."""
import json
import os
from pathlib import Path
import shutil
import subprocess


def build(root):
    binary = root / ("paired.exe" if os.name == "nt" else "paired")
    manifest = Path(__file__).resolve().parent / "driver" / "Cargo.toml"
    # Keep Cargo's build cache across runs, but give each trial group a private executable.
    run = subprocess.run(
        ["cargo", "build", "--manifest-path", manifest, "--release", "--locked",
         "--offline", "--quiet", "--message-format=json-render-diagnostics"],
        check=True, stdout=subprocess.PIPE, text=True, encoding="utf8",
    )
    artifacts = (json.loads(line) for line in run.stdout.splitlines())
    executable, = (row["executable"] for row in artifacts
                   if row["reason"] == "compiler-artifact" and row.get("executable"))
    shutil.copy2(executable, binary)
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
