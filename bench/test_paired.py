"""Exercise the real process driver using a tiny deterministic stand-in CLI."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import paired


STUB = r"""
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    let out = std::path::Path::new(args.last().unwrap());
    assert_eq!(args[1], "auto");
    assert_eq!(std::env::var("SIGHT_THREADS").unwrap(), "3");
    assert_eq!(std::env::var("RAYON_NUM_THREADS").unwrap(), "3");
    if args[2] == "--fail" { std::process::exit(5); }
    if args[2] == "--missing" { return; }
    std::fs::create_dir(out).unwrap();
    let path = std::env::var_os("PATH").unwrap();
    let isolated = std::path::Path::new(&path) == out.parent().unwrap().join("no-tools");
    std::fs::write(out.join("result.json"), isolated.to_string()).unwrap();
}
"""


class PairedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.driver = paired.build(cls.root)
        stub = cls.root / "stub.rs"
        stub.write_text(STUB)
        suffix = ".exe" if os.name == "nt" else ""
        cls.bins = [cls.root / (s + suffix) for s in ("before", "after")]
        subprocess.run(["rustc", stub, "-o", cls.bins[0]], check=True)
        shutil.copy2(*cls.bins)

    def test_repeat_build_is_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            second = paired.build(Path(tmp))
            self.assertEqual(second.parent, Path(tmp))
            self.assertFalse(second.samefile(self.driver))
            self.assertEqual(second.read_bytes(), self.driver.read_bytes())

    def test_order_and_tool_isolation(self):
        root = self.root / "trial outputs"
        rows = list(paired.trials(self.driver, self.bins, root, 3, 2, ["--input", "x"]))
        self.assertEqual([row[1] for row in rows], [0, 1, 1, 0] * 2)
        for _, side, out, _ in rows:
            self.assertEqual(json.loads((out / "result.json").read_bytes()), bool(side))

    def test_missing_or_failed_output_stops_comparison(self):
        for option in ("--missing", "--fail", "--out", "--device=cpu"):
            root = self.root / option
            with self.assertRaises(subprocess.CalledProcessError):
                list(paired.trials(self.driver, self.bins, root, 3, 1, [option]))
