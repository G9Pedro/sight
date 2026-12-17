import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import qualify_native


class QualificationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(baseline=root / "old", candidate=root / "new",
                                    video=root / "clip", out=root / "results", jobs=2, blocks=1)
        for f in (self.args.baseline, self.args.candidate, self.args.video):
            f.write_text(f.name)

    def exercise(self, code=0, mutate=False):
        def probe(cmd, **kwargs):
            if mutate:
                self.args.candidate.write_text("rebuilt")
            return SimpleNamespace(returncode=code if "compare_native.py" in cmd[1] else 0)

        # Keep platform.platform() and other consumers of subprocess unmocked.
        with patch.object(qualify_native, "subprocess", SimpleNamespace(run=probe)), contextlib.redirect_stdout(io.StringIO()):
            result = qualify_native.run(self.args)
        manifest = json.loads((self.args.out / "manifest.json").read_bytes())
        self.assertTrue(manifest["complete"])
        self.assertEqual(len(manifest["probes"]), 5)
        self.assertEqual(result, manifest["probesPassed"])
        return result

    def test_preserves_early_failure(self):
        self.assertFalse(self.exercise(code=1))
        with self.assertRaises(FileExistsError):
            qualify_native.run(self.args)

    def test_mixed_build_evidence_is_invalid(self):
        self.assertFalse(self.exercise(mutate=True))

    def test_control(self):
        self.assertTrue(self.exercise())
