import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from reference import HOLDOUT, PANELS, STEP_MM, align, check, read_reconstruction, rig, surface


class ReferenceTest(unittest.TestCase):
    def test_ignored_quality_flag_cannot_be_scored_as_ultra(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            for reported in ({}, {"denseQuality": "draft"}):
                result = {"frame": "local", "runtime": {"geometrySource": "stereo", **reported}}
                (out / "result.json").write_text(json.dumps(result))
                with self.assertRaisesRegex(ValueError, "Requested ultra"):
                    read_reconstruction(out, expected_quality="ultra")

    def test_pose_alignment_cannot_fit_away_held_out_errors(self):
        truth = rig()
        r = Rotation.from_rotvec([0.4, -1.7, 0.1]).as_matrix()
        shift = np.array([0.1, 0.5, -0.2])
        poses = {i: (r @ c + shift, r @ q) for i, (c, q) in truth.items()}
        for i in HOLDOUT:
            poses[i][0][0] += 0.01
        result, _ = align(poses, truth, True)
        self.assertAlmostEqual(result["centerRmseMm"], 10)
        self.assertAlmostEqual(result["rotationMedianDeg"], 0)
        del poses[HOLDOUT[0]]
        with self.assertRaises(ValueError):
            align(poses, truth, True)

    def test_metric_scale_is_not_refitted(self):
        truth = rig()
        poses = {i: (2 * c, r) for i, (c, r) in truth.items()}
        self.assertGreater(align(poses, truth, True)[0]["centerRmseMm"], 100)
        self.assertAlmostEqual(align(poses, truth, False)[0]["centerRmseMm"], 0)

    def test_sparse_or_flattened_panels_fail_even_with_good_point_distances(self):
        pose = {"centerRmseMm": 0, "rotationMedianDeg": 0}
        centers = np.array([[x, 0, z] for x, z in PANELS])
        sparse = surface(centers)
        self.assertEqual(sparse["p90Mm"], 0)
        with self.assertRaisesRegex(ValueError, "F1"):
            check(pose | sparse)
        x, y = np.meshgrid(np.linspace(-0.14, 0.14, 57), np.linspace(-0.36, 0.36, 145))
        patch = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        panels = centers[:, None, :] + patch
        check(pose | surface(panels.reshape(-1, 3)))
        panels[1, :, 2] = panels[0, :, 2]
        flat = surface(panels.reshape(-1, 3))
        self.assertAlmostEqual(flat["stepErrorMm"], STEP_MM)
        with self.assertRaisesRegex(ValueError, "stepErrorMm"):
            check(pose | flat)
