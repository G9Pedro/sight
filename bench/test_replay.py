"""Mutation checks for the release comparators. No reconstruction or network required."""

import copy
import unittest

import detail_replay
import metrology_replay
import reference


class DetailReplayTest(unittest.TestCase):
    def setUp(self):
        metrics = dict(precision=0.95, recall=0.95, f1=0.95)
        scores = dict(registered=len(reference.rig()), scored=len(reference.HOLDOUT),
                      centerRmseMm=0.1, rotationMedianDeg=0.01, points=100,
                      p90Mm=1.5, stepErrorMm=0.1)
        for key in ("at5mm", "at12.7mm", "at25.4mm"):
            scores[key] = metrics.copy()
        self.old = dict(seed=73, degraded=False, size=[1024, 768], quality="ultra", sight=scores)
        self.new = copy.deepcopy(self.old)

    def test_more_vertices_cannot_hide_lost_detail(self):
        self.new["sight"]["points"] *= 2
        self.new["sight"]["at5mm"]["recall"] -= 0.01
        self.assertEqual(detail_replay.compare(self.old, self.new)["regressions"], ["at5mm.recall"])

    def test_small_step_regression_inside_absolute_limits(self):
        self.new["sight"]["stepErrorMm"] += 0.001
        self.assertEqual(detail_replay.compare(self.old, self.new)["regressions"], ["stepErrorMm"])

    def test_invalid_or_unmatched_comparisons_are_refused(self):
        for field, value in (("quality", "draft"), ("seed", 589), ("degraded", True)):
            with self.assertRaises(ValueError):
                detail_replay.compare(self.old, {**self.new, field: value})
        for field, value in (("registered", 0), ("p90Mm", float("nan"))):
            with self.assertRaises(ValueError):
                detail_replay.compare(self.old, {**self.new, "sight": {**self.new["sight"], field: value}})


class MetrologyReplayTest(unittest.TestCase):
    def setUp(self):
        measure = dict(subInchReady=False,
                       subInch=dict(withheld="length checks: 0 independent held-out checks; 5 are needed"))
        self.old = dict(fixtureSha="a", cloudSha="b", trialsSha="c",
                        crossMedia=dict(n=96, medianMm=4, p90Mm=10, maxMm=13, withinInch=96, twoSigma=91),
                        controls=dict(clean=dict(measure=measure, explain=measure)),
                        cad=dict(coverage=[{"5": 0.8}], stepComplete=True, dxfComplete=True, stepErrorMm=0.2))
        self.new = copy.deepcopy(self.old)
        self.assertEqual(list(metrology_replay.regressions(self.new, self.old)), [])

    def test_readiness_needs_checks_and_a_sound_fit(self):
        blocked = dict(subInchReady=False, subInch=dict(withheld="the fit does not support a claim"))
        claimed = dict(subInchReady=True, subInch=dict(verdict="provisional"))
        for measure in (blocked, claimed):
            self.new["controls"]["clean"] = dict(measure=measure, explain=measure)
            self.assertEqual(list(metrology_replay.regressions(self.new, self.old)), ["clean readiness"])
        self.assertTrue(metrology_replay.withheld_as_expected("one_ray", blocked))
        self.assertFalse(metrology_replay.withheld_as_expected("one_ray", self.old["controls"]["clean"]["measure"]))

    def test_missing_controls_and_calibration_loss_fail(self):
        self.new["controls"].clear()
        self.new["crossMedia"]["twoSigma"] -= 1
        self.assertCountEqual(metrology_replay.regressions(self.new, self.old), ["twoSigma", "control set"])

    def test_unchanged_step_cannot_hide_missing_surface(self):
        self.new["cad"]["coverage"][0]["5"] = 0.2
        self.assertEqual(list(metrology_replay.regressions(self.new, self.old)), ["panel 1 recall at 5 mm"])

    def test_outline_overreach_and_extra_planes_fail_even_with_perfect_recall(self):
        self.old["cad"].update(planes=4, silhouette=dict(precision=1., recall=.9, iou=.9))
        self.new["cad"].update(planes=5, silhouette=dict(precision=.95, recall=1., iou=.95))
        self.assertCountEqual(metrology_replay.regressions(self.new, self.old),
                              ["silhouette precision", "plane count"])

    def test_holes_and_duplicates_do_not_inflate_silhouette_coverage(self):
        def box(width, height):
            return [[-width, -height, 0], [width, -height, 0], [width, height, 0], [-width, height, 0]]

        outline = {"outer": box(.65, .4), "holes": []}
        plane = {"outline3d": outline}
        full = metrology_replay.silhouette([plane], lambda p: p)
        self.assertEqual(full["recall"], 1.)
        self.assertLess(full["precision"], .9)
        self.assertEqual(full, metrology_replay.silhouette([plane, plane], lambda p: p))
        outline["holes"].append(box(.4, .39))
        self.assertLess(metrology_replay.silhouette([plane], lambda p: p)["recall"], .5)

    def test_different_cloud_cannot_be_compared(self):
        self.new["cloudSha"] = "other"
        with self.assertRaisesRegex(ValueError, "cloudSha"):
            list(metrology_replay.regressions(self.new, self.old))
