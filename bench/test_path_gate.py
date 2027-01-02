import unittest

from path_gate import backward_steps, drive, judge


def cameras(depths):
    return [{"id": f"drive-f_{i:04d}", "center": [0, 0, z], "qxyzw": [0, 0, 0, 1]} for i, z in enumerate(depths)]


class PathGateTest(unittest.TestCase):
    def test_counts_steps_against_the_drive(self):
        truth = drive(0.8, 8)
        self.assertEqual(backward_steps(cameras(truth[:, 2]), truth), 0)
        folded = cameras([0, 1, 2, 0.5, 1.5, 2.5, 1, 2])
        self.assertEqual(backward_steps(folded[::-1], truth), 2)

    def test_verdict_must_match_the_truth(self):
        blocked, clean = {"blockers": ["foldedPath"]}, {"blockers": []}
        self.assertTrue(judge(3, blocked))
        self.assertFalse(judge(3, clean))
        self.assertTrue(judge(0, clean))
        self.assertFalse(judge(0, blocked))


if __name__ == "__main__":
    unittest.main()
