"""Checks of the context-window analysis (no torch needed)."""
import unittest

import numpy as np

import helpers  # noqa: F401  (puts scripts/ on the path)
from common import scores
from context_study import macro_f1_rows, paired_bootstrap


class ContextStudyTest(unittest.TestCase):
    def test_macro_f1_rows_matches_scores(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 2, size=60)
        predictions = rng.integers(0, 2, size=(4, 60))
        predictions[3] = 0  # never predicts metonymic: its metonymic F1 must be 0
        expected = [scores(labels, row)["macro_f1"] for row in predictions]
        np.testing.assert_allclose(macro_f1_rows(labels, predictions), expected)

    def test_paired_bootstrap(self):
        rng = np.random.default_rng(1)
        labels = rng.integers(0, 2, size=200)
        groups = np.repeat(np.arange(40), 5)
        noisy = np.where(rng.random((3, 200)) < 0.3, 1 - labels, labels)
        same = paired_bootstrap(labels, groups, noisy, noisy, n_samples=200)
        self.assertEqual(same[0], 0.0)
        self.assertEqual((same[1], same[2]), (0.0, 0.0))
        better = paired_bootstrap(labels, groups, noisy, np.tile(labels, (3, 1)), n_samples=200)
        self.assertGreater(better[0], 0)
        self.assertGreater(better[1], 0)  # perfect predictions beat noisy ones in every draw
        self.assertEqual(better[3], 1.0)


if __name__ == "__main__":
    unittest.main()
