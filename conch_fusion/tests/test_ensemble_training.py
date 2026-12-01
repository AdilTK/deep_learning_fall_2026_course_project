"""Regression tests for validation-only ensemble selection."""

import unittest

import numpy as np

from pathology_vqa.five_view_training import select_mixture


class EnsembleSelectionTests(unittest.TestCase):
    def test_ties_prefer_no_temperature_scaling_and_equal_weights(self) -> None:
        logits = np.zeros((3, 2), np.float32)
        targets = np.array([0, 1, -1])
        self.assertEqual(
            select_mixture(logits, logits, targets, [0.5, 1.0, 2.0], [0.4, 0.5, 0.6]),
            (1.0, 1.0, 0.5, 1),
        )

    def test_weight_grid_rewards_the_stronger_component(self) -> None:
        first = np.array([[4, 0], [0, 4]], dtype=np.float32)
        second = first[:, ::-1]
        selected = select_mixture(first, second, np.array([0, 1]), [1.0], [0.4, 0.5, 0.6, 1.0])
        self.assertEqual(selected, (1.0, 1.0, 0.6, 2))

    def test_calibration_requires_at_least_one_covered_answer(self) -> None:
        scores = np.zeros((2, 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "in-vocabulary"):
            select_mixture(scores, scores, np.array([-1, -1]), [1.0], [0.5])
