from __future__ import annotations

import unittest

import torch

from dyffusion.rhythm_metrics import presence_metrics


class PresenceMetricsTest(unittest.TestCase):
    def test_perfect_ranking_has_unit_average_precision(self) -> None:
        probabilities = torch.tensor([[0.9, 0.8, 0.2, 0.1]])
        targets = torch.tensor([[True, True, False, False]])
        valid = torch.ones_like(targets)
        metrics = presence_metrics(probabilities, targets, valid, thresholds=[0.5], tolerances=[0])
        self.assertAlmostEqual(metrics["average_precision"], 1.0)
        self.assertAlmostEqual(metrics["strict_f1"], 1.0)

    def test_tolerance_uses_one_to_one_matching(self) -> None:
        probabilities = torch.tensor([[0.1, 0.9, 0.1]])
        targets = torch.tensor([[True, False, True]])
        valid = torch.ones_like(targets)
        metrics = presence_metrics(probabilities, targets, valid, thresholds=[0.5], tolerances=[1])
        self.assertAlmostEqual(metrics["tolerance_1_precision"], 1.0)
        self.assertAlmostEqual(metrics["tolerance_1_recall"], 0.5)
        self.assertAlmostEqual(metrics["tolerance_1_f1"], 2.0 / 3.0)

    def test_invalid_padding_is_ignored(self) -> None:
        probabilities = torch.tensor([[0.9, 0.9]])
        targets = torch.tensor([[True, False]])
        valid = torch.tensor([[True, False]])
        metrics = presence_metrics(probabilities, targets, valid, thresholds=[0.5], tolerances=[0])
        self.assertAlmostEqual(metrics["strict_precision"], 1.0)
        self.assertEqual(metrics["valid_ticks"], 1.0)

    def test_millisecond_tolerance_names_use_time_step(self) -> None:
        probabilities = torch.tensor([[0.9, 0.1, 0.1, 0.1, 0.1]])
        targets = torch.tensor([[False, False, False, False, True]])
        valid = torch.ones_like(targets, dtype=torch.bool)
        metrics = presence_metrics(
            probabilities,
            targets,
            valid,
            thresholds=[0.5],
            tolerances=[4],
            time_step_ms=5,
        )
        self.assertAlmostEqual(metrics["tolerance_20ms_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
