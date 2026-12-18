import unittest

import numpy as np

from infer_tempo_map import (
    canonicalize_bpm,
    evaluate_beats_with_shift_search,
    octave_relative_error,
)
from audit_offgrid_prevalence import harmonic_phase_metrics, phase_adjusted_residuals


class TempoInferenceTest(unittest.TestCase):
    def test_canonical_bpm_range(self) -> None:
        values = canonicalize_bpm(np.array([55.0, 80.0, 210.0, 260.0, 300.0]))
        np.testing.assert_allclose(values, [220.0, 160.0, 210.0, 130.0, 150.0])
        self.assertTrue(np.all(values >= 120))
        self.assertTrue(np.all(values < 240))

    def test_octave_error_accepts_half_and_double(self) -> None:
        error = octave_relative_error(
            np.array([80.0, 260.0, 150.0]),
            np.array([160.0, 130.0, 300.0]),
        )
        np.testing.assert_allclose(error, 0)

    def test_constant_shift_search(self) -> None:
        truth = np.arange(0, 5000, 500, dtype=np.float64)
        predicted = truth + 73
        report = evaluate_beats_with_shift_search(predicted, truth, maximum_shift_ms=100)
        self.assertEqual(report["additional_reference_shift_ms"], 73)
        self.assertEqual(report["f1_at_35ms"], 1.0)

    def test_phase_adjustment_accepts_shifted_fixed_grid(self) -> None:
        raw_times = np.arange(100, dtype=np.float64) / 192.0 + 0.00075
        residuals, phase, concentration = phase_adjusted_residuals(raw_times)
        self.assertAlmostEqual(phase, 0.144, places=9)
        self.assertGreater(concentration, 0.999999)
        self.assertLess(float(np.max(residuals)), 1e-10)

    def test_harmonics_recognize_stable_finer_grid(self) -> None:
        raw_times = np.arange(200, dtype=np.float64) / (192.0 * 2) + 0.001
        metrics = harmonic_phase_metrics(raw_times)
        self.assertEqual(metrics["best_phase_harmonic"], 2)
        self.assertGreater(metrics["best_phase_harmonic_concentration"], 0.999999)


if __name__ == "__main__":
    unittest.main()
