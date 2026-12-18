from __future__ import annotations

import unittest

from dyffusion.count_prior import count_prior_features, predict_count_prior


class CountPriorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.row = {
            "audio_duration_seconds": "120",
            "difficulty_class": "4",
            "difficulty_value": "12",
            "r_value_training": "11.8",
            "is_ranked": "true",
            "left_region": "PAD",
            "right_region": "MIXER",
        }

    def test_feature_schema_is_stable(self) -> None:
        values = count_prior_features(self.row)
        self.assertEqual(len(values), 17)
        self.assertEqual(sum(values[5:11]), 1.0)
        self.assertEqual(sum(values[11:14]), 1.0)
        self.assertEqual(sum(values[14:17]), 1.0)

    def test_intercept_only_prediction(self) -> None:
        coefficients = [0.0] * 17
        coefficients[0] = 3.0
        self.assertEqual(
            predict_count_prior(self.row, coefficients, 1.0),
            round(__import__("math").expm1(3.0)),
        )


if __name__ == "__main__":
    unittest.main()
