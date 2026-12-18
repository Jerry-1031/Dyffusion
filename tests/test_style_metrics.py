from __future__ import annotations

import unittest

from dyffusion.style_metrics import robust_scales, style_distance, style_features


class StyleMetricsTest(unittest.TestCase):
    def test_features_capture_layout_and_identical_distance_is_zero(self) -> None:
        events = [
            {"time_ms": 100, "side": "front", "type": "tap", "position": 1.0, "width": 1.0},
            {"time_ms": 100, "side": "left", "type": "chain", "position": 2.0, "width": 1.0},
            {
                "time_ms": 500,
                "side": "right",
                "type": "hold",
                "position": 3.0,
                "width": 2.0,
                "duration_ms": 600,
            },
        ]
        features = style_features(events, 2000)
        self.assertAlmostEqual(features["events_in_chords_ratio"], 2 / 3)
        self.assertAlmostEqual(features["type_hold_ratio"], 1 / 3)
        scales = robust_scales([features, {**features, "event_density": 2.0}])
        self.assertEqual(style_distance(features, features, scales), 0.0)


if __name__ == "__main__":
    unittest.main()
