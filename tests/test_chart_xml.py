from __future__ import annotations

import unittest
from xml.etree import ElementTree as ET

from dyffusion.chart_xml import build_chart_tree


class ChartXmlTest(unittest.TestCase):
    def test_zero_duration_hold_stays_hold_and_sub(self) -> None:
        payload = {
            "chart_context": {
                "map_path": "test",
                "map_id": "_map_test",
                "bar_per_min": 45.0,
                "time_offset": 0.0,
                "left_region": "PAD",
                "right_region": "MIXER",
            },
            "events": [
                {
                    "tick_48": 192,
                    "tick_residual_48": 0.0,
                    "side": "left",
                    "type": "hold",
                    "position": 0.0,
                    "width": 1.0,
                    "duration_ticks_48": 0,
                    "duration_residual_48": 0.0,
                }
            ],
        }
        root = build_chart_tree(payload).getroot()
        assets = root.findall("./m_notesLeft/m_notes/CMapNoteAsset")
        self.assertEqual([asset.findtext("m_type") for asset in assets], ["HOLD", "SUB"])
        self.assertEqual([asset.findtext("m_time") for asset in assets], ["1", "1"])
        self.assertEqual(assets[0].findtext("m_subId"), "1")
        self.assertEqual(assets[1].findtext("m_subId"), "-1")

    def test_region_violation_is_rejected(self) -> None:
        payload = {
            "chart_context": {
                "bar_per_min": 45.0,
                "time_offset": 0.0,
                "left_region": "MIXER",
                "right_region": "PAD",
            },
            "events": [
                {"time_raw": 1.0, "side": "left", "type": "tap", "position": 0.0, "width": 1.0}
            ],
        }
        with self.assertRaises(ValueError):
            build_chart_tree(payload)

    def test_generated_millisecond_event_converts_back_to_xml_time(self) -> None:
        payload = {
            "chart_context": {
                "bar_per_min": 41.25,
                "base_bpm": 165.0,
                "time_offset": -0.125,
                "left_region": "PAD",
                "right_region": "PAD",
            },
            "events": [
                {
                    "time_ms": 545,
                    "side": "front",
                    "type": "tap",
                    "position": 1.0,
                    "width": 1.0,
                }
            ],
        }
        asset = build_chart_tree(payload).getroot().find("./m_notes/m_notes/CMapNoteAsset")
        self.assertIsNotNone(asset)
        self.assertAlmostEqual(float(asset.findtext("m_time")), 0.2496875)


if __name__ == "__main__":
    unittest.main()
