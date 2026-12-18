from __future__ import annotations

import json
import math
from pathlib import Path

from dyffusion.rhythm_data import read_events, read_manifest


def main() -> int:
    rows = read_manifest(Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv"))
    position_min = math.inf
    position_max = -math.inf
    width_min = math.inf
    width_max = -math.inf
    position_outside = 0
    width_outside = 0
    position_non_tenth = 0
    width_non_tenth = 0
    event_count = 0
    for row in rows:
        for event in read_events(Path(row["events_path"]))["events"]:
            position = float(event["position"])
            width = float(event["width"])
            event_count += 1
            position_min = min(position_min, position)
            position_max = max(position_max, position)
            width_min = min(width_min, width)
            width_max = max(width_max, width)
            position_outside += not -1.5 <= position <= 5.5
            width_outside += not 0.1 <= width <= 8.0
            position_non_tenth += abs(position * 10 - round(position * 10)) > 1e-6
            width_non_tenth += abs(width * 10 - round(width * 10)) > 1e-6
    payload = {
        "charts": len(rows),
        "events": event_count,
        "position": {
            "minimum": position_min,
            "maximum": position_max,
            "outside_minus1_5_to_5_5": position_outside,
            "non_tenth_values": position_non_tenth,
        },
        "width": {
            "minimum": width_min,
            "maximum": width_max,
            "outside_0_1_to_8": width_outside,
            "non_tenth_values": width_non_tenth,
        },
    }
    output = Path("outputs/training/geometry_range_audit.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
