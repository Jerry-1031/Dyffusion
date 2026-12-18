from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from dyffusion.rhythm_data import read_events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare chart geometry across event files.")
    parser.add_argument("files", nargs="+", help="LABEL=PATH entries (.json or .json.gz)")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def geometry_metrics(events: list[dict[str, Any]]) -> dict[str, float | int]:
    positions = [float(event["position"]) for event in events]
    widths = [float(event["width"]) for event in events]
    by_side: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_side[str(event["side"])].append(event)

    repeated = transitions = 0
    longest_run = 1
    for side_events in by_side.values():
        side_events.sort(key=lambda event: int(event["time_ms"]))
        run = 1
        for left, right in zip(side_events, side_events[1:]):
            transitions += 1
            same = (
                abs(float(left["position"]) - float(right["position"])) < 0.05
                and abs(float(left["width"]) - float(right["width"])) < 0.05
            )
            if same:
                repeated += 1
                run += 1
                longest_run = max(longest_run, run)
            else:
                run = 1

    return {
        "event_count": len(events),
        "position_min": min(positions),
        "position_max": max(positions),
        "position_std": statistics.pstdev(positions),
        "near_position_2_ratio": sum(abs(value - 2.0) <= 0.25 for value in positions)
        / len(positions),
        "unique_position_count": len(set(positions)),
        "width_min": min(widths),
        "width_max": max(widths),
        "width_std": statistics.pstdev(widths),
        "width_1_ratio": sum(abs(value - 1.0) < 0.05 for value in widths) / len(widths),
        "unique_width_count": len(set(widths)),
        "exact_geometry_repeat_rate": repeated / max(1, transitions),
        "longest_exact_geometry_run": longest_run,
    }


def main() -> int:
    args = parse_args()
    report: dict[str, dict[str, float | int]] = {}
    for value in args.files:
        label, separator, raw_path = value.partition("=")
        if not separator or not label or not raw_path:
            raise ValueError(f"expected LABEL=PATH, got {value!r}")
        path = Path(raw_path)
        payload = read_events(path) if path.suffix == ".gz" else json.loads(path.read_text("utf-8"))
        report[label] = geometry_metrics(payload["events"])

    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
