from __future__ import annotations

import argparse
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from dyffusion.rhythm_data import read_events, read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit XML-left-boundary overlaps and short geometry patterns."
    )
    parser.add_argument(
        "--listening-set", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv"),
    )
    parser.add_argument("--compare", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/training/geometry_interaction_audit.json"),
    )
    return parser.parse_args()


def overlaps(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_start = float(left["position"])
    right_start = float(right["position"])
    left_end = left_start + float(left["width"])
    right_end = right_start + float(right["width"])
    return max(left_start, right_start) < min(left_end, right_end)


def ratio(numerator: int, denominator: int) -> float:
    return numerator / max(1, denominator)


def metrics(events: list[dict[str, Any]]) -> dict[str, float | int]:
    by_time_side: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    by_side: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_time_side[(int(event["time_ms"]), str(event["side"]))].append(event)
        by_side[str(event["side"])].append(event)

    simultaneous_pairs = simultaneous_overlaps = 0
    mixed_pairs = mixed_overlaps = 0
    for group in by_time_side.values():
        for left, right in itertools.combinations(group, 2):
            simultaneous_pairs += 1
            pair_overlaps = overlaps(left, right)
            simultaneous_overlaps += int(pair_overlaps)
            mixed_type = left["type"] != right["type"]
            mixed_pairs += int(mixed_type)
            mixed_overlaps += int(mixed_type and pair_overlaps)

    tap_hold_repeat_pairs = tap_hold_repeat_overlaps = 0
    sandwich_patterns = sandwich_overlaps = 0
    for side_events in by_side.values():
        ordered = sorted(
            side_events,
            key=lambda event: (
                int(event["time_ms"]),
                float(event["position"]),
                str(event["type"]),
            ),
        )
        for previous, current in zip(ordered, ordered[1:]):
            delta = int(current["time_ms"]) - int(previous["time_ms"])
            if (
                0 < delta <= 500
                and previous["type"] == current["type"]
                and current["type"] in {"tap", "hold"}
            ):
                tap_hold_repeat_pairs += 1
                tap_hold_repeat_overlaps += int(overlaps(previous, current))
        for earlier, middle, current in zip(ordered, ordered[1:], ordered[2:]):
            first_time = int(earlier["time_ms"])
            middle_time = int(middle["time_ms"])
            current_time = int(current["time_ms"])
            if (
                first_time < middle_time < current_time
                and current_time - first_time <= 1000
                and earlier["type"] == "chain"
                and middle["type"] != "chain"
                and current["type"] == "chain"
            ):
                sandwich_patterns += 1
                sandwich_overlaps += int(overlaps(earlier, current))

    return {
        "events": len(events),
        "simultaneous_same_side_pairs": simultaneous_pairs,
        "simultaneous_overlap_pairs": simultaneous_overlaps,
        "simultaneous_overlap_ratio": ratio(
            simultaneous_overlaps, simultaneous_pairs
        ),
        "mixed_type_simultaneous_pairs": mixed_pairs,
        "mixed_type_overlap_pairs": mixed_overlaps,
        "mixed_type_overlap_ratio": ratio(mixed_overlaps, mixed_pairs),
        "tap_hold_repeat_pairs_500ms": tap_hold_repeat_pairs,
        "tap_hold_repeat_overlap_pairs_500ms": tap_hold_repeat_overlaps,
        "tap_hold_repeat_overlap_ratio_500ms": ratio(
            tap_hold_repeat_overlaps, tap_hold_repeat_pairs
        ),
        "chain_sandwich_patterns_1000ms": sandwich_patterns,
        "chain_sandwich_overlap_patterns_1000ms": sandwich_overlaps,
        "chain_sandwich_overlap_ratio_1000ms": ratio(
            sandwich_overlaps, sandwich_patterns
        ),
    }


def median_profile(rows: list[dict[str, float | int]]) -> dict[str, float]:
    keys = (
        "simultaneous_overlap_ratio",
        "mixed_type_overlap_ratio",
        "tap_hold_repeat_overlap_ratio_500ms",
        "chain_sandwich_overlap_ratio_1000ms",
    )
    return {key: statistics.median(float(row[key]) for row in rows) for key in keys}


def main() -> int:
    args = parse_args()
    by_cid = {row["cid"]: row for row in read_manifest(args.manifest)}
    listening = json.loads(args.listening_set.read_text(encoding="utf-8"))
    selected_rows = [
        metrics(read_events(Path(by_cid[item["cid"]]["events_path"]))["events"])
        for item in listening["items"]
    ]
    report: dict[str, Any] = {
        "definitions": {
            "position": "XML left boundary",
            "overlap": "max(pos1,pos2) < min(pos1+wid1,pos2+wid2)",
            "tap_hold_repeat": "consecutive same-side same-type Tap or Hold events within 500 ms",
            "chain_sandwich": "same-side Chain/non-Chain/Chain within 1000 ms",
        },
        "selected_51_median": median_profile(selected_rows),
        "selected_chart_count": len(selected_rows),
        "comparisons": {},
    }
    for value in args.compare:
        label, separator, raw_path = value.partition("=")
        if not separator:
            raise ValueError(f"expected LABEL=PATH, got {value!r}")
        path = Path(raw_path)
        payload = (
            read_events(path)
            if path.suffix == ".gz"
            else json.loads(path.read_text(encoding="utf-8"))
        )
        report["comparisons"][label] = metrics(payload["events"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
