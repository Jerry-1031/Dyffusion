from __future__ import annotations

import argparse
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from dyffusion.rhythm_data import read_events, read_manifest


SIDES = ("front", "left", "right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit position repetition and type blockiness.")
    parser.add_argument(
        "--listening-set", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument("--compare", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quality/pattern_repetition_audit.json")
    )
    return parser.parse_args()


def runs(values: list[Any]) -> list[int]:
    if not values:
        return []
    output: list[int] = []
    length = 1
    for previous, current in zip(values, values[1:]):
        if current == previous:
            length += 1
        else:
            output.append(length)
            length = 1
    output.append(length)
    return output


def timed_runs(events: list[dict[str, Any]]) -> list[tuple[int, int]]:
    if not events:
        return []
    output: list[tuple[int, int]] = []
    length = 1
    start = int(events[0]["time_ms"])
    previous_type = events[0]["type"]
    previous_time = start
    for event in events[1:]:
        current_type = event["type"]
        current_time = int(event["time_ms"])
        if current_type == previous_type:
            length += 1
        else:
            output.append((length, previous_time - start))
            length = 1
            start = current_time
            previous_type = current_type
        previous_time = current_time
    output.append((length, previous_time - start))
    return output


def metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    by_side: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_time: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_side[str(event["side"])].append(event)
        by_time[int(event["time_ms"])].append(event)

    side_metrics = {}
    all_exact = all_near = all_transitions = 0
    all_tap_hold_runs: list[int] = []
    all_tap_hold_timed_runs: list[tuple[int, int]] = []
    for side in SIDES:
        ordered = sorted(
            by_side[side], key=lambda event: (int(event["time_ms"]), float(event["position"]))
        )
        positions = [round(float(event["position"]), 1) for event in ordered]
        transitions = len(positions) - 1
        exact = sum(abs(left - right) < 0.05 for left, right in zip(positions, positions[1:]))
        near = sum(abs(left - right) <= 0.25 for left, right in zip(positions, positions[1:]))
        position_runs = runs(positions)
        tap_hold_events = [event for event in ordered if event["type"] in {"tap", "hold"}]
        tap_hold_types = [str(event["type"]) for event in tap_hold_events]
        tap_hold_runs = runs(tap_hold_types)
        tap_hold_timed_runs = timed_runs(tap_hold_events)
        all_exact += exact
        all_near += near
        all_transitions += max(0, transitions)
        all_tap_hold_runs.extend(tap_hold_runs)
        all_tap_hold_timed_runs.extend(tap_hold_timed_runs)
        side_metrics[side] = {
            "events": len(ordered),
            "exact_position_repeat_rate": exact / max(1, transitions),
            "near_position_repeat_rate": near / max(1, transitions),
            "longest_exact_position_run": max(position_runs, default=0),
            "tap_hold_events": len(tap_hold_types),
            "longest_tap_hold_type_run": max(tap_hold_runs, default=0),
            "tap_hold_switch_rate": sum(
                left != right for left, right in zip(tap_hold_types, tap_hold_types[1:])
            )
            / max(1, len(tap_hold_types) - 1),
            "longest_tap_hold_run_duration_ms": max(
                (duration for _, duration in tap_hold_timed_runs), default=0
            ),
            "tap_hold_events_in_4_plus_runs_ratio": sum(
                length for length in tap_hold_runs if length >= 4
            )
            / max(1, len(tap_hold_types)),
        }

    chord_pairs = cross_side_pairs = exact_pairs = exact_cross_side_pairs = 0
    chord_groups = same_position_groups = 0
    for group in by_time.values():
        if len(group) <= 1:
            continue
        chord_groups += 1
        all_same_position = len({round(float(event["position"]), 1) for event in group}) == 1
        same_position_groups += all_same_position
        for left, right in itertools.combinations(group, 2):
            chord_pairs += 1
            cross_side = left["side"] != right["side"]
            cross_side_pairs += cross_side
            exact = abs(float(left["position"]) - float(right["position"])) < 0.05
            exact_pairs += exact
            exact_cross_side_pairs += exact and cross_side

    return {
        "events": len(events),
        "exact_position_repeat_rate": all_exact / max(1, all_transitions),
        "near_position_repeat_rate": all_near / max(1, all_transitions),
        "longest_tap_hold_type_run": max(all_tap_hold_runs, default=0),
        "longest_tap_hold_run_duration_ms": max(
            (duration for _, duration in all_tap_hold_timed_runs), default=0
        ),
        "tap_hold_events_in_4_plus_runs_ratio": sum(
            length for length in all_tap_hold_runs if length >= 4
        )
        / max(1, sum(all_tap_hold_runs)),
        "chord_same_position_pair_ratio": exact_pairs / max(1, chord_pairs),
        "cross_side_chord_same_position_pair_ratio": exact_cross_side_pairs
        / max(1, cross_side_pairs),
        "chord_all_same_position_group_ratio": same_position_groups / max(1, chord_groups),
        "sides": side_metrics,
    }


def median_profile(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = (
        "exact_position_repeat_rate",
        "near_position_repeat_rate",
        "longest_tap_hold_type_run",
        "longest_tap_hold_run_duration_ms",
        "tap_hold_events_in_4_plus_runs_ratio",
        "chord_same_position_pair_ratio",
        "cross_side_chord_same_position_pair_ratio",
        "chord_all_same_position_group_ratio",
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
        "selected_51_median": median_profile(selected_rows),
        "selected_chart_count": len(selected_rows),
        "comparisons": {},
    }
    for value in args.compare:
        label, separator, raw_path = value.partition("=")
        if not separator:
            raise ValueError(f"expected LABEL=PATH, got {value!r}")
        path = Path(raw_path)
        payload = read_events(path) if path.suffix == ".gz" else json.loads(path.read_text("utf-8"))
        report["comparisons"][label] = metrics(payload["events"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
