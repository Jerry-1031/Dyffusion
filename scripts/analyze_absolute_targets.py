from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit fixed-millisecond planner targets.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v2_ms\rhythm_manifest.csv"),
    )
    parser.add_argument(
        "--variable-songs",
        type=Path,
        default=Path(
            r"work\tempo_map_inference\output\offgrid_audit\likely_variable_songs.csv"
        ),
    )
    parser.add_argument("--coarse-bin-ms", type=int, default=20)
    parser.add_argument("--fine-bin-ms", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v2_ms\absolute_target_statistics.json"),
    )
    return parser.parse_args()


def read_events(path: Path) -> list[dict[str, object]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)["events"]


def main() -> int:
    args = parse_args()
    if args.coarse_bin_ms % args.fine_bin_ms:
        raise ValueError("coarse-bin-ms must be divisible by fine-bin-ms")
    with args.variable_songs.open("r", encoding="utf-8-sig", newline="") as handle:
        variable_songs = {row["song_id"] for row in csv.DictReader(handle)}
    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    split_charts: Counter[str] = Counter()
    split_candidate_charts: Counter[str] = Counter()
    count_histogram: Counter[int] = Counter()
    fine_offset_positive_bins: Counter[int] = Counter()
    side_positive_bins: Counter[str] = Counter()
    type_positive_bins: Counter[str] = Counter()
    total_bins = 0
    positive_bins = 0
    semantic_events = 0
    max_events_per_bin = 0
    max_event_bins: list[dict[str, object]] = []
    hold_durations: list[int] = []
    max_events_in_window = 0
    max_window_examples: list[dict[str, object]] = []
    charts_over_512_events_in_window = 0
    position_min = math.inf
    position_max = -math.inf
    width_min = math.inf
    width_max = -math.inf

    for row in rows:
        split_charts[row["split"]] += 1
        if row["song_id"] in variable_songs:
            split_candidate_charts[row["split"]] += 1
        total_bins += math.ceil(float(row["audio_duration_seconds"]) * 1000 / args.coarse_bin_ms)
        grouped: dict[int, list[dict[str, object]]] = {}
        events_in_chart = read_events(Path(row["events_path"]))
        times = [int(event["time_ms"]) for event in events_in_chart]
        left = 0
        chart_max_window = 0
        for right, time_ms in enumerate(times):
            while time_ms - times[left] >= 8000:
                left += 1
            chart_max_window = max(chart_max_window, right - left + 1)
        if chart_max_window > 512:
            charts_over_512_events_in_window += 1
        if chart_max_window > max_events_in_window:
            max_events_in_window = chart_max_window
            max_window_examples = [{"cid": row["cid"], "count": chart_max_window}]
        elif chart_max_window == max_events_in_window:
            max_window_examples.append({"cid": row["cid"], "count": chart_max_window})
        for event in events_in_chart:
            position = float(event["position"])
            width = float(event["width"])
            position_min = min(position_min, position)
            position_max = max(position_max, position)
            width_min = min(width_min, width)
            width_max = max(width_max, width)
            if event["type"] == "hold":
                hold_durations.append(int(event["duration_ms"]))
            grouped.setdefault(int(event["time_ms"]) // args.coarse_bin_ms, []).append(event)
        positive_bins += len(grouped)
        for bin_index, events in grouped.items():
            count = len(events)
            semantic_events += count
            count_histogram[count] += 1
            if count > max_events_per_bin:
                max_events_per_bin = count
                max_event_bins = [{"cid": row["cid"], "bin_index": bin_index, "count": count}]
            elif count == max_events_per_bin:
                max_event_bins.append({"cid": row["cid"], "bin_index": bin_index, "count": count})
            for offset in {
                (int(event["time_ms"]) % args.coarse_bin_ms) // args.fine_bin_ms
                for event in events
            }:
                fine_offset_positive_bins[offset] += 1
            for side in {str(event["side"]) for event in events}:
                side_positive_bins[side] += 1
            for note_type in {str(event["type"]) for event in events}:
                type_positive_bins[note_type] += 1

    report = {
        "manifest": str(args.manifest.resolve()),
        "coarse_bin_ms": args.coarse_bin_ms,
        "fine_bin_ms": args.fine_bin_ms,
        "charts": len(rows),
        "songs": len({row["song_id"] for row in rows}),
        "split_charts": dict(split_charts),
        "variable_candidate_songs": len(variable_songs),
        "split_variable_candidate_charts_song_propagated": dict(split_candidate_charts),
        "total_audio_bins": total_bins,
        "positive_bins": positive_bins,
        "positive_bin_rate": positive_bins / total_bins,
        "semantic_events": semantic_events,
        "max_events_per_bin": max_events_per_bin,
        "max_event_bins": max_event_bins,
        "event_count_histogram": {str(key): value for key, value in sorted(count_histogram.items())},
        "side_positive_bins": dict(side_positive_bins),
        "type_positive_bins": dict(type_positive_bins),
        "fine_offset_positive_bins": {
            str(key): value for key, value in sorted(fine_offset_positive_bins.items())
        },
        "eight_second_window": {
            "max_events": max_events_in_window,
            "max_examples": max_window_examples,
            "charts_over_512_events": charts_over_512_events_in_window,
        },
        "hold_duration_ms": {
            "count": len(hold_durations),
            "max": max(hold_durations, default=0),
            "p50": float(np.percentile(hold_durations, 50)) if hold_durations else 0,
            "p95": float(np.percentile(hold_durations, 95)) if hold_durations else 0,
            "p99": float(np.percentile(hold_durations, 99)) if hold_durations else 0,
            "over_60000": sum(value > 60000 for value in hold_durations),
        },
        "geometry": {
            "position_min": position_min,
            "position_max": position_max,
            "width_min": width_min,
            "width_max": width_max,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
