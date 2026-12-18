from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dyffusion.rhythm_data import read_events, read_manifest


SIDES = ("front", "left", "right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit width and simultaneous-note conventions.")
    parser.add_argument(
        "--listening-set", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument("--compare", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quality/selected_layout_conventions.json")
    )
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower = int(index)
    upper = min(len(ordered) - 1, lower + 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def width_summary(events: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    output: dict[str, dict[str, float | int]] = {}
    for side in SIDES:
        values = [float(event["width"]) for event in events if event["side"] == side]
        counts = Counter(values)
        mode, mode_count = counts.most_common(1)[0]
        output[side] = {
            "count": len(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "mode": mode,
            "mode_ratio": mode_count / len(values),
            "p10": percentile(values, 0.10),
            "p90": percentile(values, 0.90),
            "width_1_ratio": counts[1.0] / len(values),
            "width_2_ratio": counts[2.0] / len(values),
            "visual_normalized_median": statistics.median(
                value if side == "front" else value / 2 for value in values
            ),
        }
    return output


def chord_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        groups[int(event["time_ms"])].append(event)

    size_counts: Counter[str] = Counter()
    side_sets: Counter[str] = Counter()
    chord_groups = cross_side_groups = same_side_groups = events_in_chords = 0
    for group in groups.values():
        size = len(group)
        size_counts[str(size) if size < 5 else "5+"] += 1
        if size <= 1:
            continue
        chord_groups += 1
        events_in_chords += size
        sides = sorted({str(event["side"]) for event in group}, key=SIDES.index)
        side_sets["+".join(sides)] += 1
        if len(sides) > 1:
            cross_side_groups += 1
        else:
            same_side_groups += 1

    total_groups = len(groups)
    return {
        "event_count": len(events),
        "distinct_time_count": total_groups,
        "group_size_counts": dict(sorted(size_counts.items())),
        "group_size_ratios": {
            key: value / total_groups for key, value in sorted(size_counts.items())
        },
        "events_in_chords_ratio": events_in_chords / len(events),
        "chord_group_ratio": chord_groups / total_groups,
        "cross_side_chord_ratio": cross_side_groups / max(1, chord_groups),
        "same_side_chord_ratio": same_side_groups / max(1, chord_groups),
        "chord_side_sets": dict(side_sets.most_common()),
    }


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {"widths": width_summary(events), "chords": chord_summary(events)}


def main() -> int:
    args = parse_args()
    listening = json.loads(args.listening_set.read_text(encoding="utf-8"))
    by_cid = {row["cid"]: row for row in read_manifest(args.manifest)}
    selected_events = [
        event
        for item in listening["items"]
        for event in read_events(Path(by_cid[item["cid"]]["events_path"]))["events"]
    ]
    report = {"selected_51": summarize(selected_events)}
    for value in args.compare:
        label, separator, raw_path = value.partition("=")
        if not separator:
            raise ValueError(f"expected LABEL=PATH, got {value!r}")
        path = Path(raw_path)
        payload = read_events(path) if path.suffix == ".gz" else json.loads(path.read_text("utf-8"))
        report[label] = summarize(payload["events"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
