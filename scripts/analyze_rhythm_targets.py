from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from dyffusion.rhythm_data import read_events, read_manifest


SIDES = ("front", "left", "right")
TYPES = ("tap", "hold", "chain")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze tick-level rhythm target imbalance.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v1\rhythm_manifest.csv"),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--ticks-per-beat", type=int, default=48)
    parser.add_argument("--planner-stride", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v1\rhythm_target_statistics.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [row for row in read_manifest(args.manifest) if row["split"] == args.split]
    side_positive = Counter()
    type_positive = Counter()
    event_count_distribution = Counter()
    positive_ticks = 0
    total_ticks = 0
    fine_offset_positive = Counter()
    for row in rows:
        payload = read_events(Path(row["events_path"]))
        offset = float(row["time_offset"])
        bpm = float(row["bpm"])
        chart_ticks: dict[int, dict[str, object]] = {}
        for event in payload["events"]:
            fine_tick = round((float(event["time_raw"]) - offset) * 4 * args.ticks_per_beat)
            tick, fine_offset = divmod(fine_tick, args.planner_stride)
            target = chart_ticks.setdefault(
                tick, {"count": 0, "sides": set(), "types": set(), "fine_offsets": set()}
            )
            target["count"] = int(target["count"]) + 1
            target["sides"].add(event["side"])
            target["types"].add(event["type"])
            target["fine_offsets"].add(fine_offset)
        positive_ticks += len(chart_ticks)
        fine_total_ticks = int(float(row["audio_duration_seconds"]) * bpm / 60 * args.ticks_per_beat)
        total_ticks += max(1, math.ceil(fine_total_ticks / args.planner_stride))
        for target in chart_ticks.values():
            event_count_distribution[min(7, int(target["count"]))] += 1
            side_positive.update(target["sides"])
            type_positive.update(target["types"])
            fine_offset_positive.update(target["fine_offsets"])

    def label_statistics(counter: Counter[str], labels: tuple[str, ...]) -> dict[str, object]:
        output = {}
        for label in labels:
            positives = counter[label]
            negatives = positive_ticks - positives
            raw_weight = negatives / max(1, positives)
            output[label] = {
                "positive_ticks": positives,
                "positive_rate_within_event_ticks": positives / max(1, positive_ticks),
                "neg_to_pos_ratio": raw_weight,
                "suggested_sqrt_pos_weight": max(1.0, raw_weight**0.5),
            }
        return output

    report = {
        "manifest": str(args.manifest.resolve()),
        "split": args.split,
        "charts": len(rows),
        "ticks_per_beat": args.ticks_per_beat,
        "planner_stride": args.planner_stride,
        "total_ticks": total_ticks,
        "positive_ticks": positive_ticks,
        "presence_positive_rate": positive_ticks / max(1, total_ticks),
        "event_count_distribution": dict(sorted(event_count_distribution.items())),
        "side": label_statistics(side_positive, SIDES),
        "type": label_statistics(type_positive, TYPES),
        "fine_offset_positive_rate_within_event_ticks": {
            str(offset): fine_offset_positive[offset] / max(1, positive_ticks)
            for offset in range(args.planner_stride)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
