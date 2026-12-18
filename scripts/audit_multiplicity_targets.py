from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from dyffusion.rhythm_data import read_events, read_manifest


SIDES = ("front", "left", "right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit 5 ms total and per-side multiplicity targets.")
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument("--class-cap", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/training/multiplicity_target_audit.json")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.class_cap < 2:
        raise ValueError("class cap must be at least 2")
    total_counts: Counter[int] = Counter()
    side_counts = {side: Counter() for side in SIDES}
    total_fine_slots = 0
    rows = read_manifest(args.manifest)
    for row in rows:
        events = read_events(Path(row["events_path"]))["events"]
        by_fine: Counter[int] = Counter()
        by_fine_side = {side: Counter() for side in SIDES}
        for event in events:
            fine = int(event["time_ms"]) // 5
            by_fine[fine] += 1
            by_fine_side[str(event["side"])][fine] += 1
        fine_slots = math.ceil(float(row["audio_duration_seconds"]) * 1000 / 5)
        total_fine_slots += fine_slots
        total_counts[0] += fine_slots - len(by_fine)
        for value in by_fine.values():
            total_counts[min(args.class_cap, value)] += 1
        for side in SIDES:
            side_counts[side][0] += fine_slots - len(by_fine_side[side])
            for value in by_fine_side[side].values():
                side_counts[side][min(args.class_cap, value)] += 1

    def report(counter: Counter[int]) -> dict[str, object]:
        positive = sum(value for key, value in counter.items() if key > 0)
        return {
            "counts": {str(key): counter[key] for key in range(args.class_cap + 1)},
            "all_ratios": {
                str(key): counter[key] / total_fine_slots for key in range(args.class_cap + 1)
            },
            "positive_ratios": {
                str(key): counter[key] / max(1, positive)
                for key in range(1, args.class_cap + 1)
            },
        }

    output = {
        "charts": len(rows),
        "fine_bin_ms": 5,
        "class_cap": args.class_cap,
        "total_fine_slots": total_fine_slots,
        "total_multiplicity": report(total_counts),
        "side_multiplicity": {side: report(counter) for side, counter in side_counts.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(output, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
