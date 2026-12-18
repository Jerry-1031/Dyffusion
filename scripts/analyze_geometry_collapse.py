from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from dyffusion.rhythm_data import read_events, read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit generated geometry collapse.")
    parser.add_argument(
        "--pack", type=Path, default=Path("outputs/quality/blind_v11_vs_v2")
    )
    parser.add_argument(
        "--listening-set", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quality/geometry_collapse_audit.json")
    )
    return parser.parse_args()


def geometry_metrics(events: list[dict[str, Any]]) -> dict[str, float]:
    if not events:
        return {}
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
        "near_position_2_ratio": sum(abs(value - 2.0) <= 0.25 for value in positions)
        / len(events),
        "width_1_ratio": sum(abs(value - 1.0) < 0.05 for value in widths) / len(events),
        "position_std": statistics.pstdev(positions) if len(positions) > 1 else 0.0,
        "width_std": statistics.pstdev(widths) if len(widths) > 1 else 0.0,
        "exact_geometry_repeat_rate": repeated / max(1, transitions),
        "longest_exact_geometry_run": float(longest_run),
        "unique_position_count": float(len({round(value, 2) for value in positions})),
        "unique_width_count": float(len({round(value, 2) for value in widths})),
    }


def median_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: statistics.median(row[key] for row in rows) for key in rows[0]}


def main() -> int:
    args = parse_args()
    listening = json.loads(args.listening_set.read_text(encoding="utf-8"))
    assignments = json.loads((args.pack / "_private" / "assignments.json").read_text(encoding="utf-8"))[
        "assignments"
    ]
    by_cid = {row["cid"]: row for row in read_manifest(args.manifest)}
    source_rows = []
    model_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    details = []
    for blind_id, assignment in assignments.items():
        cid = assignment["cid"]
        source = geometry_metrics(read_events(Path(by_cid[cid]["events_path"]))["events"])
        source_rows.append(source)
        candidates = {}
        for candidate in ("A", "B"):
            payload = json.loads(
                (args.pack / "_private" / f"{blind_id}_{candidate}.json").read_text(encoding="utf-8")
            )
            metrics = geometry_metrics(payload["events"])
            model = assignment[candidate]
            model_rows[model].append(metrics)
            candidates[candidate] = {"model": model, **metrics}
        details.append({"blind_id": blind_id, "cid": cid, "source": source, "candidates": candidates})
    summary = {"source": median_metrics(source_rows)}
    summary.update({model: median_metrics(rows) for model, rows in model_rows.items()})
    payload = {"summary_medians": summary, "details": details}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
