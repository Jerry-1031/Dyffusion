from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from analyze_layout_conventions import summarize
from dyffusion.rhythm_data import read_events, read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize generated layout probes against sources.")
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--extra", action="append", type=Path, default=[])
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def compact(summary: dict[str, Any]) -> dict[str, float | int]:
    chords = summary["chords"]
    widths = summary["widths"]
    size_counts = chords["group_size_counts"]
    return {
        "event_count": chords["event_count"],
        "events_in_chords_ratio": chords["events_in_chords_ratio"],
        "cross_side_chord_ratio": chords["cross_side_chord_ratio"],
        "groups_3_plus": sum(
            value for key, value in size_counts.items() if key in {"3", "4", "5+"}
        ),
        "front_width_median": widths["front"]["median"],
        "left_width_median": widths["left"]["median"],
        "right_width_median": widths["right"]["median"],
    }


def distribution(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [float(row[key]) for row in rows]
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def main() -> int:
    args = parse_args()
    by_cid = {row["cid"]: row for row in read_manifest(args.manifest)}
    paths = sorted(args.probe_dir.glob("*.json")) + args.extra
    rows = []
    for path in paths:
        generated_payload = json.loads(path.read_text(encoding="utf-8"))
        cid = generated_payload["cid"]
        manifest_row = by_cid[cid]
        generated = compact(summarize(generated_payload["events"]))
        source = compact(summarize(read_events(Path(manifest_row["events_path"]))["events"]))
        generated_types: dict[str, int] = generated_payload["generated_type_counts"]
        generated["front_hold_count"] = sum(
            event["side"] == "front" and event["type"] == "hold"
            for event in generated_payload["events"]
        )
        rows.append(
            {
                "cid": cid,
                "music_title": generated_payload["music_title"],
                "split": generated_payload["split"],
                "left_region": manifest_row["left_region"],
                "right_region": manifest_row["right_region"],
                "generated_game_notes": generated_payload["generated_game_note_count"],
                "generated_hold_count": generated_types["hold"],
                "generated": generated,
                "source": source,
            }
        )

    generated_rows = [row["generated"] for row in rows]
    source_rows = [row["source"] for row in rows]
    keys = ("events_in_chords_ratio", "cross_side_chord_ratio", "groups_3_plus")
    report = {
        "checkpoint": json.loads(paths[0].read_text(encoding="utf-8"))["checkpoint"],
        "chart_count": len(rows),
        "distribution": {
            key: {
                "generated": distribution(generated_rows, key),
                "source": distribution(source_rows, key),
            }
            for key in keys
        },
        "charts": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")

    lines = [
        "# v15 layout probe",
        "",
        "Generated values are not expected to reproduce the source chart. Ranges show whether layout varies by song.",
        "",
        "| Chart | Regions | Chord events gen/src | Cross-side chord gen/src | 3+ groups gen/src | Front Hold | Width medians F/L/R |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        generated = row["generated"]
        source = row["source"]
        lines.append(
            f"| {row['music_title']} | {row['left_region']}/{row['right_region']} | "
            f"{generated['events_in_chords_ratio']:.1%}/{source['events_in_chords_ratio']:.1%} | "
            f"{generated['cross_side_chord_ratio']:.1%}/{source['cross_side_chord_ratio']:.1%} | "
            f"{generated['groups_3_plus']}/{source['groups_3_plus']} | "
            f"{generated['front_hold_count']} | "
            f"{generated['front_width_median']:.1f}/{generated['left_width_median']:.1f}/{generated['right_width_median']:.1f} |"
        )
    lines.extend(["", "## Distribution", ""])
    for key in keys:
        generated = report["distribution"][key]["generated"]
        source = report["distribution"][key]["source"]
        lines.append(
            f"- `{key}` generated min/median/max: {generated['min']:.4f}/{generated['median']:.4f}/{generated['max']:.4f}; "
            f"source: {source['min']:.4f}/{source['median']:.4f}/{source['max']:.4f}."
        )
    args.report.write_text("\n".join(lines) + "\n", "utf-8")
    print(json.dumps({"charts": len(rows), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
