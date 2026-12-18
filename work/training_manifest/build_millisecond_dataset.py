"""Build an integer-millisecond timing dataset from processed v1 events."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


DEFAULT_SOURCE = Path(r"D:\Dyffusion\processed\v1")
DEFAULT_OUTPUT = Path(r"D:\Dyffusion\processed\v2_ms")
VERSION = "2.0.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert canonical chart timing to integer milliseconds.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_payload(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def write_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))


def exact_time_ms(time_raw: float, time_offset: float, bpm: float) -> Decimal:
    return (
        (Decimal(str(time_raw)) - Decimal(str(time_offset)))
        * Decimal(240000)
        / Decimal(str(bpm))
    )


def exact_duration_ms(duration_raw: float, bpm: float) -> Decimal:
    return Decimal(str(duration_raw)) * Decimal(240000) / Decimal(str(bpm))


def round_ms(value: Decimal) -> int:
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def convert_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    context = dict(payload["chart_context"])
    bpm = float(context["bpm"])
    offset = float(context["time_offset"])
    converted_events = []
    maximum_error = Decimal(0)
    submillisecond_values = 0
    times_by_side: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    negative_time_events = 0
    for event in payload["events"]:
        exact_ms = exact_time_ms(event["time_raw"], offset, bpm)
        time_ms = round_ms(exact_ms)
        error = abs(exact_ms - Decimal(time_ms))
        maximum_error = max(maximum_error, error)
        submillisecond_values += int(error != 0)
        negative_time_events += int(time_ms < 0)
        times_by_side[event["side"]][time_ms].add(str(event["time_raw"]))
        converted = {
            "time_ms": time_ms,
            "side": event["side"],
            "type": event["type"],
            "position": event["position"],
            "width": event["width"],
            "source_time_raw": event["time_raw"],
        }
        if event["type"] == "hold":
            duration_exact = exact_duration_ms(event["duration_raw"], bpm)
            duration_ms = round_ms(duration_exact)
            duration_error = abs(duration_exact - Decimal(duration_ms))
            maximum_error = max(maximum_error, duration_error)
            submillisecond_values += int(duration_error != 0)
            converted["duration_ms"] = duration_ms
            converted["source_duration_raw"] = event["duration_raw"]
        converted_events.append(converted)

    merged_distinct_times = sum(
        len(raw_times) - 1
        for side_times in times_by_side.values()
        for raw_times in side_times.values()
        if len(raw_times) > 1
    )
    context.pop("max_tick_quantization_error", None)
    context["base_bpm"] = context.pop("bpm")
    context["timing_unit"] = "millisecond"
    context["rounding"] = "ROUND_HALF_UP"
    context["max_ms_rounding_error"] = float(maximum_error)
    output = {
        "dataset_version": VERSION,
        "song_id": payload["song_id"],
        "cid": payload["cid"],
        "metadata": payload["metadata"],
        "chart_context": context,
        "split": payload["split"],
        "events": converted_events,
    }
    statistics = {
        "max_ms_rounding_error": float(maximum_error),
        "submillisecond_value_count": submillisecond_values,
        "distinct_time_merge_count": merged_distinct_times,
        "negative_time_event_count": negative_time_events,
    }
    return output, statistics


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(source / "train_manifest.csv")
    converted_rows = []
    statistics_by_cid = {}
    totals = Counter()
    maximum_error = 0.0
    for index, row in enumerate(manifest, start=1):
        payload = read_payload(Path(row["events_path"]))
        converted, statistics = convert_payload(payload)
        events_path = output / "events" / row["cid"][:2] / f"{row['cid']}.json.gz"
        write_payload(events_path, converted)
        statistics_by_cid[row["cid"]] = statistics
        output_row = dict(row)
        output_row["dataset_version"] = VERSION
        output_row["events_path"] = str(events_path)
        output_row["timing_unit"] = "millisecond"
        output_row.update(statistics)
        converted_rows.append(output_row)
        maximum_error = max(maximum_error, statistics["max_ms_rounding_error"])
        totals.update({key: int(value) for key, value in statistics.items() if key.endswith("_count")})
        if index % 500 == 0:
            print(json.dumps({"processed": index, "charts": len(manifest)}), flush=True)

    extra_columns = [
        "timing_unit",
        "max_ms_rounding_error",
        "submillisecond_value_count",
        "distinct_time_merge_count",
        "negative_time_event_count",
    ]
    columns = list(manifest[0]) + [column for column in extra_columns if column not in manifest[0]]
    write_csv(output / "train_manifest.csv", converted_rows, columns)

    rhythm_rows = read_csv(source / "rhythm_manifest.csv")
    converted_by_cid = {row["cid"]: row for row in converted_rows}
    converted_rhythm_rows = []
    for row in rhythm_rows:
        converted = dict(row)
        converted.update(
            {
                key: converted_by_cid[row["cid"]][key]
                for key in ("dataset_version", "events_path", *extra_columns)
            }
        )
        converted_rhythm_rows.append(converted)
    rhythm_columns = list(rhythm_rows[0]) + [
        column for column in extra_columns if column not in rhythm_rows[0]
    ]
    write_csv(output / "rhythm_manifest.csv", converted_rhythm_rows, rhythm_columns)

    chart_rows = read_csv(source / "chart_manifest.csv")
    converted_chart_rows = []
    for row in chart_rows:
        converted = dict(row)
        converted["dataset_version"] = VERSION
        if row["cid"] in converted_by_cid:
            converted.update(
                {
                    key: converted_by_cid[row["cid"]][key]
                    for key in ("events_path", *extra_columns)
                }
            )
        else:
            converted.update({column: "" for column in extra_columns})
        converted_chart_rows.append(converted)
    chart_columns = list(chart_rows[0]) + [
        column for column in extra_columns if column not in chart_rows[0]
    ]
    write_csv(output / "chart_manifest.csv", converted_chart_rows, chart_columns)

    for name in ("excluded_charts.csv", "rhythm_excluded_charts.csv"):
        source_path = source / name
        if source_path.exists():
            shutil.copy2(source_path, output / name)

    summary = {
        "dataset_version": VERSION,
        "source_dataset": str(source),
        "output_dataset": str(output),
        "timing_unit": "millisecond",
        "rounding": "ROUND_HALF_UP",
        "charts": len(converted_rows),
        "rhythm_charts": len(converted_rhythm_rows),
        "maximum_rounding_error_ms": maximum_error,
        **dict(totals),
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
