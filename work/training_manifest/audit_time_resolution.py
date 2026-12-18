"""Audit how well candidate beat grids represent raw Dynamix XML times."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path


DEFAULT_DATASET = Path(r"D:\Dyffusion\processed\v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[48, 96, 192, 384, 768])
    return parser.parse_args()


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, round((len(sorted_values) - 1) * fraction))
    return sorted_values[index]


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    with (dataset / "train_manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))

    errors = {resolution: [] for resolution in args.resolutions}
    exact_charts = {resolution: 0 for resolution in args.resolutions}
    value_count = 0
    for index, row in enumerate(manifest, 1):
        with gzip.open(row["events_path"], "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        values = []
        for event in payload["events"]:
            values.append(float(event["time_raw"]))
            if event["type"] == "hold":
                values.append(float(event["duration_raw"]))
        value_count += len(values)
        for resolution in args.resolutions:
            ticks_per_bar = resolution * 4
            chart_errors = [abs(value * ticks_per_bar - round(value * ticks_per_bar)) for value in values]
            errors[resolution].extend(chart_errors)
            if all(error <= 1e-9 for error in chart_errors):
                exact_charts[resolution] += 1
        if index % 500 == 0:
            print(f"audited {index}/{len(manifest)}", flush=True)

    report = {
        "dataset": str(dataset),
        "charts": len(manifest),
        "time_and_duration_values": value_count,
        "resolutions": {},
    }
    for resolution in args.resolutions:
        values = sorted(errors[resolution])
        report["resolutions"][str(resolution)] = {
            "ticks_per_beat": resolution,
            "ticks_per_bar": resolution * 4,
            "exact_values": sum(value <= 1e-9 for value in values),
            "exact_value_ratio": sum(value <= 1e-9 for value in values) / len(values),
            "exact_charts": exact_charts[resolution],
            "exact_chart_ratio": exact_charts[resolution] / len(manifest),
            "mean_tick_error": sum(values) / len(values),
            "p99_tick_error": percentile(values, 0.99),
            "max_tick_error": max(values, default=0.0),
        }
    output = dataset / "time_resolution_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
