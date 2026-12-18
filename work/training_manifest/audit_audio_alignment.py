"""Compare possible Dynamix m_timeOffset interpretations against audio duration."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
from collections import Counter
from pathlib import Path


DEFAULT_DATASET = Path(r"D:\Dyffusion\processed\v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    with (dataset / "train_manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))

    formulas = {
        "seconds_plus": lambda base, offset, bpm: base + offset,
        "seconds_minus": lambda base, offset, bpm: base - offset,
        "milliseconds_plus": lambda base, offset, bpm: base + offset / 1000.0,
        "milliseconds_minus": lambda base, offset, bpm: base - offset / 1000.0,
        "bars_plus": lambda base, offset, bpm: base + offset * 240.0 / bpm,
        "bars_minus": lambda base, offset, bpm: base - offset * 240.0 / bpm,
        "ignore_offset": lambda base, offset, bpm: base,
    }
    coverage = {name: [] for name in formulas}
    best_formula_counts = Counter()
    ambiguous = 0
    chart_rows = []
    for index, row in enumerate(manifest, 1):
        bpm = float(row["bpm"])
        offset = float(row["time_offset"])
        duration = float(row["audio_duration_seconds"])
        with gzip.open(row["events_path"], "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        raw_times = [float(event["time_raw"]) for event in payload["events"]]
        if not raw_times or bpm <= 0 or duration <= 0:
            continue
        base_times = [time * 240.0 / bpm for time in raw_times]
        scores = {}
        for name, formula in formulas.items():
            mapped = [formula(base, offset, bpm) for base in base_times]
            in_range = sum(-0.25 <= time <= duration + 0.25 for time in mapped)
            score = in_range / len(mapped)
            scores[name] = score
            coverage[name].append(score)
        best_score = max(scores.values())
        best_names = sorted(name for name, score in scores.items() if abs(score - best_score) <= 1e-12)
        if len(best_names) > 1:
            ambiguous += 1
        for name in best_names:
            best_formula_counts[name] += 1 / len(best_names)
        chart_rows.append(
            {
                "song_id": row["song_id"],
                "cid": row["cid"],
                "music_title": row["music_title"],
                "bpm": bpm,
                "time_offset": offset,
                "audio_duration_seconds": duration,
                "first_base_second": min(base_times),
                "last_base_second": max(base_times),
                "best_score": best_score,
                "best_formulas": best_names,
                **{f"coverage_{name}": score for name, score in scores.items()},
            }
        )
        if index % 500 == 0:
            print(f"audited {index}/{len(manifest)}", flush=True)

    summary = {
        "dataset": str(dataset),
        "charts": len(chart_rows),
        "ambiguous_best_formula_charts": ambiguous,
        "best_formula_weighted_counts": dict(best_formula_counts),
        "formulas": {},
    }
    for name, values in coverage.items():
        summary["formulas"][name] = {
            "mean_event_coverage": statistics.fmean(values),
            "median_chart_coverage": statistics.median(values),
            "p05_chart_coverage": percentile(values, 0.05),
            "charts_at_least_99_percent": sum(value >= 0.99 for value in values),
            "charts_at_100_percent": sum(value >= 1.0 for value in values),
        }

    columns = list(chart_rows[0]) if chart_rows else []
    with (dataset / "audio_alignment_audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in chart_rows:
            encoded = dict(row)
            encoded["best_formulas"] = json.dumps(row["best_formulas"], ensure_ascii=False)
            writer.writerow(encoded)
    (dataset / "audio_alignment_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
