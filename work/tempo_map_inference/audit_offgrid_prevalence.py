"""Audit how often Dynamite chart times miss the fixed base-BPM 1/48 grid."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_MANIFEST = Path(r"D:\Dyffusion\processed\v1\rhythm_manifest.csv")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "offgrid_audit"
RESIDUAL_THRESHOLDS = (0.01, 0.05, 0.10, 0.20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_payload(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q)) if len(values) else 0.0


def summarize_residuals(residuals: np.ndarray, prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {
        f"{prefix}count": int(len(residuals)),
        f"{prefix}max_abs_residual_tick": float(residuals.max()) if len(residuals) else 0.0,
        f"{prefix}p50_abs_residual_tick": quantile(residuals, 0.50),
        f"{prefix}p95_abs_residual_tick": quantile(residuals, 0.95),
        f"{prefix}p99_abs_residual_tick": quantile(residuals, 0.99),
    }
    for threshold in RESIDUAL_THRESHOLDS:
        label = str(threshold).replace(".", "p")
        count = int(np.count_nonzero(residuals > threshold))
        result[f"{prefix}offgrid_count_gt_{label}"] = count
        result[f"{prefix}offgrid_fraction_gt_{label}"] = (
            count / len(residuals) if len(residuals) else 0.0
        )
    return result


def phase_adjusted_residuals(raw_times: np.ndarray) -> tuple[np.ndarray, float, float]:
    if not len(raw_times):
        return np.array([], dtype=np.float64), 0.0, 0.0
    phases = np.mod(raw_times * 192.0, 1.0)
    vectors = np.exp(2j * np.pi * phases)
    phase = float(np.angle(np.mean(vectors)) / (2 * np.pi) % 1.0)
    concentration = float(abs(np.mean(vectors)))
    adjusted = np.abs((phases - phase + 0.5) % 1.0 - 0.5)
    return adjusted, phase, concentration


def harmonic_phase_metrics(raw_times: np.ndarray, maximum_harmonic: int = 12) -> dict[str, Any]:
    if not len(raw_times):
        return {
            "best_phase_harmonic": 1,
            "best_phase_harmonic_concentration": 0.0,
            "phase_harmonic_concentrations": "",
        }
    phases = np.mod(raw_times * 192.0, 1.0)
    concentrations = np.array(
        [
            abs(np.mean(np.exp(2j * np.pi * harmonic * phases)))
            for harmonic in range(1, maximum_harmonic + 1)
        ],
        dtype=np.float64,
    )
    best = int(np.argmax(concentrations))
    return {
        "best_phase_harmonic": best + 1,
        "best_phase_harmonic_concentration": float(concentrations[best]),
        "phase_harmonic_concentrations": ";".join(
            f"{value:.6f}" for value in concentrations
        ),
    }


def classify(unique_summary: dict[str, Any]) -> dict[str, bool]:
    count = int(unique_summary["phase_adjusted_unique_offgrid_count_gt_0p1"])
    fraction = float(unique_summary["phase_adjusted_unique_offgrid_fraction_gt_0p1"])
    strong = count >= 50 and fraction >= 0.20
    harmonic_concentration = float(unique_summary["best_phase_harmonic_concentration"])
    return {
        "noticeable_offgrid": count >= 20 and fraction >= 0.05,
        "strong_offgrid": strong,
        "likely_variable_grid": strong and harmonic_concentration < 0.80,
    }


def chart_row(row: dict[str, str], payload: dict[str, Any]) -> tuple[dict[str, Any], dict[float, float]]:
    residuals = np.array(
        [abs(float(event.get("tick_residual_48", 0.0))) for event in payload["events"]],
        dtype=np.float64,
    )
    unique_by_time: dict[float, float] = {}
    for event in payload["events"]:
        raw_time = round(float(event["time_raw"]), 9)
        residual = abs(float(event.get("tick_residual_48", 0.0)))
        unique_by_time[raw_time] = max(unique_by_time.get(raw_time, 0.0), residual)
    unique_residuals = np.array(list(unique_by_time.values()), dtype=np.float64)
    unique_raw_times = np.array(list(unique_by_time), dtype=np.float64)
    adjusted_event_residuals, phase, concentration = phase_adjusted_residuals(
        np.array([float(event["time_raw"]) for event in payload["events"]], dtype=np.float64)
    )
    adjusted_unique_residuals, _, _ = phase_adjusted_residuals(unique_raw_times)
    result: dict[str, Any] = {
        "song_id": row["song_id"],
        "cid": row["cid"],
        "split": row["split"],
        "music_title": row["music_title"],
        "difficulty_name": row["difficulty_name"],
        "difficulty_value": row["difficulty_value"],
        "event_count": int(row["event_count"]),
        "base_bpm": float(row["bpm"]),
        "events_path": row["events_path"],
        "dominant_grid_phase_tick": phase,
        "grid_phase_concentration": concentration,
    }
    result.update(summarize_residuals(residuals, "event_"))
    result.update(summarize_residuals(unique_residuals, "unique_"))
    result.update(summarize_residuals(adjusted_event_residuals, "phase_adjusted_event_"))
    result.update(summarize_residuals(adjusted_unique_residuals, "phase_adjusted_unique_"))
    result.update(harmonic_phase_metrics(unique_raw_times))
    result.update(classify(result))
    return result, unique_by_time


def song_rows(
    charts: list[dict[str, Any]],
    unique_times_by_song: dict[str, dict[float, float]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chart in charts:
        grouped[chart["song_id"]].append(chart)
    result = []
    for song_id, song_charts in grouped.items():
        raw_times = np.array(list(unique_times_by_song[song_id]), dtype=np.float64)
        residuals = np.array(list(unique_times_by_song[song_id].values()), dtype=np.float64)
        adjusted_residuals, phase, concentration = phase_adjusted_residuals(raw_times)
        row: dict[str, Any] = {
            "song_id": song_id,
            "music_title": song_charts[0]["music_title"],
            "split": song_charts[0]["split"],
            "chart_count": len(song_charts),
            "base_bpms": ";".join(
                str(value) for value in sorted({chart["base_bpm"] for chart in song_charts})
            ),
            "cids": ";".join(chart["cid"] for chart in song_charts),
            "dominant_grid_phase_tick": phase,
            "grid_phase_concentration": concentration,
        }
        row.update(summarize_residuals(residuals, "unique_"))
        row.update(summarize_residuals(adjusted_residuals, "phase_adjusted_unique_"))
        row.update(harmonic_phase_metrics(raw_times))
        row.update(classify(row))
        result.append(row)
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prevalence(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    count = sum(bool(row[field]) for row in rows)
    return {
        "count": count,
        "total": len(rows),
        "fraction": count / len(rows) if rows else 0.0,
        "percent": 100.0 * count / len(rows) if rows else 0.0,
    }


def sensitivity(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    result = []
    for residual_threshold in RESIDUAL_THRESHOLDS:
        label = str(residual_threshold).replace(".", "p")
        fraction_field = f"{prefix}offgrid_fraction_gt_{label}"
        count_field = f"{prefix}offgrid_count_gt_{label}"
        for minimum_fraction in (0.01, 0.05, 0.10, 0.20, 0.50):
            minimum_count = 20
            count = sum(
                int(row[count_field]) >= minimum_count
                and float(row[fraction_field]) >= minimum_fraction
                for row in rows
            )
            result.append(
                {
                    "residual_threshold_tick": residual_threshold,
                    "minimum_offgrid_count": minimum_count,
                    "minimum_offgrid_fraction": minimum_fraction,
                    "matched": count,
                    "total": len(rows),
                    "percent": 100.0 * count / len(rows) if rows else 0.0,
                }
            )
    return result


def distribution(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    values = np.array([float(row[field]) for row in rows], dtype=np.float64)
    return {
        "min": float(values.min()),
        "p50": quantile(values, 0.50),
        "p75": quantile(values, 0.75),
        "p90": quantile(values, 0.90),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
        "max": float(values.max()),
    }


def near_grid_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = np.array([float(row[field]) for row in rows], dtype=np.float64)
    return {
        "exact_zero": int(np.count_nonzero(values == 0)),
        "exact_zero_percent": float(100 * np.mean(values == 0)),
        "at_most_1_percent": int(np.count_nonzero(values <= 0.01)),
        "at_most_1_percent_percent": float(100 * np.mean(values <= 0.01)),
        "at_most_5_percent": int(np.count_nonzero(values <= 0.05)),
        "at_most_5_percent_percent": float(100 * np.mean(values <= 0.05)),
        "over_20_percent": int(np.count_nonzero(values > 0.20)),
        "over_20_percent_percent": float(100 * np.mean(values > 0.20)),
        "over_50_percent": int(np.count_nonzero(values > 0.50)),
        "over_50_percent_percent": float(100 * np.mean(values > 0.50)),
    }


def harmonic_sensitivity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for maximum_concentration in (0.60, 0.70, 0.80, 0.90, 0.95):
        count = sum(
            bool(row["strong_offgrid"])
            and float(row["best_phase_harmonic_concentration"]) < maximum_concentration
            for row in rows
        )
        result.append(
            {
                "requires_strong_offgrid": True,
                "maximum_best_harmonic_concentration": maximum_concentration,
                "matched": count,
                "total": len(rows),
                "percent": 100.0 * count / len(rows) if rows else 0.0,
            }
        )
    return result


def split_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["split"]].append(row)
    return [
        {
            "split": split,
            "total": len(split_rows),
            "noticeable": prevalence(split_rows, "noticeable_offgrid"),
            "strong": prevalence(split_rows, "strong_offgrid"),
            "likely_variable_grid": prevalence(split_rows, "likely_variable_grid"),
        }
        for split, split_rows in sorted(grouped.items())
    ]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(args.manifest)
    charts = []
    unique_times_by_song: dict[str, dict[float, float]] = defaultdict(dict)
    for index, row in enumerate(manifest, start=1):
        payload = read_payload(Path(row["events_path"]))
        chart, unique_by_time = chart_row(row, payload)
        charts.append(chart)
        song_times = unique_times_by_song[row["song_id"]]
        for raw_time, residual in unique_by_time.items():
            song_times[raw_time] = max(song_times.get(raw_time, 0.0), residual)
        if index % 500 == 0:
            print(json.dumps({"processed": index, "charts": len(manifest)}), flush=True)

    songs = song_rows(charts, unique_times_by_song)
    charts.sort(
        key=lambda row: (
            row["phase_adjusted_unique_offgrid_fraction_gt_0p1"],
            row["phase_adjusted_unique_offgrid_count_gt_0p1"],
        ),
        reverse=True,
    )
    songs.sort(
        key=lambda row: (
            row["phase_adjusted_unique_offgrid_fraction_gt_0p1"],
            row["phase_adjusted_unique_offgrid_count_gt_0p1"],
        ),
        reverse=True,
    )
    chart_sensitivity = sensitivity(charts, "phase_adjusted_unique_")
    song_sensitivity = sensitivity(songs, "phase_adjusted_unique_")
    report = {
        "manifest": str(args.manifest.resolve()),
        "definition": {
            "residual": "abs(time_raw * 192 - round(time_raw * 192))",
            "phase_adjusted_residual": (
                "circular distance after subtracting the chart/song dominant 1/48-grid phase"
            ),
            "unit": "1/48-beat tick",
            "unique_time": "same m_time across notes counts once",
            "noticeable_offgrid": (
                "after phase adjustment: at least 20 unique times and at least 5% over 0.1 tick"
            ),
            "strong_offgrid": (
                "after phase adjustment: at least 50 unique times and at least 20% over 0.1 tick"
            ),
        },
        "charts": len(charts),
        "songs": len(songs),
        "chart_prevalence": {
            "noticeable": prevalence(charts, "noticeable_offgrid"),
            "strong": prevalence(charts, "strong_offgrid"),
        },
        "song_prevalence": {
            "noticeable": prevalence(songs, "noticeable_offgrid"),
            "strong": prevalence(songs, "strong_offgrid"),
            "likely_variable_grid": prevalence(songs, "likely_variable_grid"),
        },
        "chart_likely_variable_grid": prevalence(charts, "likely_variable_grid"),
        "chart_split_summary": split_summary(charts),
        "harmonic_definition": (
            "strong off-grid plus best circular phase concentration across harmonics 1-12 below 0.80"
        ),
        "chart_harmonic_threshold_sensitivity": harmonic_sensitivity(charts),
        "song_harmonic_threshold_sensitivity": harmonic_sensitivity(songs),
        "chart_phase_adjusted_offgrid_fraction_gt_0p1_distribution": distribution(
            charts, "phase_adjusted_unique_offgrid_fraction_gt_0p1"
        ),
        "song_phase_adjusted_offgrid_fraction_gt_0p1_distribution": distribution(
            songs, "phase_adjusted_unique_offgrid_fraction_gt_0p1"
        ),
        "chart_near_grid_summary": near_grid_summary(
            charts, "phase_adjusted_unique_offgrid_fraction_gt_0p1"
        ),
        "song_near_grid_summary": near_grid_summary(
            songs, "phase_adjusted_unique_offgrid_fraction_gt_0p1"
        ),
        "known_sample": next(
            row for row in charts if row["cid"] == "6674c204f0680b773ec07ea6"
        ),
        "top_20_songs": songs[:20],
    }
    write_csv(args.output / "chart_offgrid_audit.csv", charts)
    write_csv(args.output / "song_offgrid_audit.csv", songs)
    write_csv(
        args.output / "noticeable_offgrid_charts.csv",
        [row for row in charts if row["noticeable_offgrid"]],
    )
    write_csv(
        args.output / "strong_offgrid_charts.csv",
        [row for row in charts if row["strong_offgrid"]],
    )
    write_csv(
        args.output / "noticeable_offgrid_songs.csv",
        [row for row in songs if row["noticeable_offgrid"]],
    )
    write_csv(
        args.output / "strong_offgrid_songs.csv",
        [row for row in songs if row["strong_offgrid"]],
    )
    write_csv(
        args.output / "likely_variable_charts.csv",
        [row for row in charts if row["likely_variable_grid"]],
    )
    write_csv(
        args.output / "likely_variable_songs.csv",
        [row for row in songs if row["likely_variable_grid"]],
    )
    write_csv(args.output / "chart_threshold_sensitivity.csv", chart_sensitivity)
    write_csv(args.output / "song_threshold_sensitivity.csv", song_sensitivity)
    (args.output / "offgrid_prevalence_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
