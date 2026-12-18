from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from dyffusion.rhythm_data import read_events, read_manifest


SIDES = ("front", "left", "right")
REGIONS = ("PAD", "MIXER", "MULTI")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Region-conditioned chords, pure-side passages and side bursts."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv"),
    )
    parser.add_argument(
        "--listening-set",
        type=Path,
        default=Path("outputs/quality/listening_set.json"),
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Compare a generated JSON sidecar containing an events list.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/training/region_layout_pattern_audit.json"),
    )
    return parser.parse_args()


def ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / max(1.0, float(denominator))


def multiplicity_bucket(value: int) -> str:
    return str(value) if value < 5 else "5+"


def same_side_bucket(value: int) -> str:
    return str(value) if value < 3 else "3+"


def quantiles(values: list[int]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p10": None, "p25": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = round((len(ordered) - 1) * fraction)
        return float(ordered[index])

    return {
        "median": float(statistics.median(ordered)),
        "p10": percentile(0.10),
        "p25": percentile(0.25),
    }


def normalize_regions(regions: dict[str, str]) -> dict[str, str]:
    result = {"left": regions.get("left", "PAD"), "right": regions.get("right", "PAD")}
    if any(value not in REGIONS for value in result.values()):
        raise ValueError(f"Unexpected Region values: {result}")
    return result


def chart_observations(
    events: list[dict[str, Any]], regions: dict[str, str]
) -> dict[str, Any]:
    regions = normalize_regions(regions)
    by_time: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_time[int(event["time_ms"])].append(event)
    groups = sorted(by_time.items())

    multiplicity = Counter()
    layouts = Counter()
    chord_events = 0
    side_stats = {
        region: {
            "active_onsets": 0,
            "front_accompanied_onsets": 0,
            "same_side_multiplicity": Counter(),
            "ioi_ms": [],
            "rapid_125_transitions": 0,
            "rapid_250_transitions": 0,
            "transitions": 0,
        }
        for region in REGIONS
    }
    previous_side_time: dict[str, int | None] = {"left": None, "right": None}
    current_side_only_run = 0
    side_only_run_lengths: list[int] = []
    previous_group_time: int | None = None

    for time_ms, group in groups:
        counts = Counter(str(event["side"]) for event in group)
        total = len(group)
        multiplicity[multiplicity_bucket(total)] += 1
        if total >= 2:
            chord_events += total
        has_front = counts["front"] > 0
        has_side = counts["left"] > 0 or counts["right"] > 0
        if has_front and has_side:
            layouts["front_side"] += 1
        elif has_front:
            layouts["front_only"] += 1
        elif has_side:
            layouts["side_only"] += 1

        if not has_front and has_side:
            if previous_group_time is not None and time_ms - previous_group_time <= 250:
                current_side_only_run += 1
            else:
                if current_side_only_run:
                    side_only_run_lengths.append(current_side_only_run)
                current_side_only_run = 1
        else:
            if current_side_only_run:
                side_only_run_lengths.append(current_side_only_run)
            current_side_only_run = 0
        previous_group_time = time_ms

        for side in ("left", "right"):
            count = counts[side]
            if not count:
                continue
            region = regions[side]
            stats = side_stats[region]
            stats["active_onsets"] += 1
            stats["front_accompanied_onsets"] += int(has_front)
            stats["same_side_multiplicity"][same_side_bucket(count)] += 1
            previous = previous_side_time[side]
            if previous is not None:
                ioi = time_ms - previous
                stats["ioi_ms"].append(ioi)
                stats["transitions"] += 1
                stats["rapid_125_transitions"] += int(ioi <= 125)
                stats["rapid_250_transitions"] += int(ioi <= 250)
            previous_side_time[side] = time_ms

    if current_side_only_run:
        side_only_run_lengths.append(current_side_only_run)
    return {
        "events": len(events),
        "onsets": len(groups),
        "multiplicity": multiplicity,
        "chord_events": chord_events,
        "layouts": layouts,
        "side_stats": side_stats,
        "side_only_run_lengths": side_only_run_lengths,
    }


def summarize(charts: Iterable[tuple[list[dict[str, Any]], dict[str, str]]]) -> dict[str, Any]:
    total_events = 0
    total_onsets = 0
    chord_events = 0
    multiplicity = Counter()
    layouts = Counter()
    side_only_runs = Counter()
    chart_side_only_ratios: list[float] = []
    chart_max_side_only_runs: list[int] = []
    region_stats = {
        region: {
            "active_onsets": 0,
            "front_accompanied_onsets": 0,
            "same_side_multiplicity": Counter(),
            "ioi_ms": [],
            "rapid_125_transitions": 0,
            "rapid_250_transitions": 0,
            "transitions": 0,
        }
        for region in REGIONS
    }
    chart_count = 0
    for events, regions in charts:
        observation = chart_observations(events, regions)
        chart_count += 1
        total_events += observation["events"]
        total_onsets += observation["onsets"]
        chord_events += observation["chord_events"]
        multiplicity.update(observation["multiplicity"])
        layouts.update(observation["layouts"])
        runs = observation["side_only_run_lengths"]
        side_only_runs.update(min(value, 5) for value in runs)
        chart_side_only_ratios.append(
            ratio(observation["layouts"]["side_only"], observation["onsets"])
        )
        chart_max_side_only_runs.append(max(runs, default=0))
        for region in REGIONS:
            source = observation["side_stats"][region]
            target = region_stats[region]
            for key in (
                "active_onsets",
                "front_accompanied_onsets",
                "rapid_125_transitions",
                "rapid_250_transitions",
                "transitions",
            ):
                target[key] += source[key]
            target["same_side_multiplicity"].update(source["same_side_multiplicity"])
            target["ioi_ms"].extend(source["ioi_ms"])

    region_report = {}
    for region, stats in region_stats.items():
        active = stats["active_onsets"]
        same_side_multi = sum(
            value
            for key, value in stats["same_side_multiplicity"].items()
            if key != "1"
        )
        region_report[region] = {
            "active_onsets": active,
            "front_accompanied_ratio": ratio(stats["front_accompanied_onsets"], active),
            "side_only_ratio": 1.0 - ratio(stats["front_accompanied_onsets"], active),
            "same_side_multiplicity_distribution": {
                key: ratio(stats["same_side_multiplicity"][key], active)
                for key in ("1", "2", "3+")
            },
            "same_side_multi_ratio": ratio(same_side_multi, active),
            "rapid_transition_ratio_125ms": ratio(
                stats["rapid_125_transitions"], stats["transitions"]
            ),
            "rapid_transition_ratio_250ms": ratio(
                stats["rapid_250_transitions"], stats["transitions"]
            ),
            "side_ioi_ms": quantiles(stats["ioi_ms"]),
        }
    return {
        "charts": chart_count,
        "events": total_events,
        "onsets": total_onsets,
        "chord_onset_ratio": ratio(total_onsets - multiplicity["1"], total_onsets),
        "chord_event_ratio": ratio(chord_events, total_events),
        "multiplicity_distribution": {
            key: ratio(multiplicity[key], total_onsets) for key in ("1", "2", "3", "4", "5+")
        },
        "layout_distribution": {
            key: ratio(layouts[key], total_onsets)
            for key in ("front_only", "front_side", "side_only")
        },
        "chart_side_only_ratio_median": float(statistics.median(chart_side_only_ratios))
        if chart_side_only_ratios
        else 0.0,
        "chart_max_side_only_run_median": float(statistics.median(chart_max_side_only_runs))
        if chart_max_side_only_runs
        else 0.0,
        "chart_max_side_only_run_max": max(chart_max_side_only_runs, default=0),
        "side_only_run_distribution": {
            (str(key) if key < 5 else "5+"): value for key, value in sorted(side_only_runs.items())
        },
        "regions": region_report,
    }


def row_chart(row: dict[str, str]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    payload = read_events(Path(row["events_path"]))
    return payload["events"], {"left": row["left_region"], "right": row["right_region"]}


def main() -> int:
    args = parse_args()
    rows = [
        row
        for row in read_manifest(args.manifest)
        if row.get("eligible", "").lower() == "true"
        and not row.get("rhythm_exclusion_reason")
        and Path(row["events_path"]).exists()
    ]
    rows_by_cid = {row["cid"]: row for row in rows}
    listening = json.loads(args.listening_set.read_text("utf-8"))
    selected_cids = {str(item["cid"]) for item in listening["items"]}
    output: dict[str, Any] = {
        "definitions": {
            "onset": "events sharing the same integer time_ms",
            "side_only": "an onset with left/right events and no front event",
            "side_only_run": "consecutive side-only onsets separated by at most 250 ms",
            "rapid_side_transition": "successive active onsets on the same side within 125/250 ms",
            "same_side_multi": "two or more events on one side at the same onset",
        },
        "all_training_charts": summarize(row_chart(row) for row in rows),
        "selected_51": summarize(
            row_chart(rows_by_cid[cid]) for cid in selected_cids if cid in rows_by_cid
        ),
        "comparisons": {},
    }
    for spec in args.compare:
        if "=" not in spec:
            raise ValueError(f"Expected LABEL=PATH, got {spec!r}")
        label, raw_path = spec.split("=", 1)
        payload = json.loads(Path(raw_path).read_text("utf-8"))
        row = rows_by_cid.get(str(payload.get("cid", "")))
        if row is None:
            raise ValueError(f"No manifest metadata for comparison {label!r}")
        output["comparisons"][label] = summarize(
            [(payload["events"], {"left": row["left_region"], "right": row["right_region"]})]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "charts": len(rows), "comparisons": len(args.compare)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
