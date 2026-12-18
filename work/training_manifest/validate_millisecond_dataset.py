"""Validate the integer-millisecond processed dataset."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

from build_millisecond_dataset import exact_duration_ms, exact_time_ms, round_ms


DEFAULT_DATASET = Path(r"D:\Dyffusion\processed\v2_ms")
REGION_ALLOWED = {
    "PAD": {"tap", "hold"},
    "MIXER": {"chain"},
    "MULTI": {"tap", "hold", "chain"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    with (dataset / "train_manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    errors = []
    seen = set()
    event_count = 0
    for row in manifest:
        cid = row["cid"]
        if cid in seen:
            errors.append(f"duplicate_cid:{cid}")
        seen.add(cid)
        with gzip.open(row["events_path"], "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        context = payload["chart_context"]
        bpm = float(context["base_bpm"])
        offset = float(context["time_offset"])
        if payload["dataset_version"] != "2.0.0" or context.get("timing_unit") != "millisecond":
            errors.append(f"{cid}:invalid_version_or_unit")
        previous_time = None
        for index, event in enumerate(payload["events"]):
            prefix = f"{cid}:{index}"
            event_count += 1
            if type(event.get("time_ms")) is not int:
                errors.append(f"{prefix}:time_ms_not_int")
                continue
            expected = round_ms(exact_time_ms(event["source_time_raw"], offset, bpm))
            if event["time_ms"] != expected:
                errors.append(f"{prefix}:time_ms_formula_mismatch")
            if previous_time is not None and event["time_ms"] < previous_time:
                errors.append(f"{prefix}:non_monotonic_time")
            previous_time = event["time_ms"]
            side = event["side"]
            if side in {"left", "right"}:
                region = context[f"{side}_region"]
                if event["type"] not in REGION_ALLOWED[region]:
                    errors.append(f"{prefix}:region_type_violation")
            if event["type"] == "hold":
                if type(event.get("duration_ms")) is not int:
                    errors.append(f"{prefix}:duration_ms_not_int")
                else:
                    expected_duration = round_ms(
                        exact_duration_ms(event["source_duration_raw"], bpm)
                    )
                    if event["duration_ms"] != expected_duration:
                        errors.append(f"{prefix}:duration_ms_formula_mismatch")
                    if event["duration_ms"] < 0:
                        errors.append(f"{prefix}:negative_duration")
            if "tick_48" in event or "tick_residual_48" in event:
                errors.append(f"{prefix}:legacy_tick_field_present")

    report = {
        "dataset": str(dataset),
        "charts": len(manifest),
        "unique_cids": len(seen),
        "events": event_count,
        "errors": errors,
        "ok": not errors,
    }
    (dataset / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
