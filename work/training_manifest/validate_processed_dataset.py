"""Validate the generated Dyffusion processed dataset without touching source files."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DATASET = Path(r"D:\Dyffusion\processed\v1")
REGION_ALLOWED = {
    "PAD": {"tap", "hold"},
    "MIXER": {"chain"},
    "MULTI": {"tap", "hold", "chain"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    manifest = load_csv(dataset / "train_manifest.csv")
    all_manifest = load_csv(dataset / "chart_manifest.csv")
    excluded = load_csv(dataset / "excluded_charts.csv")
    errors: list[str] = []
    warnings: list[str] = []
    cid_seen: set[str] = set()
    song_splits: dict[str, set[str]] = defaultdict(set)
    split_charts = Counter()
    split_songs: dict[str, set[str]] = defaultdict(set)
    tick_error_buckets = Counter()

    for index, row in enumerate(manifest, 1):
        cid = row["cid"]
        if cid in cid_seen:
            errors.append(f"duplicate_cid:{cid}")
        cid_seen.add(cid)
        split = row["split"]
        song_id = row["song_id"]
        song_splits[song_id].add(split)
        split_charts[split] += 1
        split_songs[split].add(song_id)

        event_path = Path(row["events_path"])
        if not event_path.exists():
            errors.append(f"missing_event_file:{cid}:{event_path}")
            continue
        try:
            with gzip.open(event_path, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception as error:
            errors.append(f"invalid_event_file:{cid}:{error}")
            continue

        if payload.get("cid") != cid or payload.get("song_id") != song_id:
            errors.append(f"event_identity_mismatch:{cid}")
        if payload.get("split") != split:
            errors.append(f"event_split_mismatch:{cid}")
        context = payload.get("chart_context", {})
        left_region = context.get("left_region")
        right_region = context.get("right_region")
        if left_region not in REGION_ALLOWED or right_region not in REGION_ALLOWED:
            errors.append(f"invalid_region:{cid}:{left_region}:{right_region}")

        events = payload.get("events", [])
        if len(events) != int(row["event_count"]):
            errors.append(f"event_count_mismatch:{cid}")
        counts = Counter(event.get("type") for event in events)
        game_notes = counts["tap"] + counts["chain"] + 2 * counts["hold"]
        if game_notes != int(row["game_note_count"]):
            errors.append(f"game_note_count_mismatch:{cid}")

        previous_sort_key = None
        for event_index, event in enumerate(events):
            if "m_id" in event or "m_subId" in event or "note_id" in event or "sub_id" in event:
                errors.append(f"xml_id_leaked_into_event:{cid}:{event_index}")
            required = {
                "time_raw",
                "tick_48",
                "tick_residual_48",
                "side",
                "type",
                "position",
                "width",
            }
            if not required.issubset(event):
                errors.append(f"missing_event_field:{cid}:{event_index}")
                continue
            if event["type"] == "hold":
                if not {"duration_raw", "duration_ticks_48", "duration_residual_48"}.issubset(event):
                    errors.append(f"missing_hold_duration:{cid}:{event_index}")
                elif event["duration_raw"] < 0 or event["duration_ticks_48"] < 0:
                    errors.append(f"negative_hold_duration:{cid}:{event_index}")
            reconstructed_time = (event["tick_48"] + event["tick_residual_48"]) / 192.0
            if abs(reconstructed_time - event["time_raw"]) > 1e-9:
                errors.append(f"time_residual_mismatch:{cid}:{event_index}")
            if event["type"] == "hold" and "duration_residual_48" in event:
                reconstructed_duration = (
                    event["duration_ticks_48"] + event["duration_residual_48"]
                ) / 192.0
                if abs(reconstructed_duration - event["duration_raw"]) > 1e-9:
                    errors.append(f"duration_residual_mismatch:{cid}:{event_index}")
            side = event["side"]
            if side == "left" and event["type"] not in REGION_ALLOWED.get(left_region, set()):
                errors.append(f"left_region_violation:{cid}:{event_index}")
            if side == "right" and event["type"] not in REGION_ALLOWED.get(right_region, set()):
                errors.append(f"right_region_violation:{cid}:{event_index}")
            sort_key = (
                event["tick_48"],
                event["time_raw"],
                {"front": 0, "left": 1, "right": 2}.get(side, 99),
                event["position"],
                {"tap": 0, "hold": 1, "chain": 2}.get(event["type"], 99),
                event["width"],
                event.get("duration_ticks_48", -1),
            )
            if previous_sort_key is not None and sort_key < previous_sort_key:
                errors.append(f"event_order_violation:{cid}:{event_index}")
            previous_sort_key = sort_key

        max_error = float(row["max_tick_quantization_error"] or 0)
        if max_error <= 1e-9:
            tick_error_buckets["exact"] += 1
        elif max_error <= 1e-3:
            tick_error_buckets["<=1e-3"] += 1
        elif max_error <= 0.1:
            tick_error_buckets["<=0.1"] += 1
        else:
            tick_error_buckets[">0.1"] += 1

        if index % 500 == 0:
            print(f"validated {index}/{len(manifest)}", flush=True)

    for song_id, splits in song_splits.items():
        if len(splits) != 1:
            errors.append(f"song_crosses_splits:{song_id}:{sorted(splits)}")

    event_files = list((dataset / "events").glob("*/*.json.gz"))
    if len(event_files) != len(manifest):
        errors.append(f"event_file_count_mismatch:{len(event_files)}:{len(manifest)}")
    if len(all_manifest) != len(manifest) + len(excluded):
        errors.append("manifest_partition_count_mismatch")

    report = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "ok": not errors,
        "manifest_rows": len(manifest),
        "all_manifest_rows": len(all_manifest),
        "excluded_rows": len(excluded),
        "event_files": len(event_files),
        "unique_cids": len(cid_seen),
        "split_chart_counts": dict(split_charts),
        "split_song_counts": {split: len(songs) for split, songs in split_songs.items()},
        "tick_quantization_error_buckets": dict(tick_error_buckets),
        "errors": errors,
        "warnings": warnings,
    }
    (dataset / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
