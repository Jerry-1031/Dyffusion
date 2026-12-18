"""Build the first immutable Dyffusion training dataset snapshot.

Reads F:\\dym without modifying it. All generated data is written to the
configured output directory (D:\\Dyffusion\\processed\\v1 by default).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

VERSION = "1.0.0"
DEFAULT_SOURCE = Path(r"F:\dym")
DEFAULT_OUTPUT = Path(r"D:\Dyffusion\processed\v1")
DEFAULT_REPORT = Path(__file__).resolve().parents[2] / "outputs" / "training_manifest"
SPLIT_RATIOS = {"train": 0.94, "validation": 0.03, "test": 0.03}
BASE_SEED = 20260717

DIFFICULTY_NAMES = {
    1: "CASUAL",
    2: "NORMAL",
    3: "HARD",
    4: "MEGA",
    5: "GIGA",
    6: "TERA",
}
SIDE_PATHS = {
    "front": "./m_notes/m_notes/CMapNoteAsset",
    "left": "./m_notesLeft/m_notes/CMapNoteAsset",
    "right": "./m_notesRight/m_notes/CMapNoteAsset",
}
SIDE_ORDER = {"front": 0, "left": 1, "right": 2}
TYPE_ORDER = {"tap": 0, "hold": 1, "chain": 2}
REGION_ALLOWED_TYPES = {
    "PAD": {"NORMAL", "HOLD", "SUB"},
    "MIXER": {"CHAIN"},
    "MULTI": {"NORMAL", "HOLD", "SUB", "CHAIN"},
}
KNOWN_NOTE_TYPES = {"NORMAL", "HOLD", "SUB", "CHAIN"}

MANIFEST_COLUMNS = [
    "dataset_version",
    "song_id",
    "cid",
    "eligible",
    "split",
    "exclusion_reasons",
    "warning_flags",
    "music_title",
    "composer_name",
    "noter_name",
    "is_ranked",
    "difficulty_class",
    "difficulty_name",
    "difficulty_value",
    "r_value_raw",
    "r_value_training",
    "source_xml_path",
    "source_xml_sha256",
    "source_xml_size",
    "source_audio_path",
    "source_audio_sha256",
    "source_audio_size",
    "audio_duration_seconds",
    "audio_codec",
    "audio_sample_rate",
    "audio_channels",
    "events_path",
    "event_count",
    "game_note_count",
    "tap_count",
    "hold_count",
    "chain_count",
    "front_note_count",
    "left_note_count",
    "right_note_count",
    "left_region",
    "right_region",
    "bar_per_min",
    "bpm",
    "time_offset",
    "max_tick_quantization_error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--workers", type=int, default=min(12, max(4, (os.cpu_count() or 4))))
    return parser.parse_args()


def extended_number(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, dict):
        for key in ("$numberInt", "$numberLong", "$numberDouble", "$numberDecimal"):
            if key in value:
                return float(value[key])
        return default
    return float(value)


def parse_bool(value: Any) -> bool | None:
    if value is True or str(value).lower() == "true":
        return True
    if value is False or str(value).lower() == "false":
        return False
    return None


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(list_path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    from openpyxl import load_workbook

    workbook = load_workbook(list_path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    rows = sheet.iter_rows(values_only=True)
    headers = list(next(rows))
    charts: dict[str, dict[str, Any]] = {}
    duplicate_cids: list[dict[str, Any]] = []
    for values in rows:
        if not any(value is not None for value in values):
            continue
        record = dict(zip(headers, values))
        song_id = str(record["_id"])
        chart_items = json.loads(record["chart"])
        for chart in chart_items:
            cid = str(chart["cid"])
            difficulty_class = int(extended_number(chart.get("difficultyClass"), 0) or 0)
            metadata = {
                "song_id": song_id,
                "cid": cid,
                "music_title": record.get("musicTitle") or "",
                "composer_name": record.get("composerName") or "",
                "noter_name": record.get("noterName") or "",
                "is_ranked": parse_bool(record.get("isRanked")),
                "difficulty_class": difficulty_class,
                "difficulty_name": DIFFICULTY_NAMES.get(difficulty_class, "UNKNOWN"),
                "difficulty_value": int(extended_number(chart.get("difficultyValue"), 0) or 0),
                "r_value_raw": extended_number(chart.get("rValue"), 0.0) or 0.0,
            }
            if cid in charts:
                duplicate_cids.append({"cid": cid, "song_ids": [charts[cid]["song_id"], song_id]})
            charts[cid] = metadata
    workbook.close()
    return charts, duplicate_cids


def find_audio(folder: Path, song_id: str) -> tuple[Path | None, list[str]]:
    matches = [
        path
        for path in folder.iterdir()
        if path.is_file()
        and re.fullmatch(re.escape(song_id) + r"m\.(mp3|wav)", path.name, flags=re.IGNORECASE)
    ]
    matches.sort(key=lambda path: path.name.lower())
    warnings = []
    if len(matches) > 1:
        warnings.append("multiple_full_audio_files")
    return (matches[0] if matches else None), warnings


def probe_audio(path: Path, ffprobe: str) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration,format_name:stream=codec_type,codec_name,sample_rate,channels",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "error": str(error)}
    if completed.returncode != 0:
        return {"ok": False, "error": completed.stderr.strip() or f"ffprobe_exit_{completed.returncode}"}
    try:
        payload = json.loads(completed.stdout)
        streams = [stream for stream in payload.get("streams", []) if stream.get("codec_type") == "audio"]
        stream = streams[0] if streams else {}
        duration = float(payload.get("format", {}).get("duration") or 0)
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        return {"ok": False, "error": f"invalid_ffprobe_output:{error}"}
    return {
        "ok": bool(streams and duration > 0),
        "error": "" if streams and duration > 0 else "missing_audio_stream_or_duration",
        "duration": duration,
        "codec": stream.get("codec_name") or "",
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
        "format_name": payload.get("format", {}).get("format_name") or "",
    }


def load_audio_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def audit_audio(path: Path, ffprobe: str, cached: dict[str, Any] | None) -> dict[str, Any]:
    stat = path.stat()
    if cached and cached.get("size") == stat.st_size and cached.get("mtime_ns") == stat.st_mtime_ns:
        return cached
    probe = probe_audio(path, ffprobe)
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
        **probe,
    }


def audit_all_audio(
    audio_paths: list[Path], cache_path: Path, ffprobe: str, workers: int
) -> dict[str, dict[str, Any]]:
    old_cache = load_audio_cache(cache_path)
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(audit_audio, path, ffprobe, old_cache.get(str(path))): path
            for path in audio_paths
        }
        completed_count = 0
        for future in as_completed(futures):
            path = futures[future]
            try:
                results[str(path)] = future.result()
            except Exception as error:  # keep the build auditable instead of losing all results
                results[str(path)] = {"path": str(path), "ok": False, "error": repr(error)}
            completed_count += 1
            if completed_count % 250 == 0:
                print(f"audio audit: {completed_count}/{len(audio_paths)}", flush=True)
    cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


@dataclass
class XmlResult:
    context: dict[str, Any]
    events: list[dict[str, Any]]
    errors: list[str]
    warnings: list[str]
    xml_sha256: str
    xml_size: int


def read_xml_root(path: Path) -> tuple[ET.Element | None, list[str], list[str], str, int]:
    errors: list[str] = []
    warnings: list[str] = []
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if not raw:
        return None, ["empty_xml"], warnings, digest, 0
    try:
        return ET.fromstring(raw), errors, warnings, digest, len(raw)
    except ET.ParseError as original_error:
        repaired = re.sub(
            br"encoding=[\"']utf-16[\"']",
            b'encoding="utf-8"',
            raw,
            count=1,
            flags=re.IGNORECASE,
        )
        if repaired != raw:
            try:
                root = ET.fromstring(repaired)
                warnings.append("repaired_incorrect_utf16_declaration")
                return root, errors, warnings, digest, len(raw)
            except ET.ParseError:
                pass
        if raw.lstrip().startswith(b"{"):
            errors.append("server_error_json_instead_of_xml")
        else:
            errors.append(f"xml_parse_error:{original_error}")
        return None, errors, warnings, digest, len(raw)


def parse_float(element: ET.Element, tag: str, errors: list[str], prefix: str) -> float | None:
    value = element.findtext(tag)
    try:
        parsed = float(value) if value is not None else None
    except ValueError:
        errors.append(f"{prefix}:invalid_{tag}")
        return None
    if parsed is None or not math.isfinite(parsed):
        errors.append(f"{prefix}:non_finite_{tag}")
        return None
    return parsed


def parse_int(element: ET.Element, tag: str, errors: list[str], prefix: str) -> int | None:
    value = element.findtext(tag)
    try:
        return int(value) if value is not None else None
    except ValueError:
        errors.append(f"{prefix}:invalid_{tag}")
        return None


def parse_xml(path: Path) -> XmlResult:
    root, errors, warnings, digest, size = read_xml_root(path)
    if root is None:
        return XmlResult({}, [], errors, warnings, digest, size)

    left_region = (root.findtext("m_leftRegion") or "").upper()
    right_region = (root.findtext("m_rightRegion") or "").upper()
    for side, region in (("left", left_region), ("right", right_region)):
        if region not in REGION_ALLOWED_TYPES:
            errors.append(f"{side}:unknown_region:{region or '<blank>'}")

    context = {
        "map_id": root.findtext("m_mapID") or "",
        "map_path": root.findtext("m_path") or "",
        "left_region": left_region,
        "right_region": right_region,
        "bar_per_min": extended_number(root.findtext("m_barPerMin")),
        "time_offset": extended_number(root.findtext("m_timeOffset"), 0.0),
    }
    context["bpm"] = context["bar_per_min"] * 4 if context["bar_per_min"] is not None else None

    events: list[dict[str, Any]] = []
    max_tick_error = 0.0
    for side, xpath in SIDE_PATHS.items():
        assets = list(root.findall(xpath))
        by_id: dict[int, ET.Element] = {}
        sub_ids: set[int] = set()
        referenced_sub_ids: list[int] = []
        disallowed_counts: Counter[str] = Counter()
        broken_hold_links = 0
        for index, asset in enumerate(assets):
            prefix = f"{side}:{index}"
            note_id = parse_int(asset, "m_id", errors, prefix)
            note_type = (asset.findtext("m_type") or "").upper()
            if note_type not in KNOWN_NOTE_TYPES:
                errors.append(f"{prefix}:unknown_note_type:{note_type or '<blank>'}")
            if note_id is not None:
                if note_id in by_id:
                    errors.append(f"{side}:duplicate_note_id")
                by_id[note_id] = asset
                if note_type == "SUB":
                    sub_ids.add(note_id)

            if side in ("left", "right"):
                region = left_region if side == "left" else right_region
                allowed = REGION_ALLOWED_TYPES.get(region)
                if allowed is not None and note_type not in allowed:
                    disallowed_counts[note_type or "<blank>"] += 1

        for index, asset in enumerate(assets):
            prefix = f"{side}:{index}"
            note_type = (asset.findtext("m_type") or "").upper()
            if note_type == "SUB" or note_type not in KNOWN_NOTE_TYPES:
                continue
            time_raw = parse_float(asset, "m_time", errors, prefix)
            position = parse_float(asset, "m_position", errors, prefix)
            width = parse_float(asset, "m_width", errors, prefix)
            if time_raw is None or position is None or width is None:
                continue
            tick_float = time_raw * 192.0
            tick_48 = round(tick_float)
            tick_error = abs(tick_float - tick_48)
            max_tick_error = max(max_tick_error, tick_error)
            event_type = {"NORMAL": "tap", "HOLD": "hold", "CHAIN": "chain"}[note_type]
            event: dict[str, Any] = {
                "time_raw": time_raw,
                "tick_48": tick_48,
                "tick_residual_48": tick_float - tick_48,
                "side": side,
                "type": event_type,
                "position": position,
                "width": width,
            }
            if note_type == "HOLD":
                sub_id = parse_int(asset, "m_subId", errors, prefix)
                referenced_sub_ids.append(sub_id if sub_id is not None else -1)
                sub = by_id.get(sub_id) if sub_id is not None else None
                if sub is None or (sub.findtext("m_type") or "").upper() != "SUB":
                    broken_hold_links += 1
                    continue
                sub_time = parse_float(sub, "m_time", errors, prefix + ":sub")
                if sub_time is None:
                    continue
                duration_raw = sub_time - time_raw
                if duration_raw < 0:
                    errors.append(f"{prefix}:negative_hold_duration")
                duration_float = duration_raw * 192.0
                duration_ticks = round(duration_float)
                max_tick_error = max(max_tick_error, abs(duration_float - duration_ticks))
                event["duration_raw"] = duration_raw
                event["duration_ticks_48"] = duration_ticks
                event["duration_residual_48"] = duration_float - duration_ticks
            events.append(event)

        if set(referenced_sub_ids) != sub_ids:
            errors.append(f"{side}:orphan_or_unreferenced_sub")
        if len(referenced_sub_ids) != len(set(referenced_sub_ids)):
            errors.append(f"{side}:sub_referenced_multiple_times")
        if broken_hold_links:
            errors.append(f"{side}:broken_hold_sub_links:{broken_hold_links}")
        for note_type, count in sorted(disallowed_counts.items()):
            errors.append(f"{side}:{left_region if side == 'left' else right_region}_disallows_{note_type}:{count}")

    events.sort(
        key=lambda event: (
            event["tick_48"],
            event["time_raw"],
            SIDE_ORDER[event["side"]],
            event["position"],
            TYPE_ORDER[event["type"]],
            event["width"],
            event.get("duration_ticks_48", -1),
        )
    )
    context["max_tick_quantization_error"] = max_tick_error
    return XmlResult(context, events, sorted(set(errors)), sorted(set(warnings)), digest, size)


def event_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    types = Counter(event["type"] for event in events)
    side_notes = Counter()
    for event in events:
        side_notes[event["side"]] += 2 if event["type"] == "hold" else 1
    return {
        "event_count": len(events),
        "game_note_count": types["tap"] + types["chain"] + 2 * types["hold"],
        "tap_count": types["tap"],
        "hold_count": types["hold"],
        "chain_count": types["chain"],
        "front_note_count": side_notes["front"],
        "left_note_count": side_notes["left"],
        "right_note_count": side_notes["right"],
    }


def stable_order(song_ids: list[str], seed: int) -> list[str]:
    return sorted(song_ids, key=lambda song_id: hashlib.sha256(f"{seed}:{song_id}".encode()).digest())


def assign_splits(song_ids: list[str], seed: int) -> dict[str, str]:
    ordered = stable_order(song_ids, seed)
    count = len(ordered)
    test_count = max(1, round(count * SPLIT_RATIOS["test"]))
    validation_count = max(1, round(count * SPLIT_RATIOS["validation"]))
    assignments = {}
    for index, song_id in enumerate(ordered):
        if index < test_count:
            split = "test"
        elif index < test_count + validation_count:
            split = "validation"
        else:
            split = "train"
        assignments[song_id] = split
    return assignments


def split_score(assignments: dict[str, str], rows: list[dict[str, Any]]) -> float:
    features = [
        "difficulty_name",
        "is_ranked",
        "left_region",
        "right_region",
    ]
    overall: dict[str, Counter[str]] = {feature: Counter() for feature in features}
    per_split: dict[str, dict[str, Counter[str]]] = {
        split: {feature: Counter() for feature in features} for split in SPLIT_RATIOS
    }
    split_counts = Counter()
    for row in rows:
        split = assignments[row["song_id"]]
        split_counts[split] += 1
        for feature in features:
            value = str(row.get(feature))
            overall[feature][value] += 1
            per_split[split][feature][value] += 1
    score = 0.0
    total = len(rows)
    for split in ("validation", "test"):
        target_ratio = SPLIT_RATIOS[split]
        score += ((split_counts[split] / total - target_ratio) / target_ratio) ** 2
        for feature in features:
            for value, count in overall[feature].items():
                if count < 4:
                    continue
                expected = count * target_ratio
                actual = per_split[split][feature][value]
                score += ((actual - expected) / max(1.0, expected)) ** 2
    return score


def choose_split(rows: list[dict[str, Any]]) -> tuple[dict[str, str], int, float]:
    song_ids = sorted({row["song_id"] for row in rows})
    best: tuple[float, int, dict[str, str]] | None = None
    for offset in range(500):
        seed = BASE_SEED + offset
        assignments = assign_splits(song_ids, seed)
        score = split_score(assignments, rows)
        if best is None or score < best[0]:
            best = (score, seed, assignments)
    assert best is not None
    return best[2], best[1], best[0]


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            encoded = {}
            for column in columns:
                value = row.get(column)
                if isinstance(value, bool):
                    encoded[column] = "true" if value else "false"
                elif value is None:
                    encoded[column] = ""
                elif isinstance(value, (list, dict)):
                    encoded[column] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                else:
                    encoded[column] = value
            writer.writerow(encoded)


def distribution(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, int]]:
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        result[row["split"]][str(row.get(key))] += 1
    return {split: dict(sorted(values.items())) for split, values in sorted(result.items())}


def exclusion_category(reason: str) -> str:
    if reason == "missing_excel_metadata":
        return "missing_excel_metadata"
    if reason in {"empty_xml", "server_error_json_instead_of_xml"} or reason.startswith("xml_parse_error:"):
        return "invalid_xml_content"
    if "hold_sub" in reason or "orphan_or_unreferenced_sub" in reason or "sub_referenced" in reason:
        return "hold_sub_structure_error"
    if "unknown_region" in reason:
        return "unknown_region"
    if "_disallows_" in reason:
        return "region_note_type_violation"
    if "duplicate_note_id" in reason:
        return "duplicate_note_id_within_side"
    if reason == "missing_full_audio":
        return "missing_full_audio"
    if reason == "audio_not_decodable":
        return "audio_not_decodable"
    if "non_finite_" in reason:
        return "non_finite_numeric_value"
    return reason.split(":", 1)[0]


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    set_raw = source / "set_raw"
    list_path = source / "list.xlsx"
    output = args.output.resolve()
    report_dir = args.report_dir.resolve()
    events_dir = output / "events"
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    events_dir.mkdir(parents=True, exist_ok=True)

    if output == source or source in output.parents:
        raise RuntimeError(f"Output must not be inside the read-only source tree: {output}")

    print("loading metadata", flush=True)
    metadata_by_cid, duplicate_cids = load_metadata(list_path)
    xml_paths = sorted(set_raw.glob("*/*.xml"), key=lambda path: (path.parent.name, path.name))

    audio_by_song: dict[str, Path | None] = {}
    audio_find_warnings: dict[str, list[str]] = {}
    for folder in sorted((path for path in set_raw.iterdir() if path.is_dir()), key=lambda path: path.name):
        audio, warnings = find_audio(folder, folder.name)
        audio_by_song[folder.name] = audio
        audio_find_warnings[folder.name] = warnings

    relevant_audio = sorted(
        {
            audio
            for cid, metadata in metadata_by_cid.items()
            if (audio := audio_by_song.get(metadata["song_id"])) is not None
        },
        key=str,
    )
    print(f"auditing {len(relevant_audio)} audio files", flush=True)
    audio_audit = audit_all_audio(
        relevant_audio,
        output / "audio_audit_cache.json",
        args.ffprobe,
        args.workers,
    )

    print(f"parsing {len(xml_paths)} XML files", flush=True)
    rows: list[dict[str, Any]] = []
    event_payloads: dict[str, dict[str, Any]] = {}
    for index, xml_path in enumerate(xml_paths, 1):
        song_id = xml_path.parent.name
        cid = xml_path.stem
        metadata = metadata_by_cid.get(cid)
        xml_result = parse_xml(xml_path)
        reasons: list[str] = []
        warnings = list(xml_result.warnings)
        if metadata is None:
            reasons.append("missing_excel_metadata")
        elif metadata["song_id"] != song_id:
            reasons.append("metadata_song_id_mismatch")
        reasons.extend(xml_result.errors)
        warnings.extend(audio_find_warnings.get(song_id, []))

        audio_path = audio_by_song.get(song_id)
        audio_info = audio_audit.get(str(audio_path), {}) if audio_path else {}
        if metadata is not None:
            if audio_path is None:
                reasons.append("missing_full_audio")
            elif not audio_info.get("ok"):
                reasons.append("audio_not_decodable")

        r_value_raw = metadata.get("r_value_raw") if metadata else None
        r_value_training = r_value_raw
        if metadata and metadata["is_ranked"] is False and (r_value_raw or 0) > 0:
            warnings.append("unranked_nonzero_r_value_ignored")
            r_value_training = None

        context = xml_result.context
        counts = event_counts(xml_result.events) if not xml_result.errors else event_counts([])
        eligible = not reasons
        event_relpath = ""
        if eligible:
            event_relpath = str(Path("events") / cid[:2] / f"{cid}.json.gz")
            event_payloads[cid] = {
                "dataset_version": VERSION,
                "song_id": song_id,
                "cid": cid,
                "metadata": {
                    "music_title": metadata["music_title"],
                    "composer_name": metadata["composer_name"],
                    "noter_name": metadata["noter_name"],
                    "is_ranked": metadata["is_ranked"],
                    "difficulty_class": metadata["difficulty_class"],
                    "difficulty_name": metadata["difficulty_name"],
                    "difficulty_value": metadata["difficulty_value"],
                    "r_value": r_value_training,
                },
                "chart_context": context,
                "events": xml_result.events,
            }

        row = {
            "dataset_version": VERSION,
            "song_id": song_id,
            "cid": cid,
            "eligible": eligible,
            "split": "",
            "exclusion_reasons": reasons,
            "warning_flags": sorted(set(warnings)),
            "music_title": metadata.get("music_title", "") if metadata else context.get("map_path", ""),
            "composer_name": metadata.get("composer_name", "") if metadata else "",
            "noter_name": metadata.get("noter_name", "") if metadata else "",
            "is_ranked": metadata.get("is_ranked") if metadata else None,
            "difficulty_class": metadata.get("difficulty_class") if metadata else None,
            "difficulty_name": metadata.get("difficulty_name", "UNKNOWN") if metadata else "UNKNOWN",
            "difficulty_value": metadata.get("difficulty_value") if metadata else None,
            "r_value_raw": r_value_raw,
            "r_value_training": r_value_training,
            "source_xml_path": str(xml_path),
            "source_xml_sha256": xml_result.xml_sha256,
            "source_xml_size": xml_result.xml_size,
            "source_audio_path": str(audio_path) if audio_path else "",
            "source_audio_sha256": audio_info.get("sha256", ""),
            "source_audio_size": audio_info.get("size"),
            "audio_duration_seconds": audio_info.get("duration"),
            "audio_codec": audio_info.get("codec", ""),
            "audio_sample_rate": audio_info.get("sample_rate"),
            "audio_channels": audio_info.get("channels"),
            "events_path": str(output / event_relpath) if event_relpath else "",
            **counts,
            "left_region": context.get("left_region", ""),
            "right_region": context.get("right_region", ""),
            "bar_per_min": context.get("bar_per_min"),
            "bpm": context.get("bpm"),
            "time_offset": context.get("time_offset"),
            "max_tick_quantization_error": context.get("max_tick_quantization_error"),
        }
        rows.append(row)
        if index % 500 == 0:
            print(f"XML parse: {index}/{len(xml_paths)}", flush=True)

    eligible_rows = [row for row in rows if row["eligible"]]
    assignments, split_seed, split_score_value = choose_split(eligible_rows)
    for row in eligible_rows:
        row["split"] = assignments[row["song_id"]]
        event_payloads[row["cid"]]["split"] = row["split"]

    expected_event_paths = {
        events_dir / cid[:2] / f"{cid}.json.gz" for cid in event_payloads
    }
    for stale_path in events_dir.glob("*/*.json.gz"):
        if stale_path not in expected_event_paths:
            stale_path.unlink()

    print(f"writing {len(event_payloads)} event files", flush=True)
    for index, (cid, payload) in enumerate(sorted(event_payloads.items()), 1):
        path = events_dir / cid[:2] / f"{cid}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
        if index % 500 == 0:
            print(f"event files: {index}/{len(event_payloads)}", flush=True)

    rows.sort(key=lambda row: (row["song_id"], row["cid"]))
    eligible_rows.sort(key=lambda row: (row["split"], row["song_id"], row["cid"]))
    excluded_rows = [row for row in rows if not row["eligible"]]
    write_csv(output / "chart_manifest.csv", rows, MANIFEST_COLUMNS)
    write_csv(output / "train_manifest.csv", eligible_rows, MANIFEST_COLUMNS)
    write_csv(output / "excluded_charts.csv", excluded_rows, MANIFEST_COLUMNS)

    audio_hash_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_audio_song: set[tuple[str, str]] = set()
    for row in eligible_rows:
        key = (row["source_audio_sha256"], row["song_id"])
        if key in seen_audio_song:
            continue
        seen_audio_song.add(key)
        audio_hash_groups[row["source_audio_sha256"]].append(
            {
                "song_id": row["song_id"],
                "split": row["split"],
                "audio_path": row["source_audio_path"],
                "music_title": row["music_title"],
            }
        )
    duplicate_rows = []
    for digest, items in sorted(audio_hash_groups.items()):
        if digest and len(items) > 1:
            splits = sorted({item["split"] for item in items})
            duplicate_rows.append(
                {
                    "audio_sha256": digest,
                    "song_count": len(items),
                    "cross_split": len(splits) > 1,
                    "splits": splits,
                    "songs": items,
                }
            )
    write_csv(
        output / "exact_audio_duplicates.csv",
        duplicate_rows,
        ["audio_sha256", "song_count", "cross_split", "splits", "songs"],
    )

    split_chart_counts = Counter(row["split"] for row in eligible_rows)
    split_song_counts = Counter(assignments.values())
    exclusion_counts = Counter(
        category
        for row in excluded_rows
        for category in {exclusion_category(reason) for reason in row["exclusion_reasons"]}
    )
    warning_counts = Counter(warning for row in rows for warning in row["warning_flags"])
    summary = {
        "dataset_version": VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(source),
        "output_root": str(output),
        "source_policy": "read_only",
        "split_ratios": SPLIT_RATIOS,
        "split_seed": split_seed,
        "split_search_score": split_score_value,
        "total_xml": len(rows),
        "eligible_charts": len(eligible_rows),
        "excluded_charts": len(excluded_rows),
        "eligible_songs": len(assignments),
        "split_chart_counts": dict(split_chart_counts),
        "split_song_counts": dict(split_song_counts),
        "difficulty_distribution": distribution(eligible_rows, "difficulty_name"),
        "ranked_distribution": distribution(eligible_rows, "is_ranked"),
        "left_region_distribution": distribution(eligible_rows, "left_region"),
        "right_region_distribution": distribution(eligible_rows, "right_region"),
        "exclusion_counts": dict(exclusion_counts.most_common()),
        "warning_counts": dict(warning_counts.most_common()),
        "exact_duplicate_audio_groups": len(duplicate_rows),
        "cross_split_exact_duplicate_audio_groups": sum(bool(row["cross_split"]) for row in duplicate_rows),
        "duplicate_metadata_cids": duplicate_cids,
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report_lines = [
        "# Dyffusion processed dataset v1",
        "",
        f"- Source (read-only): `{source}`",
        f"- Output: `{output}`",
        f"- Total XML: {len(rows)}",
        f"- Eligible charts: {len(eligible_rows)}",
        f"- Excluded charts: {len(excluded_rows)}",
        f"- Eligible song groups: {len(assignments)}",
        f"- Split seed: {split_seed}",
        "",
        "## Splits",
        "",
        "| Split | Songs | Charts |",
        "|---|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        report_lines.append(f"| {split} | {split_song_counts[split]} | {split_chart_counts[split]} |")
    report_lines.extend(
        [
            "",
            "## Files",
            "",
            "- `chart_manifest.csv`: all source XML and exclusion reasons.",
            "- `train_manifest.csv`: eligible charts with fixed split and source hashes.",
            "- `excluded_charts.csv`: excluded charts only.",
            "- `events/<prefix>/<cid>.json.gz`: canonical events without XML note IDs.",
            "- `exact_audio_duplicates.csv`: exact SHA-256 duplicates for audit only; no merging or split changes.",
            "- `audio_audit_cache.json`: audio SHA-256 and ffprobe results for reproducible reruns.",
            "- `dataset_summary.json`: complete counts and label distributions.",
            "",
            "Hold events store `duration_raw` and `duration_ticks_48`; SUB and XML note IDs are omitted. Source files are never modified.",
        ]
    )
    report_text = "\n".join(report_lines) + "\n"
    (output / "README.md").write_text(report_text, encoding="utf-8")
    (report_dir / "dataset_v1_summary.md").write_text(report_text, encoding="utf-8")
    (report_dir / "dataset_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
