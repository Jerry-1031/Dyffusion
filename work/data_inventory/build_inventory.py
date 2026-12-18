"""Build a reusable note-count inventory for F:\\dym\\set_raw.

The source dataset and list.xlsx are read-only. Outputs are written under
outputs/inventory in the Dyffusion workspace.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from openpyxl import load_workbook


WORKSPACE = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(r"F:\dym")
SET_RAW = DATA_ROOT / "set_raw"
LIST_XLSX = DATA_ROOT / "list.xlsx"
OUTPUT_DIR = WORKSPACE / "outputs" / "inventory"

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

CSV_COLUMNS = [
    "song_id",
    "cid",
    "music_title",
    "composer_name",
    "noter_name",
    "metadata_status",
    "is_ranked",
    "difficulty_class",
    "difficulty_name",
    "difficulty_value",
    "r_value",
    "xml_path",
    "map_id",
    "map_path",
    "parse_ok",
    "clean_for_stats",
    "validation_issues",
    "tap_count",
    "hold_count",
    "chain_count",
    "sub_count",
    "semantic_event_count",
    "game_note_count",
    "front_note_count",
    "left_note_count",
    "right_note_count",
    "side_note_count",
    "front_side_ratio",
    "pure_front",
    "pure_side",
    "has_tap",
    "has_hold",
    "has_chain",
]


def extended_number(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, dict):
        for key in ("$numberInt", "$numberLong", "$numberDouble", "$numberDecimal"):
            if key in value:
                return float(value[key])
        return default
    return float(value)


def bool_value(value: Any) -> bool | None:
    if value is True or str(value).lower() == "true":
        return True
    if value is False or str(value).lower() == "false":
        return False
    return None


def load_metadata() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    workbook = load_workbook(LIST_XLSX, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    values = sheet.iter_rows(values_only=True)
    headers = list(next(values))
    songs: dict[str, dict[str, Any]] = {}
    charts: dict[str, dict[str, Any]] = {}
    duplicate_chart_ids: list[dict[str, Any]] = []

    for row in values:
        if not any(value is not None for value in row):
            continue
        record = dict(zip(headers, row))
        song_id = str(record["_id"])
        chart_items = json.loads(record["chart"])
        info = json.loads(record["info"])
        song = {
            "song_id": song_id,
            "music_title": record.get("musicTitle") or "",
            "composer_name": record.get("composerName") or "",
            "noter_name": record.get("noterName") or "",
            "noter_id": record.get("noterId") or "",
            "is_ranked": bool_value(record.get("isRanked")),
            "info": info,
            "chart_items": chart_items,
        }
        songs[song_id] = song

        for item in chart_items:
            cid = str(item["cid"])
            difficulty_class = int(extended_number(item.get("difficultyClass"), 0) or 0)
            difficulty_value = int(extended_number(item.get("difficultyValue"), 0) or 0)
            chart = {
                **song,
                "cid": cid,
                "difficulty_class": difficulty_class,
                "difficulty_name": DIFFICULTY_NAMES.get(difficulty_class, "UNKNOWN"),
                "difficulty_value": difficulty_value,
                "r_value": extended_number(item.get("rValue"), 0.0) or 0.0,
            }
            if cid in charts:
                duplicate_chart_ids.append({"cid": cid, "song_ids": [charts[cid]["song_id"], song_id]})
            charts[cid] = chart

    workbook.close()
    return songs, charts, duplicate_chart_ids


def count_side_assets(assets: list[ET.Element]) -> tuple[Counter[str], list[str]]:
    counts: Counter[str] = Counter()
    issues: list[str] = []
    by_id: dict[int, ET.Element] = {}
    referenced_sub_ids: list[int] = []

    for asset in assets:
        note_type = (asset.findtext("m_type") or "").upper()
        counts[note_type] += 1
        try:
            note_id = int(asset.findtext("m_id") or "")
        except ValueError:
            issues.append("non_integer_note_id")
            continue
        if note_id in by_id:
            issues.append("duplicate_note_id_within_side")
        by_id[note_id] = asset

    for asset in assets:
        note_type = (asset.findtext("m_type") or "").upper()
        if note_type != "HOLD":
            continue
        try:
            sub_id = int(asset.findtext("m_subId") or "")
        except ValueError:
            issues.append("non_integer_hold_sub_id")
            continue
        referenced_sub_ids.append(sub_id)
        target = by_id.get(sub_id)
        if target is None or (target.findtext("m_type") or "").upper() != "SUB":
            issues.append("broken_hold_sub_link")

    sub_ids = {
        note_id
        for note_id, asset in by_id.items()
        if (asset.findtext("m_type") or "").upper() == "SUB"
    }
    if len(referenced_sub_ids) != len(set(referenced_sub_ids)):
        issues.append("sub_referenced_more_than_once")
    if sub_ids != set(referenced_sub_ids):
        issues.append("orphan_or_unreferenced_sub")

    return counts, issues


def empty_inventory_row(song_id: str, cid: str, xml_path: Path, metadata: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "song_id": song_id,
        "cid": cid,
        "music_title": metadata.get("music_title", "") if metadata else "",
        "composer_name": metadata.get("composer_name", "") if metadata else "",
        "noter_name": metadata.get("noter_name", "") if metadata else "",
        "metadata_status": "matched" if metadata else "missing",
        "is_ranked": metadata.get("is_ranked") if metadata else None,
        "difficulty_class": metadata.get("difficulty_class") if metadata else None,
        "difficulty_name": metadata.get("difficulty_name", "UNKNOWN") if metadata else "UNKNOWN",
        "difficulty_value": metadata.get("difficulty_value") if metadata else None,
        "r_value": metadata.get("r_value") if metadata else None,
        "xml_path": str(xml_path),
        "map_id": "",
        "map_path": "",
        "parse_ok": False,
        "clean_for_stats": False,
        "validation_issues": "",
        "tap_count": None,
        "hold_count": None,
        "chain_count": None,
        "sub_count": None,
        "semantic_event_count": None,
        "game_note_count": None,
        "front_note_count": None,
        "left_note_count": None,
        "right_note_count": None,
        "side_note_count": None,
        "front_side_ratio": None,
        "pure_front": None,
        "pure_side": None,
        "has_tap": None,
        "has_hold": None,
        "has_chain": None,
    }


def parse_chart(xml_path: Path, charts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    song_id = xml_path.parent.name
    cid = xml_path.stem
    metadata = charts.get(cid)
    row = empty_inventory_row(song_id, cid, xml_path, metadata)
    issues: list[str] = []

    if metadata and metadata["song_id"] != song_id:
        issues.append("metadata_song_id_mismatch")

    try:
        raw_xml = xml_path.read_bytes()
        root = ET.fromstring(raw_xml)
    except (ET.ParseError, OSError) as error:
        repaired_xml = re.sub(
            br"encoding=[\"']utf-16[\"']",
            b'encoding="utf-8"',
            raw_xml if "raw_xml" in locals() else b"",
            count=1,
            flags=re.IGNORECASE,
        )
        if repaired_xml != (raw_xml if "raw_xml" in locals() else b""):
            try:
                root = ET.fromstring(repaired_xml)
                issues.append("repaired_incorrect_utf16_declaration")
            except ET.ParseError:
                row["validation_issues"] = f"xml_parse_error:{error}"
                return row
        else:
            row["validation_issues"] = f"xml_parse_error:{error}"
            return row

    row["parse_ok"] = True
    row["map_id"] = root.findtext("m_mapID") or ""
    row["map_path"] = root.findtext("m_path") or ""
    side_counts: dict[str, Counter[str]] = {}
    for side, xpath in SIDE_PATHS.items():
        assets = list(root.findall(xpath))
        counts, side_issues = count_side_assets(assets)
        side_counts[side] = counts
        issues.extend(f"{side}:{issue}" for issue in side_issues)

    known_types = {"NORMAL", "HOLD", "CHAIN", "SUB"}
    observed_types = set().union(*(set(counts) for counts in side_counts.values()))
    for note_type in sorted(observed_types - known_types):
        issues.append(f"unknown_note_type:{note_type or '<blank>'}")

    def total(note_type: str) -> int:
        return sum(counts[note_type] for counts in side_counts.values())

    def game_notes(side: str) -> int:
        counts = side_counts[side]
        return counts["NORMAL"] + counts["CHAIN"] + 2 * counts["HOLD"]

    tap_count = total("NORMAL")
    hold_count = total("HOLD")
    chain_count = total("CHAIN")
    sub_count = total("SUB")
    front_notes = game_notes("front")
    left_notes = game_notes("left")
    right_notes = game_notes("right")
    side_notes = left_notes + right_notes
    game_note_count = front_notes + side_notes

    if hold_count != sub_count:
        issues.append("global_hold_sub_count_mismatch")
    if game_note_count != tap_count + chain_count + 2 * hold_count:
        issues.append("game_note_formula_mismatch")

    blocking_issues = [issue for issue in issues if issue.startswith("unknown_note_type:")]
    row.update(
        {
            "clean_for_stats": not blocking_issues,
            "validation_issues": ";".join(sorted(set(issues))),
            "tap_count": tap_count,
            "hold_count": hold_count,
            "chain_count": chain_count,
            "sub_count": sub_count,
            "semantic_event_count": tap_count + hold_count + chain_count,
            "game_note_count": game_note_count,
            "front_note_count": front_notes,
            "left_note_count": left_notes,
            "right_note_count": right_notes,
            "side_note_count": side_notes,
            "front_side_ratio": math.inf if side_notes == 0 and front_notes > 0 else (front_notes / side_notes if side_notes else None),
            "pure_front": front_notes > 0 and side_notes == 0,
            "pure_side": front_notes == 0 and side_notes > 0,
            "has_tap": tap_count > 0,
            "has_hold": hold_count > 0,
            "has_chain": chain_count > 0,
        }
    )
    return row


def csv_value(value: Any) -> Any:
    if value is math.inf or value == math.inf:
        return "INF"
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def write_inventory(rows: list[dict[str, Any]]) -> None:
    path = OUTPUT_DIR / "chart_note_inventory.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column)) for column in CSV_COLUMNS})


def write_missing_metadata_songs(rows: list[dict[str, Any]]) -> int:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["metadata_status"] == "missing":
            grouped[row["song_id"]].append(row)

    columns = [
        "song_id",
        "xml_count",
        "map_paths",
        "map_ids",
        "cids",
        "folder",
        "has_music",
        "has_preview",
        "has_background",
        "files",
    ]
    output_path = OUTPUT_DIR / "missing_metadata_songs.csv"
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for song_id in sorted(grouped):
            song_rows = grouped[song_id]
            folder = SET_RAW / song_id
            files = actual_files(folder)
            lower_files = [name.lower() for name in files]
            writer.writerow(
                {
                    "song_id": song_id,
                    "xml_count": len(song_rows),
                    "map_paths": " | ".join(sorted({row["map_path"] for row in song_rows if row["map_path"]})),
                    "map_ids": " | ".join(sorted({row["map_id"] for row in song_rows if row["map_id"]})),
                    "cids": " | ".join(sorted(row["cid"] for row in song_rows)),
                    "folder": str(folder),
                    "has_music": any(name.startswith(song_id.lower() + "m.") for name in lower_files),
                    "has_preview": any(name.startswith(song_id.lower() + "p.") for name in lower_files),
                    "has_background": any(name.startswith(song_id.lower() + "c.") for name in lower_files),
                    "files": " | ".join(files),
                }
            )
    return len(grouped)


def md_escape(value: Any) -> str:
    if value is None or value == "":
        return "-"
    if value == math.inf:
        return "∞"
    return str(value).replace("|", "\\|").replace("\n", " ")


def chart_label(row: dict[str, Any]) -> str:
    title = row.get("music_title") or row.get("map_path") or row["song_id"]
    diff = row.get("difficulty_name") or "UNKNOWN"
    level = row.get("difficulty_value")
    return f"{title} [{diff}{f' {level}' if level is not None else ''}]"


def ranking_table(rows: list[dict[str, Any]], metric: str, reverse: bool, ratio: bool = False) -> str:
    if ratio:
        candidates = [row for row in rows if row["front_side_ratio"] is not None]
        candidates.sort(
            key=lambda row: (row["front_side_ratio"], row["game_note_count"], row["cid"]),
            reverse=reverse,
        )
    else:
        candidates = list(rows)
        candidates.sort(
            key=lambda row: (row[metric], row["game_note_count"], row["cid"]),
            reverse=reverse,
        )
    selected = candidates[:10]
    lines = [
        "| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(selected, 1):
        ratio_value = row["front_side_ratio"]
        ratio_text = "∞" if ratio_value == math.inf else (f"{ratio_value:.4f}" if ratio_value is not None else "-")
        lines.append(
            "| " + " | ".join(
                [
                    str(index),
                    md_escape(chart_label(row)),
                    f"`{row['cid']}`",
                    str(row["game_note_count"]),
                    str(row["front_note_count"]),
                    str(row["left_note_count"]),
                    str(row["right_note_count"]),
                    str(row["side_note_count"]),
                    ratio_text,
                ]
            ) + " |"
        )
    return "\n".join(lines)


def sample_table(rows: list[dict[str, Any]], limit: int = 10) -> str:
    lines = [
        "| 谱面 | CID | 总物量 | Tap | Hold | Chain | 正面 | 侧面 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows[:limit]:
        lines.append(
            "| " + " | ".join(
                [
                    md_escape(chart_label(row)),
                    f"`{row['cid']}`",
                    str(row["game_note_count"]),
                    str(row["tap_count"]),
                    str(row["hold_count"]),
                    str(row["chain_count"]),
                    str(row["front_note_count"]),
                    str(row["side_note_count"]),
                ]
            ) + " |"
        )
    return "\n".join(lines)


def build_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean_rows = [row for row in rows if row["clean_for_stats"]]
    clean_with_metadata = [row for row in clean_rows if row["metadata_status"] == "matched"]
    difficulty_counts = Counter(row["difficulty_name"] for row in clean_with_metadata)
    pure_front = [row for row in clean_rows if row["pure_front"]]
    pure_side = [row for row in clean_rows if row["pure_side"]]
    no_tap = [row for row in clean_rows if not row["has_tap"]]
    no_hold = [row for row in clean_rows if not row["has_hold"]]
    no_chain = [row for row in clean_rows if not row["has_chain"]]

    report = [
        "# `set_raw` 谱面物量统计",
        "",
        "> 统计口径：`game_note_count = Tap + Chain + 2 × Hold`。Hold 的头尾各计一个 note；SUB 不再额外重复计数。",
        "> 排名总体：XML 可解析且 note 类型可识别的全部 `set_raw` 谱面。HOLD/SUB 异常保留警告并继续按每个 HOLD 两个 note 统计。难度统计只使用成功关联 `list.xlsx` 的谱面。",
        "",
        "## 总体",
        "",
        f"- 扫描 XML：{len(rows)}",
        f"- 可用于本次统计：{len(clean_rows)}",
        f"- 成功关联元数据：{len(clean_with_metadata)}",
        f"- 无元数据但 XML 可统计：{sum(row['metadata_status'] == 'missing' for row in clean_rows)}",
        f"- 未通过结构验证：{sum(not row['clean_for_stats'] for row in rows)}",
        f"- 可统计但带结构警告：{sum(row['clean_for_stats'] and bool(row['validation_issues']) for row in rows)}",
        "",
        "## 各难度谱面数",
        "",
        "| 难度 | 数量 |",
        "|---|---:|",
    ]
    for difficulty in DIFFICULTY_NAMES.values():
        report.append(f"| {difficulty} | {difficulty_counts[difficulty]} |")

    sections = [
        ("总物量最多前十", ranking_table(clean_rows, "game_note_count", True)),
        ("总物量最少前十", ranking_table(clean_rows, "game_note_count", False)),
        ("正面 note 最多前十", ranking_table(clean_rows, "front_note_count", True)),
        ("正面 note 最少前十", ranking_table(clean_rows, "front_note_count", False)),
        ("侧面 note（左 + 右）最多前十", ranking_table(clean_rows, "side_note_count", True)),
        ("侧面 note（左 + 右）最少前十", ranking_table(clean_rows, "side_note_count", False)),
        ("正侧比最高前十", ranking_table(clean_rows, "front_side_ratio", True, ratio=True)),
        ("正侧比最低前十", ranking_table(clean_rows, "front_side_ratio", False, ratio=True)),
    ]
    for title, table in sections:
        report.extend(["", f"## {title}", "", table])

    special_groups = [
        ("纯正面谱面", pure_front),
        ("纯侧面谱面", pure_side),
        ("没有 Tap 的谱面", no_tap),
        ("没有 Hold 的谱面", no_hold),
        ("没有 Chain 的谱面", no_chain),
    ]
    report.extend(["", "## 特殊谱面", ""])
    for title, group in special_groups:
        group.sort(key=lambda row: (-row["game_note_count"], row["cid"]))
        report.extend([f"### {title}：{len(group)} 张", "", sample_table(group), ""])

    (OUTPUT_DIR / "statistics.md").write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    return {
        "scanned_xml": len(rows),
        "clean_for_stats": len(clean_rows),
        "matched_metadata": len(clean_with_metadata),
        "missing_metadata": sum(row["metadata_status"] == "missing" for row in clean_rows),
        "invalid_xml_or_structure": sum(not row["clean_for_stats"] for row in rows),
        "statistical_rows_with_warnings": sum(
            row["clean_for_stats"] and bool(row["validation_issues"]) for row in rows
        ),
        "difficulty_counts": dict(difficulty_counts),
        "pure_front": len(pure_front),
        "pure_side": len(pure_side),
        "no_tap": len(no_tap),
        "no_hold": len(no_hold),
        "no_chain": len(no_chain),
    }


def actual_files(folder: Path) -> list[str]:
    return sorted(entry.name for entry in folder.iterdir() if entry.is_file())


def build_anomaly_report(
    songs: dict[str, dict[str, Any]],
    charts: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    duplicate_chart_ids: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_dirs = {entry.name: entry for entry in SET_RAW.iterdir() if entry.is_dir()}
    missing_non_test = [
        song
        for song_id, song in songs.items()
        if song_id not in raw_dirs and song["info"].get("isTest") is False
    ]

    resource_exception_ids = [
        "5ce93ccdb9ced61d13367add",
        "5fb6f1bd2496ed90dd82446e",
        "668f4cb9cf41b443ea4688c6",
    ]
    resource_exceptions = []
    for song_id in resource_exception_ids:
        folder = raw_dirs[song_id]
        song = songs.get(song_id, {})
        resource_exceptions.append(
            {
                "song_id": song_id,
                "music_title": song.get("music_title", ""),
                "folder": str(folder),
                "files": actual_files(folder),
            }
        )

    unranked_positive_r = [
        chart
        for chart in charts.values()
        if chart["is_ranked"] is False and chart["r_value"] > 0
    ]

    invalid_rows = [row for row in rows if not row["clean_for_stats"]]
    warning_rows = [row for row in rows if row["clean_for_stats"] and row["validation_issues"]]
    lines = [
        "# 数据例外明细",
        "",
        "## `info.isTest=false` 但本地无目录",
        "",
    ]
    for song in missing_non_test:
        lines.extend(
            [
                f"- `_id`: `{song['song_id']}`",
                f"- 曲名：{song['music_title']}",
                f"- 曲师：{song['composer_name']}",
                f"- 谱师：{song['noter_name']}",
                f"- Ranked：{str(song['is_ranked']).lower()}",
                f"- `info.shortId`: `{song['info'].get('shortId', '')}`",
                "- chart：" + ", ".join(f"`{item['cid']}`" for item in song["chart_items"]),
                "- `set_raw` 中找不到对应歌曲目录。",
                "",
            ]
        )

    lines.extend(["## 正常资源命名规则的 3 个例外", ""])
    for item in resource_exceptions:
        lines.extend(
            [
                f"### {item['music_title'] or item['song_id']}",
                "",
                f"- `_id`: `{item['song_id']}`",
                f"- 目录：`{item['folder']}`",
                "- 实际文件：",
            ]
        )
        lines.extend(f"  - `{name}`" for name in item["files"])
        lines.append("")

    lines.extend(["## Unranked 但 `rValue > 0`", ""])
    for chart in unranked_positive_r:
        lines.extend(
            [
                f"- 歌曲：{chart['music_title']} (`{chart['song_id']}`)",
                f"- 谱面：`{chart['cid']}`，{chart['difficulty_name']} {chart['difficulty_value']}",
                f"- `isRanked=false`，`rValue={chart['r_value']}`",
                f"- 文件：`{SET_RAW / chart['song_id'] / (chart['cid'] + '.xml')}`",
                "",
            ]
        )

    lines.extend(["## XML 结构验证例外", ""])
    if invalid_rows:
        lines.extend(
            [
                "| 谱面 | CID | 错误 | 文件 |",
                "|---|---|---|---|",
            ]
        )
        for row in invalid_rows:
            lines.append(
                f"| {md_escape(chart_label(row))} | `{row['cid']}` | "
                f"{md_escape(row['validation_issues'])} | `{row['xml_path']}` |"
            )
    else:
        lines.append("- 无。全部 XML 均通过本次物量统计所需的结构验证。")
    lines.append("")

    lines.extend(["## 可统计但需保留的 XML 警告", ""])
    if warning_rows:
        lines.extend(
            [
                "| 谱面 | CID | 警告 | 文件 |",
                "|---|---|---|---|",
            ]
        )
        for row in warning_rows:
            lines.append(
                f"| {md_escape(chart_label(row))} | `{row['cid']}` | "
                f"{md_escape(row['validation_issues'])} | `{row['xml_path']}` |"
            )
    else:
        lines.append("- 无。")
    lines.append("")

    if duplicate_chart_ids:
        lines.extend(["## 重复 CID", ""])
        for item in duplicate_chart_ids:
            lines.append(f"- `{item['cid']}`：{', '.join(item['song_ids'])}")
        lines.append("")

    (OUTPUT_DIR / "anomalies.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return {
        "missing_non_test": [song["song_id"] for song in missing_non_test],
        "resource_exceptions": resource_exceptions,
        "unranked_positive_r": [
            {
                "song_id": chart["song_id"],
                "cid": chart["cid"],
                "music_title": chart["music_title"],
                "difficulty_name": chart["difficulty_name"],
                "difficulty_value": chart["difficulty_value"],
                "r_value": chart["r_value"],
            }
            for chart in unranked_positive_r
        ],
        "invalid_xml_or_structure": [
            {"xml_path": row["xml_path"], "issues": row["validation_issues"]}
            for row in invalid_rows
        ],
        "statistical_rows_with_warnings": [
            {"xml_path": row["xml_path"], "issues": row["validation_issues"]}
            for row in warning_rows
        ],
        "duplicate_chart_ids": duplicate_chart_ids,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    songs, charts, duplicate_chart_ids = load_metadata()
    xml_paths = sorted(SET_RAW.glob("*/*.xml"), key=lambda item: (item.parent.name, item.name))
    rows = [parse_chart(xml_path, charts) for xml_path in xml_paths]
    write_inventory(rows)
    missing_metadata_song_count = write_missing_metadata_songs(rows)
    statistics = build_statistics(rows)
    statistics["missing_metadata_songs"] = missing_metadata_song_count
    anomalies = build_anomaly_report(songs, charts, rows, duplicate_chart_ids)
    summary = {
        "data_root": str(DATA_ROOT),
        "set_raw": str(SET_RAW),
        "note_count_formula": "tap + chain + 2 * hold",
        "statistics": statistics,
        "anomalies": anomalies,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(statistics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
