from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dyffusion.rhythm_data import read_manifest


DIFFICULTY_PRIORITY = {"HARD": 3, "MEGA": 4, "GIGA": 5, "TERA": 6}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the fixed listening set from selected songs.")
    parser.add_argument("--input", type=Path, default=Path("work/selected_maps.txt"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument(
        "--overrides", type=Path, default=Path("configs/difficulty_overrides.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("configs/quality_listening_set.csv")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/quality/listening_set_build.json")
    )
    return parser.parse_args()


def parse_selection(path: Path) -> list[dict[str, str]]:
    group = ""
    rows = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line in {"Ranked", "Unranked"}:
            group = line.lower()
            continue
        if not group:
            raise ValueError("selection entry appears before Ranked/Unranked header")
        parts = raw_line.split("\t", 1)
        if len(parts) != 2:
            raise ValueError(f"expected song_id and title separated by a tab: {raw_line!r}")
        rows.append({"song_id": parts[0].strip(), "selected_title": parts[1].strip(), "group": group})
    return rows


def main() -> int:
    args = parse_args()
    selections = parse_selection(args.input)
    manifest = read_manifest(args.manifest)
    overrides = json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides.exists() else {}
    by_song: dict[str, list[dict[str, str]]] = {}
    for row in manifest:
        by_song.setdefault(row["song_id"], []).append(row)

    resolved = []
    unavailable = []
    for selection in selections:
        candidates = [
            row for row in by_song.get(selection["song_id"], [])
            if row["difficulty_name"] in DIFFICULTY_PRIORITY
        ]
        if not candidates:
            unavailable.append(
                {
                    **selection,
                    "reason": "not present in rhythm manifest; source XML is unavailable or excluded",
                }
            )
            continue

        def rank(row: dict[str, str]) -> tuple[int, int, float, str]:
            override = overrides.get(row["cid"], {})
            integer_level = int(override.get("difficulty_value", row["difficulty_value"]))
            exact_level = float(row["r_value_training"])
            return (
                DIFFICULTY_PRIORITY[row["difficulty_name"]],
                integer_level,
                exact_level,
                row["cid"],
            )

        row = max(candidates, key=rank)
        override = overrides.get(row["cid"], {})
        tags = [selection["group"], row["difficulty_name"].lower()]
        if override:
            tags.append("difficulty_override")
        resolved.append(
            {
                "cid": row["cid"],
                "evaluation_group": selection["group"],
                "tags": ";".join(tags),
                "reason": "classic comprehensive coverage selection",
                "reference_cid": "",
                "enabled": "true",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ("cid", "evaluation_group", "tags", "reason", "reference_cid", "enabled")
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(resolved)
    payload = {
        "source": str(args.input.resolve()),
        "selected_song_count": len(selections),
        "resolved_chart_count": len(resolved),
        "evaluation_group_counts": {
            group: sum(row["evaluation_group"] == group for row in resolved)
            for group in ("ranked", "unranked")
        },
        "unavailable": unavailable,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
