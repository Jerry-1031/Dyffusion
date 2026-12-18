from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dyffusion.rhythm_data import read_manifest, read_song_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve and validate the fixed quality listening set.")
    parser.add_argument(
        "--input", type=Path, default=Path("configs/quality_listening_set.csv")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument(
        "--variable-song-ids",
        type=Path,
        default=Path("work/tempo_map_inference/output/offgrid_audit/likely_variable_songs.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--overrides", type=Path, default=Path("configs/difficulty_overrides.json")
    )
    return parser.parse_args()


def enabled(value: str) -> bool:
    return value.strip().lower() not in {"0", "false", "no", "off"}


def main() -> int:
    args = parse_args()
    manifest = read_manifest(args.manifest)
    by_cid = {row["cid"]: row for row in manifest}
    variable_song_ids = read_song_ids(args.variable_song_ids)
    overrides = json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides.exists() else {}
    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        selections = [row for row in csv.DictReader(handle) if enabled(row.get("enabled", "1"))]

    seen: set[str] = set()
    items = []
    for selection in selections:
        cid = selection["cid"].strip()
        if not cid or cid in seen:
            raise ValueError(f"empty or duplicate CID: {cid!r}")
        if cid not in by_cid:
            raise ValueError(f"CID is not in the rhythm manifest: {cid}")
        seen.add(cid)
        row = by_cid[cid]
        override = overrides.get(cid, {})
        reference_cid = selection.get("reference_cid", "").strip()
        if reference_cid:
            reference = by_cid.get(reference_cid)
            if reference is None or reference["song_id"] != row["song_id"]:
                raise ValueError(f"reference {reference_cid} is not a sibling of {cid}")
        items.append(
            {
                "cid": cid,
                "song_id": row["song_id"],
                "music_title": row["music_title"],
                "composer_name": row["composer_name"],
                "ranked": row["is_ranked"].lower() == "true",
                "evaluation_group": selection.get("evaluation_group", "").strip()
                or ("ranked" if row["is_ranked"].lower() == "true" else "unranked"),
                "difficulty": row["difficulty_name"],
                "difficulty_value": int(override.get("difficulty_value", row["difficulty_value"])),
                "difficulty_value_manifest": int(row["difficulty_value"]),
                "r_value": float(row["r_value_training"]),
                "left_region": row["left_region"],
                "right_region": row["right_region"],
                "variable_candidate": row["song_id"] in variable_song_ids,
                "tags": [tag.strip() for tag in selection.get("tags", "").split(";") if tag.strip()],
                "reason": selection.get("reason", "").strip(),
                "reference_cid": reference_cid or None,
            }
        )

    ranked = sum(item["ranked"] for item in items)
    evaluation_ranked = sum(item["evaluation_group"] == "ranked" for item in items)
    payload = {
        "source": str(args.input.resolve()),
        "count": len(items),
        "ranked_count": ranked,
        "unranked_count": len(items) - ranked,
        "evaluation_ranked_count": evaluation_ranked,
        "evaluation_unranked_count": len(items) - evaluation_ranked,
        "metadata_group_mismatch_count": sum(
            item["ranked"] != (item["evaluation_group"] == "ranked") for item in items
        ),
        "variable_candidate_count": sum(item["variable_candidate"] for item in items),
        "items": items,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "items"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
