from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit same-song reference-chart coverage.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v2_ms\rhythm_manifest.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/training/reference_coverage.json")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    splits = {}
    combinations: Counter[str] = Counter()
    for split in ("train", "validation", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in split_rows:
            groups[row["song_id"]].append(row)
        multi = [group for group in groups.values() if len(group) > 1]
        charts_with_reference = sum(len(group) for group in multi)
        splits[split] = {
            "charts": len(split_rows),
            "songs": len(groups),
            "multi_difficulty_songs": len(multi),
            "charts_with_same_song_reference": charts_with_reference,
            "chart_coverage": charts_with_reference / max(1, len(split_rows)),
            "max_difficulties": max(map(len, groups.values())),
        }
        if split == "train":
            for group in multi:
                combinations["+".join(sorted({row["difficulty_name"] for row in group}))] += 1
    result = {
        "manifest": str(args.manifest.resolve()),
        "splits": splits,
        "train_difficulty_combinations": [
            {"combination": combination, "songs": count}
            for combination, count in combinations.most_common()
        ],
        "decision": (
            "Reference charts are optional: use a dropout-trained branch and preserve "
            "reference-free inference. Never move siblings across song-level splits."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
