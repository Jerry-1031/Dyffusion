from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the human A/B review sheet for a blind pack.")
    parser.add_argument(
        "--manifest", type=Path, default=Path("outputs/quality/blind_v11_vs_v2/manifest.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quality/blind_v11_vs_v2/reviews.csv")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = []
    for row in rows:
        output.append(
            {
                "blind_id": row["blind_id"],
                "music_title": row["music_title"],
                "evaluation_group": row["evaluation_group"],
                "difficulty": row["difficulty"],
                "difficulty_value": row["difficulty_value"],
                "reviewer": "",
                "overall": "",
                "rhythm": "",
                "readability": "",
                "three_side_layout": "",
                "geometry": "",
                "difficulty_fit": "",
                "critical_issue_a": "",
                "critical_issue_b": "",
                "notes": "",
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    print(f"wrote {len(output)} review rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
