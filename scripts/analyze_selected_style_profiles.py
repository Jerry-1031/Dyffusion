from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from dyffusion.rhythm_data import read_events, read_manifest
from dyffusion.style_metrics import robust_scales, style_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Ranked/Unranked style profiles from selected maps.")
    parser.add_argument(
        "--listening-set", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quality/selected_style_profiles.json")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/quality/selected_style_profiles.md")
    )
    return parser.parse_args()


def median_profile(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: statistics.median(row[key] for row in rows) for key in rows[0]}


def main() -> int:
    args = parse_args()
    listening = json.loads(args.listening_set.read_text(encoding="utf-8"))
    by_cid = {row["cid"]: row for row in read_manifest(args.manifest)}
    items = []
    groups: dict[str, list[dict[str, float]]] = {"ranked": [], "unranked": []}
    for item in listening["items"]:
        row = by_cid[item["cid"]]
        features = style_features(
            read_events(Path(row["events_path"]))["events"],
            round(float(row["audio_duration_seconds"]) * 1000),
        )
        groups[item["evaluation_group"]].append(features)
        items.append({"cid": item["cid"], "music_title": item["music_title"], "group": item["evaluation_group"], "features": features})
    profiles = {group: median_profile(rows) for group, rows in groups.items()}
    scales = robust_scales([item["features"] for item in items])
    differences = sorted(
        (
            {
                "feature": key,
                "ranked_median": profiles["ranked"][key],
                "unranked_median": profiles["unranked"][key],
                "standardized_unranked_minus_ranked": (
                    profiles["unranked"][key] - profiles["ranked"][key]
                )
                / scales[key],
            }
            for key in scales
        ),
        key=lambda row: abs(row["standardized_unranked_minus_ranked"]),
        reverse=True,
    )
    payload = {
        "counts": {group: len(rows) for group, rows in groups.items()},
        "profiles": profiles,
        "robust_scales": scales,
        "group_differences": differences,
        "items": items,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Selected-map style profiles",
        "",
        f"Profiles use {len(groups['ranked'])} Ranked-style and {len(groups['unranked'])} Unranked-style selected maps.",
        "They describe group medians, not hard playability rules.",
        "",
        "| Feature | Ranked median | Unranked median | Robust difference |",
        "|---|---:|---:|---:|",
    ]
    for row in differences[:15]:
        lines.append(
            f"| {row['feature']} | {row['ranked_median']:.4f} | {row['unranked_median']:.4f} | "
            f"{row['standardized_unranked_minus_ranked']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "Positive differences are more prominent in the selected Unranked-style group. "
            "Use these only as candidate-ranking signals until human A/B feedback confirms them.",
            "",
        ]
    )
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
