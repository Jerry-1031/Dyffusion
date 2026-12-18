from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dyffusion.rhythm_data import read_events, read_manifest
from dyffusion.style_metrics import robust_scales, style_distance, style_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare blind candidates to selected-map style profiles.")
    parser.add_argument(
        "--pack", type=Path, default=Path("outputs/quality/blind_v11_vs_v2")
    )
    parser.add_argument(
        "--listening-set", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quality/blind_v11_vs_v2/style_alignment.json")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    listening = json.loads(args.listening_set.read_text(encoding="utf-8"))
    assignments = json.loads((args.pack / "_private" / "assignments.json").read_text(encoding="utf-8"))[
        "assignments"
    ]
    by_cid = {row["cid"]: row for row in read_manifest(args.manifest)}
    item_by_cid = {item["cid"]: item for item in listening["items"]}
    source_features = {}
    for cid, item in item_by_cid.items():
        row = by_cid[cid]
        source_features[cid] = style_features(
            read_events(Path(row["events_path"]))["events"],
            round(float(row["audio_duration_seconds"]) * 1000),
        )
    scales = robust_scales(list(source_features.values()))
    results = []
    model_distances: dict[str, list[float]] = {}
    model_wins: Counter[str] = Counter()
    for blind_id, mapping in assignments.items():
        cid = mapping["cid"]
        candidates = {}
        for label in ("A", "B"):
            payload = json.loads((args.pack / "_private" / f"{blind_id}_{label}.json").read_text(encoding="utf-8"))
            features = style_features(payload["events"], int(payload["audio_duration_ms"]))
            model = mapping[label]
            distance = style_distance(features, source_features[cid], scales)
            candidates[label] = {"model": model, "style_distance": distance, "features": features}
            model_distances.setdefault(model, []).append(distance)
        winner = min(candidates, key=lambda label: candidates[label]["style_distance"])
        model_wins[candidates[winner]["model"]] += 1
        results.append(
            {
                "blind_id": blind_id,
                "cid": cid,
                "music_title": item_by_cid[cid]["music_title"],
                "evaluation_group": item_by_cid[cid]["evaluation_group"],
                "source_features": source_features[cid],
                "candidates": candidates,
                "style_distance_winner": winner,
            }
        )
    summary = {
        model: {
            "mean_style_distance": sum(values) / len(values),
            "wins": model_wins[model],
        }
        for model, values in model_distances.items()
    }
    payload = {"summary": summary, "feature_scales": scales, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
