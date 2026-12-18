from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from dyffusion.count_prior import count_prior_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit or apply a metadata count prior.")
    parser.add_argument("--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv"))
    parser.add_argument("--planner-results", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def metrics(targets: list[int], predictions: list[int]) -> dict[str, float]:
    errors = [prediction - target for prediction, target in zip(predictions, targets)]
    target_mean = sum(targets) / max(1, len(targets))
    prediction_mean = sum(predictions) / max(1, len(predictions))
    covariance = sum(
        (target - target_mean) * (prediction - prediction_mean)
        for target, prediction in zip(targets, predictions)
    )
    target_variance = sum((target - target_mean) ** 2 for target in targets)
    prediction_variance = sum((prediction - prediction_mean) ** 2 for prediction in predictions)
    return {
        "charts": len(targets),
        "target_total": sum(targets),
        "prediction_total": sum(predictions),
        "bias": sum(errors) / max(1, len(errors)),
        "mae": sum(abs(error) for error in errors) / max(1, len(errors)),
        "wmape": sum(abs(error) for error in errors) / max(1, sum(targets)),
        "mean_ratio": sum(
            prediction / max(1, target) for prediction, target in zip(predictions, targets)
        ) / max(1, len(targets)),
        "correlation": covariance / math.sqrt(max(1e-12, target_variance * prediction_variance)),
    }


def main() -> int:
    args = parse_args()
    manifest = read_manifest(args.manifest)
    manifest_by_cid = {row["cid"]: row for row in manifest}
    planner_payload = json.loads(args.planner_results.read_text(encoding="utf-8"))
    planner_rows = planner_payload["selected"]["per_chart"]
    selected_manifest = [manifest_by_cid[row["cid"]] for row in planner_rows]
    targets = [int(row["target"]) for row in planner_rows]
    planner_predictions = [int(row["prediction"]) for row in planner_rows]

    if args.model:
        calibration = json.loads(args.model.read_text(encoding="utf-8"))["calibration"]
        coefficients = np.asarray(calibration["coefficients"], dtype=np.float64)
        metadata_scale = float(calibration["metadata_scale"])
        alpha = float(calibration["planner_weight"])
    else:
        train_rows = [row for row in manifest if row["split"] == "train" and int(row["event_count"]) > 0]
        matrix = np.asarray([count_prior_features(row) for row in train_rows], dtype=np.float64)
        target_log = np.log1p(np.asarray([int(row["event_count"]) for row in train_rows], dtype=np.float64))
        ridge = np.eye(matrix.shape[1], dtype=np.float64) * 1e-3
        ridge[0, 0] = 0.0
        coefficients = np.linalg.solve(matrix.T @ matrix + ridge, matrix.T @ target_log)
        raw_metadata = np.expm1(np.asarray([count_prior_features(row) for row in selected_manifest]) @ coefficients)
        metadata_scale = sum(targets) / max(1e-12, float(raw_metadata.sum()))
        metadata_predictions = np.maximum(0, np.rint(raw_metadata * metadata_scale)).astype(int).tolist()
        candidates = []
        for index in range(41):
            candidate_alpha = index / 40
            predictions = [
                round(candidate_alpha * planner + (1 - candidate_alpha) * metadata)
                for planner, metadata in zip(planner_predictions, metadata_predictions)
            ]
            candidates.append((metrics(targets, predictions)["wmape"], candidate_alpha))
        _, alpha = min(candidates)

    raw_metadata = np.expm1(np.asarray([count_prior_features(row) for row in selected_manifest]) @ coefficients)
    metadata_predictions = np.maximum(0, np.rint(raw_metadata * metadata_scale)).astype(int).tolist()
    blended_predictions = [
        round(alpha * planner + (1 - alpha) * metadata)
        for planner, metadata in zip(planner_predictions, metadata_predictions)
    ]
    output = {
        "split": planner_payload["split"],
        "planner_results": str(args.planner_results.resolve()),
        "source_model": str(args.model.resolve()) if args.model else None,
        "calibration": {
            "coefficients": coefficients.tolist(),
            "metadata_scale": metadata_scale,
            "planner_weight": alpha,
        },
        "planner": metrics(targets, planner_predictions),
        "metadata": metrics(targets, metadata_predictions),
        "blended": metrics(targets, blended_predictions),
        "per_chart": [
            {
                "cid": row["cid"],
                "music_title": row["music_title"],
                "target": target,
                "planner": planner,
                "metadata": metadata,
                "blended": blended,
            }
            for row, target, planner, metadata, blended in zip(
                planner_rows,
                targets,
                planner_predictions,
                metadata_predictions,
                blended_predictions,
            )
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "per_chart"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
