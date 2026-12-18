from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch

from dyffusion.rhythm_data import AbsoluteTimeRhythmWindowDataset, build_rhythm_dataset
from dyffusion.rhythm_model import RhythmPlanner
from generate_full_song import ownership_intervals, window_starts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate full-song planner event counts.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--stride-ms", type=int, default=6000)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def count_metrics(rows: list[dict[str, float]], predictions: list[int]) -> dict[str, float]:
    targets = [int(row["target_events"]) for row in rows]
    errors = [prediction - target for prediction, target in zip(predictions, targets)]
    absolute = [abs(error) for error in errors]
    mean_target = sum(targets) / max(1, len(targets))
    prediction_mean = sum(predictions) / max(1, len(predictions))
    target_variance = sum((value - mean_target) ** 2 for value in targets)
    prediction_variance = sum((value - prediction_mean) ** 2 for value in predictions)
    covariance = sum(
        (target - mean_target) * (prediction - prediction_mean)
        for target, prediction in zip(targets, predictions)
    )
    correlation = covariance / math.sqrt(max(1e-12, target_variance * prediction_variance))
    return {
        "charts": len(rows),
        "target_total": sum(targets),
        "prediction_total": sum(predictions),
        "bias": sum(errors) / max(1, len(errors)),
        "mae": sum(absolute) / max(1, len(absolute)),
        "wmape": sum(absolute) / max(1, sum(targets)),
        "mean_ratio": sum(
            prediction / max(1, target) for prediction, target in zip(predictions, targets)
        ) / max(1, len(targets)),
        "correlation": correlation,
    }


def evaluate_candidate(
    rows: list[dict[str, object]], method: str, threshold: float, scale: float
) -> dict[str, object]:
    raw = [
        sum(
            max(1.0, float(item[f"count_{method}"]))
            for item in row["bins"]
            if float(item["fine_probability"]) >= threshold
        )
        for row in rows
    ]
    predictions = [max(0, round(value * scale)) for value in raw]
    metrics = count_metrics(rows, predictions)
    ordinary_indices = [index for index, row in enumerate(rows) if int(row["max_bin_count"]) < 8]
    burst_indices = [index for index, row in enumerate(rows) if int(row["max_bin_count"]) >= 8]
    output: dict[str, object] = {
        "method": method,
        "threshold": threshold,
        "scale": scale,
        **metrics,
    }
    for name, indices in (("ordinary", ordinary_indices), ("burst", burst_indices)):
        selected_rows = [rows[index] for index in indices]
        selected_predictions = [predictions[index] for index in indices]
        if selected_rows:
            output[name] = count_metrics(selected_rows, selected_predictions)
    output["per_chart"] = [
        {
            "cid": row["cid"],
            "music_title": row["music_title"],
            "target": int(row["target_events"]),
            "prediction": prediction,
            "max_bin_count": int(row["max_bin_count"]),
        }
        for row, prediction in zip(rows, predictions)
    ]
    return output


@torch.inference_mode()
def collect_rows(
    checkpoint: dict[str, object], split: str, stride_ms: int, device: torch.device
) -> list[dict[str, object]]:
    config = checkpoint["config"]
    data_config = config["dataset"]
    dataset = build_rhythm_dataset(
        data_config,
        split=split,
        cached_only=True,
        windows_per_chart=1,
        seed=int(config["training"]["seed"]),
    )
    if not isinstance(dataset, AbsoluteTimeRhythmWindowDataset):
        raise ValueError("full-song calibration requires the absolute-time dataset")
    input_dim = int(data_config["n_mels"]) * dataset.fine_bins_per_coarse
    model = RhythmPlanner(n_mels=input_dim, **config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows: list[dict[str, object]] = []
    for row_index, row in enumerate(dataset.rows):
        duration_ms = math.ceil(float(row["audio_duration_seconds"]) * 1000)
        starts = window_starts(duration_ms, dataset.window_ms, stride_ms, dataset.coarse_bin_ms)
        intervals = ownership_intervals(starts, dataset.window_ms, duration_ms, dataset.coarse_bin_ms)
        bins: list[dict[str, float]] = []
        _, raw_events = dataset._load_row_payload(row_index)
        target_total = len(raw_events)
        raw_bin_counts = Counter(
            int(event["time_ms"]) // dataset.coarse_bin_ms for event in raw_events
        )
        max_bin_count = max(raw_bin_counts.values(), default=0)
        window_samples = [dataset.get_window(row_index, start_ms) for start_ms in starts]
        for chunk_start in range(0, len(window_samples), 16):
            chunk = window_samples[chunk_start : chunk_start + 16]
            chunk_intervals = intervals[chunk_start : chunk_start + 16]
            batch = {
                key: torch.stack([sample[key] for sample in chunk]).to(device)
                for key in (
                    "mel",
                    "valid_mask",
                    "difficulty",
                    "ranked",
                    "left_region",
                    "right_region",
                    "rhythm_features",
                )
            }
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                outputs = model(
                    batch["mel"],
                    batch["valid_mask"],
                    batch["difficulty"],
                    batch["ranked"],
                    batch["left_region"],
                    batch["right_region"],
                    batch["rhythm_features"],
                )
            presence = outputs["presence"].sigmoid()
            fine = outputs["fine_offset"].sigmoid()
            count_probability = outputs["count"].softmax(dim=-1)
            count_values = torch.arange(count_probability.shape[-1], device=device)
            count_argmax = count_probability.argmax(dim=-1)
            count_expected = (count_probability * count_values).sum(dim=-1)
            for batch_index, (local_start, local_end) in enumerate(chunk_intervals):
                first_bin = local_start // dataset.coarse_bin_ms
                last_bin = math.ceil(local_end / dataset.coarse_bin_ms)
                for bin_index in range(first_bin, min(last_bin, dataset.window_bins)):
                    if not bool(batch["valid_mask"][batch_index, bin_index]):
                        continue
                    bins.append(
                        {
                            "fine_probability": float(
                                (presence[batch_index, bin_index] * fine[batch_index, bin_index]).max()
                            ),
                            "count_argmax": float(count_argmax[batch_index, bin_index]),
                            "count_expected": float(count_expected[batch_index, bin_index]),
                        }
                    )
        rows.append(
            {
                "cid": row["cid"],
                "music_title": row["music_title"],
                "target_events": target_total,
                "manifest_events": int(row["event_count"]),
                "max_bin_count": max_bin_count,
                "bins": bins,
            }
        )
        if (row_index + 1) % 20 == 0:
            print(json.dumps({"collected": row_index + 1, "charts": len(dataset.rows)}), flush=True)
    return rows


def main() -> int:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = collect_rows(checkpoint, args.split, args.stride_ms, device)
    mismatches = [row for row in rows if row["target_events"] != row["manifest_events"]]
    if mismatches:
        raise RuntimeError(f"raw event totals differ from manifest for {len(mismatches)} charts")

    if args.calibration:
        calibration = json.loads(args.calibration.read_text(encoding="utf-8"))["selected"]
        result = evaluate_candidate(
            rows,
            str(calibration["method"]),
            float(calibration["threshold"]),
            float(calibration["scale"]),
        )
        output = {
            "split": args.split,
            "checkpoint": str(args.checkpoint.resolve()),
            "calibration": str(args.calibration.resolve()),
            "selected": result,
        }
    else:
        candidates = []
        for method in ("argmax", "expected"):
            for threshold_index in range(5, 96, 5):
                threshold = threshold_index / 100
                raw = evaluate_candidate(rows, method, threshold, 1.0)
                scale = float(raw["target_total"]) / max(1.0, float(raw["prediction_total"]))
                candidates.append(evaluate_candidate(rows, method, threshold, scale))
        selected = min(
            candidates,
            key=lambda item: (
                float(item["wmape"]),
                float(item["ordinary"]["wmape"]),
                abs(float(item["bias"])),
            ),
        )
        output = {
            "split": args.split,
            "checkpoint": str(args.checkpoint.resolve()),
            "selection_metric": "full-set WMAPE, then ordinary WMAPE",
            "selected": selected,
            "candidates": [
                {key: value for key, value in candidate.items() if key != "per_chart"}
                for candidate in candidates
            ],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output["selected"].items() if key != "per_chart"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
