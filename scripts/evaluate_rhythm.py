from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dyffusion.rhythm_data import AbsoluteTimeRhythmWindowDataset, build_rhythm_dataset
from dyffusion.rhythm_metrics import presence_metrics
from dyffusion.rhythm_model import RhythmPlanner, parameter_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate rhythm presence checkpoints.")
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--windows-per-chart", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixed-threshold", type=float, action="append", default=[0.5])
    parser.add_argument("--seed", type=int, help="Use one fixed window-sampling seed for every checkpoint.")
    return parser.parse_args()


def multilabel_metrics(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    row_mask: torch.Tensor,
    names: tuple[str, ...],
) -> dict[str, float]:
    probabilities = probabilities[row_mask].float()
    targets = targets[row_mask].bool()
    output = {}
    for index, name in enumerate(names):
        scores = probabilities[:, index]
        labels = targets[:, index]
        best = None
        for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            predictions = scores >= threshold
            true_positive = int((predictions & labels).sum())
            false_positive = int((predictions & ~labels).sum())
            false_negative = int((~predictions & labels).sum())
            precision = true_positive / max(1, true_positive + false_positive)
            recall = true_positive / max(1, true_positive + false_negative)
            f1 = 2 * precision * recall / max(1e-12, precision + recall)
            candidate = (f1, threshold, precision, recall)
            if best is None or candidate > best:
                best = candidate
        assert best is not None
        output[f"{name}_best_f1"] = best[0]
        output[f"{name}_best_threshold"] = best[1]
        output[f"{name}_precision"] = best[2]
        output[f"{name}_recall"] = best[3]
    output["macro_f1"] = sum(output[f"{name}_best_f1"] for name in names) / len(names)
    return output


@torch.inference_mode()
def evaluate_checkpoint(
    checkpoint_path: Path,
    split: str,
    windows_per_chart: int,
    batch_size: int,
    device: torch.device,
    fixed_thresholds: list[float],
    seed: int | None = None,
) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    data_config = config["dataset"]
    dataset = build_rhythm_dataset(
        data_config,
        split=split,
        cached_only=True,
        windows_per_chart=windows_per_chart,
        seed=int(config["training"]["seed"]) if seed is None else seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    input_feature_dim = int(data_config["n_mels"])
    if isinstance(dataset, AbsoluteTimeRhythmWindowDataset):
        input_feature_dim *= dataset.fine_bins_per_coarse
    model = RhythmPlanner(n_mels=input_feature_dim, **config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    probabilities = []
    targets = []
    valid_masks = []
    coarse_presence_targets = []
    coarse_valid_masks = []
    count_predictions = []
    count_targets = []
    side_probabilities = []
    side_targets = []
    type_probabilities = []
    type_targets = []
    variable_candidates = []
    for batch in loader:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = model(
                batch["mel"],
                batch["valid_mask"],
                batch["difficulty"],
                batch["ranked"],
                batch["left_region"],
                batch["right_region"],
                batch.get("rhythm_features"),
            )
        if "fine_offset" in outputs:
            fine_probability = (
                outputs["presence"].sigmoid().unsqueeze(-1)
                * outputs["fine_offset"].sigmoid()
            ).flatten(1)
            probabilities.append(fine_probability.cpu())
            targets.append(batch["fine_offset_target"].flatten(1).cpu())
            valid_masks.append(batch["fine_valid_mask"].cpu())
        else:
            probabilities.append(outputs["presence"].sigmoid().cpu())
            targets.append(batch["presence"].cpu())
            valid_masks.append(batch["valid_mask"].cpu())
        count_predictions.append(outputs["count"].argmax(dim=-1).cpu())
        count_targets.append(batch["event_count"].cpu())
        coarse_presence_targets.append(batch["presence"].cpu())
        coarse_valid_masks.append(batch["valid_mask"].cpu())
        side_probabilities.append(outputs["side"].sigmoid().cpu())
        side_targets.append(batch["side_target"].cpu())
        type_probabilities.append(outputs["type"].sigmoid().cpu())
        type_targets.append(batch["type_target"].cpu())
        if "variable_candidate" in batch:
            variable_candidates.append(batch["variable_candidate"].cpu())
    target_tensor = torch.cat(targets) > 0.5
    valid_tensor = torch.cat(valid_masks).bool()
    metrics = presence_metrics(
        torch.cat(probabilities),
        target_tensor,
        valid_tensor,
        tolerances=(0, 1, 2, 4)
        if isinstance(dataset, AbsoluteTimeRhythmWindowDataset)
        else (0, 1, 2),
        fixed_thresholds=fixed_thresholds,
        time_step_ms=dataset.fine_bin_ms
        if isinstance(dataset, AbsoluteTimeRhythmWindowDataset)
        else None,
    )
    positive_mask = (torch.cat(coarse_presence_targets) > 0.5) & torch.cat(coarse_valid_masks).bool()
    count_prediction_tensor = torch.cat(count_predictions)[positive_mask]
    count_target_tensor = torch.cat(count_targets)[positive_mask]
    count_metrics = {
        "count_accuracy": float((count_prediction_tensor == count_target_tensor).float().mean()),
        "count_mae": float((count_prediction_tensor - count_target_tensor).abs().float().mean()),
    }
    side_metrics = multilabel_metrics(
        torch.cat(side_probabilities),
        torch.cat(side_targets),
        positive_mask,
        ("front", "left", "right"),
    )
    type_metrics = multilabel_metrics(
        torch.cat(type_probabilities),
        torch.cat(type_targets),
        positive_mask,
        ("tap", "hold", "chain"),
    )
    output = {
        "checkpoint": str(checkpoint_path.resolve()),
        "step": int(checkpoint["step"]),
        "split": split,
        "charts": len(dataset.rows),
        "windows_per_chart": windows_per_chart,
        "evaluation_seed": int(config["training"]["seed"]) if seed is None else seed,
        "model_parameters": parameter_count(model),
        **metrics,
        **count_metrics,
        **{f"side_{key}": value for key, value in side_metrics.items()},
        **{f"type_{key}": value for key, value in type_metrics.items()},
    }
    if variable_candidates:
        variable_rows = torch.cat(variable_candidates).bool()
        for name, selected_rows in (
            ("stable", ~variable_rows),
            ("variable", variable_rows),
        ):
            fine_selector = selected_rows.unsqueeze(1).expand_as(valid_tensor)
            subset = presence_metrics(
                torch.cat(probabilities),
                target_tensor,
                valid_tensor & fine_selector,
                tolerances=(0, 1, 2, 4),
                fixed_thresholds=fixed_thresholds,
                time_step_ms=dataset.fine_bin_ms,
            )
            output.update({f"{name}_{key}": value for key, value in subset.items()})
            coarse_selector = selected_rows.unsqueeze(1).expand_as(positive_mask)
            selected_positive = positive_mask & coarse_selector
            subset_count_predictions = torch.cat(count_predictions)[selected_positive]
            subset_count_targets = torch.cat(count_targets)[selected_positive]
            if subset_count_targets.numel():
                output[f"{name}_count_accuracy"] = float(
                    (subset_count_predictions == subset_count_targets).float().mean()
                )
                output[f"{name}_count_mae"] = float(
                    (subset_count_predictions - subset_count_targets).abs().float().mean()
                )
            subset_side = multilabel_metrics(
                torch.cat(side_probabilities),
                torch.cat(side_targets),
                selected_positive,
                ("front", "left", "right"),
            )
            subset_type = multilabel_metrics(
                torch.cat(type_probabilities),
                torch.cat(type_targets),
                selected_positive,
                ("tap", "hold", "chain"),
            )
            output.update({f"{name}_side_{key}": value for key, value in subset_side.items()})
            output.update({f"{name}_type_{key}": value for key, value in subset_type.items()})
    return output


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for checkpoint_path in args.checkpoints:
        result = evaluate_checkpoint(
            checkpoint_path,
            args.split,
            args.windows_per_chart,
            args.batch_size,
            device,
            args.fixed_threshold,
            args.seed,
        )
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
