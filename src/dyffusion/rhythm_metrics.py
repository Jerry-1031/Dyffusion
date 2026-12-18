from __future__ import annotations

from collections.abc import Iterable

import torch


DEFAULT_THRESHOLDS = (
    0.01,
    0.02,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.97,
    0.99,
)


def binary_average_precision(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> float:
    scores = probabilities[valid_mask].flatten().float()
    labels = targets[valid_mask].flatten().bool()
    positive_count = int(labels.sum())
    if positive_count == 0:
        return 0.0
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_labels = labels[order].float()
    cumulative_true = sorted_labels.cumsum(0)
    ranks = torch.arange(1, sorted_labels.numel() + 1, dtype=torch.float32)
    precision = cumulative_true / ranks
    return float((precision * sorted_labels).sum() / positive_count)


def _matched_count(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    tolerance: int,
) -> tuple[int, int, int]:
    true_positive = 0
    predicted_count = 0
    target_count = 0
    for prediction_row, target_row, valid_row in zip(predictions, targets, valid_mask):
        prediction_indices = torch.nonzero(prediction_row & valid_row).flatten().tolist()
        target_indices = torch.nonzero(target_row & valid_row).flatten().tolist()
        predicted_count += len(prediction_indices)
        target_count += len(target_indices)
        prediction_index = 0
        target_index = 0
        while prediction_index < len(prediction_indices) and target_index < len(target_indices):
            prediction_tick = prediction_indices[prediction_index]
            target_tick = target_indices[target_index]
            if prediction_tick < target_tick - tolerance:
                prediction_index += 1
            elif target_tick < prediction_tick - tolerance:
                target_index += 1
            else:
                true_positive += 1
                prediction_index += 1
                target_index += 1
    return true_positive, predicted_count - true_positive, target_count - true_positive


def _precision_recall_f1(true_positive: int, false_positive: int, false_negative: int) -> dict[str, float]:
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def presence_metrics(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    tolerances: Iterable[int] = (0, 1, 2),
    fixed_thresholds: Iterable[float] = (0.5,),
    time_step_ms: int | None = None,
) -> dict[str, float]:
    probabilities = probabilities.detach().cpu()
    targets = targets.detach().cpu().bool()
    valid_mask = valid_mask.detach().cpu().bool()
    thresholds = tuple(float(value) for value in thresholds)
    tolerances = tuple(int(value) for value in tolerances)
    fixed_thresholds = tuple(float(value) for value in fixed_thresholds)
    if probabilities.shape != targets.shape or targets.shape != valid_mask.shape:
        raise ValueError("probabilities, targets and valid_mask must have identical shapes")

    metrics: dict[str, float] = {
        "average_precision": binary_average_precision(probabilities, targets, valid_mask),
        "positive_rate": float(targets[valid_mask].float().mean()),
        "valid_ticks": float(valid_mask.sum()),
        "positive_ticks": float((targets & valid_mask).sum()),
    }
    for tolerance in tolerances:
        by_threshold: dict[float, dict[str, float]] = {}
        for threshold in thresholds:
            counts = _matched_count(probabilities >= threshold, targets, valid_mask, tolerance)
            by_threshold[threshold] = _precision_recall_f1(*counts)
        best_threshold, best = max(by_threshold.items(), key=lambda item: (item[1]["f1"], item[0]))
        prefix = (
            "strict"
            if tolerance == 0
            else f"tolerance_{tolerance * time_step_ms}ms"
            if time_step_ms is not None
            else f"tolerance_{tolerance}"
        )
        metrics[f"{prefix}_best_threshold"] = best_threshold
        metrics[f"{prefix}_precision"] = best["precision"]
        metrics[f"{prefix}_recall"] = best["recall"]
        metrics[f"{prefix}_f1"] = best["f1"]
        for fixed_threshold in fixed_thresholds:
            fixed = _precision_recall_f1(
                *_matched_count(
                    probabilities >= fixed_threshold,
                    targets,
                    valid_mask,
                    tolerance=tolerance,
                )
            )
            threshold_name = str(fixed_threshold).replace(".", "_")
            metrics.update(
                {
                    f"{prefix}_{name}_at_{threshold_name}": value
                    for name, value in fixed.items()
                }
            )
    return metrics
