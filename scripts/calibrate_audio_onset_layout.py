from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from evaluate_sparse import load_model
from train_sparse import make_dataset


REGION_NAMES = ("PAD", "MIXER", "MULTI")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit global side-presence biases for the audio onset layout head."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--windows-per-chart", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def class_counts(classes: int, device: torch.device) -> torch.Tensor:
    values = torch.arange(classes, device=device)
    return torch.stack(
        (
            values.remainder(4),
            torch.div(values, 4, rounding_mode="floor").remainder(4),
            torch.div(values, 16, rounding_mode="floor").remainder(4),
        ),
        dim=-1,
    )


def binary_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    true_positive = int((prediction & target).sum())
    false_positive = int((prediction & ~target).sum())
    false_negative = int((~prediction & target).sum())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
    }


def adjusted_logits(
    logits: torch.Tensor,
    counts: torch.Tensor,
    totals: torch.Tensor,
    left_region: torch.Tensor,
    right_region: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    has_side = (counts[:, 1] + counts[:, 2] > 0).to(logits.dtype)
    has_cross_side = ((counts[:, 1] > 0) & (counts[:, 2] > 0)).to(logits.dtype)
    adjusted = logits + bias[0] * has_side + bias[1] * has_cross_side
    legal = counts.sum(dim=-1).unsqueeze(0) == totals.unsqueeze(1)
    legal &= ~((left_region == 1).unsqueeze(1) & (counts[:, 1] > 1).unsqueeze(0))
    legal &= ~((right_region == 1).unsqueeze(1) & (counts[:, 2] > 1).unsqueeze(0))
    return adjusted.masked_fill(~legal, -1e4)


def symmetry_aware_nll(
    logits: torch.Tensor,
    targets: torch.Tensor,
    left_region: torch.Tensor,
    right_region: torch.Tensor,
) -> torch.Tensor:
    log_probability = logits.log_softmax(dim=-1)
    target_probability = log_probability.gather(1, targets.unsqueeze(1)).squeeze(1)
    front = targets.remainder(4)
    left = torch.div(targets, 4, rounding_mode="floor").remainder(4)
    right = torch.div(targets, 16, rounding_mode="floor").remainder(4)
    mirrored = front + 4 * right + 16 * left
    mirrored_probability = log_probability.gather(1, mirrored.unsqueeze(1)).squeeze(1)
    interchangeable = (left_region == right_region) & (left != right)
    target_probability = torch.where(
        interchangeable,
        torch.logaddexp(target_probability, mirrored_probability),
        target_probability,
    )
    return -target_probability.mean()


def metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    left_region: torch.Tensor,
    right_region: torch.Tensor,
    counts: torch.Tensor,
) -> dict[str, object]:
    decode_scores = logits.clone()
    source_scores = logits.clone()
    same_region = left_region == right_region
    for layout_class, values in enumerate(counts.tolist()):
        front, left, right = values
        if left > right:
            decode_scores[same_region, layout_class] = -1e4
        elif left < right:
            mirrored = front + 4 * right + 16 * left
            decode_scores[same_region, layout_class] = torch.logaddexp(
                source_scores[same_region, layout_class],
                source_scores[same_region, mirrored],
            )
    prediction = decode_scores.argmax(dim=-1)
    prediction_counts = counts[prediction]
    target_counts = counts[targets]
    prediction_lateral = prediction_counts[:, 1:].sort(dim=-1).values
    target_lateral = target_counts[:, 1:].sort(dim=-1).values
    grouped_correct = (prediction_counts[:, 0] == target_counts[:, 0]) & (
        prediction_lateral == target_lateral
    ).all(dim=-1)
    predicted_side = prediction_counts[:, 1:].sum(dim=-1) > 0
    target_side = target_counts[:, 1:].sum(dim=-1) > 0
    predicted_pure_side = (prediction_counts[:, 0] == 0) & predicted_side
    target_pure_side = (target_counts[:, 0] == 0) & target_side
    predicted_cross = (prediction_counts[:, 1] > 0) & (prediction_counts[:, 2] > 0)
    target_cross = (target_counts[:, 1] > 0) & (target_counts[:, 2] > 0)
    return {
        "grouped_layout_accuracy": float(grouped_correct.float().mean()),
        "side_presence": binary_metrics(predicted_side, target_side),
        "pure_side": binary_metrics(predicted_pure_side, target_pure_side),
        "cross_side": binary_metrics(predicted_cross, target_cross),
        "predicted_side_onset_ratio": float(predicted_side.float().mean()),
        "target_side_onset_ratio": float(target_side.float().mean()),
    }


def search_decision_bias(
    logits: torch.Tensor,
    targets: torch.Tensor,
    left_region: torch.Tensor,
    right_region: torch.Tensor,
    counts: torch.Tensor,
    totals: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, object]]:
    best_side_bias = 0.0
    best_side_gap = float("inf")
    best_side_f1 = -1.0
    for index in range(101):
        side_bias = -1.0 + index * 0.05
        candidate = adjusted_logits(
            logits,
            counts,
            totals,
            left_region,
            right_region,
            torch.tensor([side_bias, 0.0]),
        )
        report = metrics(candidate, targets, left_region, right_region, counts)
        gap = abs(
            float(report["predicted_side_onset_ratio"])
            - float(report["target_side_onset_ratio"])
        )
        side_f1 = float(report["side_presence"]["f1"])
        if gap < best_side_gap or (gap == best_side_gap and side_f1 > best_side_f1):
            best_side_gap = gap
            best_side_f1 = side_f1
            best_side_bias = side_bias

    best_bias = torch.tensor([best_side_bias, 0.0])
    best_report = metrics(
        adjusted_logits(
            logits, counts, totals, left_region, right_region, best_bias
        ),
        targets,
        left_region,
        right_region,
        counts,
    )
    best_cross_score = float(best_report["grouped_layout_accuracy"]) + 0.25 * float(
        best_report["cross_side"]["f1"]
    )
    for index in range(81):
        cross_bias = -2.0 + index * 0.05
        candidate_bias = torch.tensor([best_side_bias, cross_bias])
        candidate = adjusted_logits(
            logits,
            counts,
            totals,
            left_region,
            right_region,
            candidate_bias,
        )
        report = metrics(candidate, targets, left_region, right_region, counts)
        score = float(report["grouped_layout_accuracy"]) + 0.25 * float(
            report["cross_side"]["f1"]
        )
        if score > best_cross_score:
            best_cross_score = score
            best_bias = candidate_bias
            best_report = report
    return best_bias, best_report


def multiplicity_metrics(
    logits: torch.Tensor, targets: torch.Tensor
) -> dict[str, object]:
    prediction = logits.argmax(dim=-1)
    predicted_chord = prediction > 0
    target_chord = targets > 0
    predicted_high = prediction > 1
    target_high = targets > 1
    return {
        "accuracy": float((prediction == targets).float().mean()),
        "chord": binary_metrics(predicted_chord, target_chord),
        "high_chord": binary_metrics(predicted_high, target_high),
        "predicted_chord_ratio": float(predicted_chord.float().mean()),
        "target_chord_ratio": float(target_chord.float().mean()),
        "predicted_high_chord_ratio": float(predicted_high.float().mean()),
        "target_high_chord_ratio": float(target_high.float().mean()),
    }


def search_multiplicity_bias(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, dict[str, object]]:
    best_chord_bias = 0.0
    best_gap = float("inf")
    best_f1 = -1.0
    for index in range(101):
        chord_bias = -1.0 + index * 0.05
        candidate = logits.clone()
        candidate[:, 1:] += chord_bias
        report = multiplicity_metrics(candidate, targets)
        gap = abs(
            float(report["predicted_chord_ratio"])
            - float(report["target_chord_ratio"])
        )
        chord_f1 = float(report["chord"]["f1"])
        if gap < best_gap or (gap == best_gap and chord_f1 > best_f1):
            best_gap = gap
            best_f1 = chord_f1
            best_chord_bias = chord_bias

    best_bias = torch.tensor([best_chord_bias, 0.0])
    best_report = multiplicity_metrics(
        logits
        + torch.tensor(
            [0.0, best_chord_bias, best_chord_bias, best_chord_bias, best_chord_bias]
        ),
        targets,
    )
    best_high_gap = abs(
        float(best_report["predicted_high_chord_ratio"])
        - float(best_report["target_high_chord_ratio"])
    )
    best_high_f1 = float(best_report["high_chord"]["f1"])
    for index in range(81):
        high_bias = -2.0 + index * 0.05
        candidate = logits.clone()
        candidate[:, 1:] += best_chord_bias
        candidate[:, 2:] += high_bias
        report = multiplicity_metrics(candidate, targets)
        gap = abs(
            float(report["predicted_high_chord_ratio"])
            - float(report["target_high_chord_ratio"])
        )
        high_f1 = float(report["high_chord"]["f1"])
        if gap < best_high_gap or (gap == best_high_gap and high_f1 > best_high_f1):
            best_high_gap = gap
            best_high_f1 = high_f1
            best_bias = torch.tensor([best_chord_bias, high_bias])
            best_report = report
    return best_bias, best_report


@torch.inference_mode()
def collect(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> tuple[torch.Tensor, ...]:
    logits_parts = []
    target_parts = []
    left_parts = []
    right_parts = []
    multiplicity_logits_parts = []
    multiplicity_target_parts = []
    model.eval()
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        memory = model.condition_memory(model.encode_audio(batch), batch)
        logits = model.predict_audio_onset_layout(memory)
        multiplicity_logits = model.predict_positive_multiplicity(memory)
        side_counts = batch["fine_side_event_count"].clamp_max(3)
        targets = side_counts[..., 0] + 4 * side_counts[..., 1] + 16 * side_counts[..., 2]
        mask = (
            batch["valid_mask"].unsqueeze(-1).expand_as(batch["fine_event_count"])
            & (batch["fine_event_count"] > 0)
        )
        logits_parts.append(logits[mask].float().cpu())
        target_parts.append(targets[mask].long().cpu())
        expanded_left = batch["left_region"].view(-1, 1, 1).expand_as(mask)
        expanded_right = batch["right_region"].view(-1, 1, 1).expand_as(mask)
        left_parts.append(expanded_left[mask].long().cpu())
        right_parts.append(expanded_right[mask].long().cpu())
        multiplicity_logits_parts.append(multiplicity_logits[mask].float().cpu())
        multiplicity_target_parts.append(
            (batch["fine_event_count"][mask] - 1)
            .clamp(max=multiplicity_logits.shape[-1] - 1)
            .long()
            .cpu()
        )
    return tuple(
        torch.cat(parts)
        for parts in (
            logits_parts,
            target_parts,
            left_parts,
            right_parts,
            multiplicity_logits_parts,
            multiplicity_target_parts,
        )
    )


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = load_model(checkpoint, device)
    if model.audio_onset_layout_head is None:
        raise ValueError("checkpoint does not contain an audio onset layout head")
    config = checkpoint["config"]
    dataset = make_dataset(
        config["dataset"],
        args.split,
        args.windows_per_chart,
        int(config["training"]["seed"]),
        reference_mode="never",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    (
        logits,
        targets,
        left_region,
        right_region,
        multiplicity_logits,
        multiplicity_targets,
    ) = collect(
        model, loader, device, args.max_batches
    )
    logits = logits.clone()
    targets = targets.clone()
    left_region = left_region.clone()
    right_region = right_region.clone()
    multiplicity_logits = multiplicity_logits.clone()
    multiplicity_targets = multiplicity_targets.clone()
    counts = class_counts(logits.shape[-1], torch.device("cpu"))
    totals = counts[targets].sum(dim=-1)
    target_counts = counts[targets]
    legal_target = ~(
        ((left_region == 1) & (target_counts[:, 1] > 1))
        | ((right_region == 1) & (target_counts[:, 2] > 1))
    )
    logits = logits[legal_target]
    targets = targets[legal_target]
    left_region = left_region[legal_target]
    right_region = right_region[legal_target]
    totals = totals[legal_target]
    bias = torch.zeros(2, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [bias], lr=0.5, max_iter=100, tolerance_grad=1e-8, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        adjusted = adjusted_logits(
            logits, counts, totals, left_region, right_region, bias
        )
        loss = symmetry_aware_nll(adjusted, targets, left_region, right_region)
        loss.backward()
        return loss

    baseline_logits = adjusted_logits(
        logits, counts, totals, left_region, right_region, torch.zeros(2)
    )
    baseline_loss = float(
        symmetry_aware_nll(baseline_logits, targets, left_region, right_region)
    )
    optimizer.step(closure)
    fitted_bias = bias.detach()
    fitted_logits = adjusted_logits(
        logits, counts, totals, left_region, right_region, fitted_bias
    )
    decision_bias, decision_report = search_decision_bias(
        logits, targets, left_region, right_region, counts, totals
    )
    region_pair_calibration = {}
    pair_ids = torch.stack(
        (
            torch.minimum(left_region, right_region),
            torch.maximum(left_region, right_region),
        ),
        dim=-1,
    )
    for pair in pair_ids.unique(dim=0).tolist():
        low, high = pair
        pair_mask = (pair_ids[:, 0] == low) & (pair_ids[:, 1] == high)
        pair_bias, pair_report = search_decision_bias(
            logits[pair_mask],
            targets[pair_mask],
            left_region[pair_mask],
            right_region[pair_mask],
            counts,
            totals[pair_mask],
        )
        region_pair_calibration[f"{REGION_NAMES[low]}|{REGION_NAMES[high]}"] = {
            "examples": int(pair_mask.sum()),
            "audio_layout_side_bias": float(pair_bias[0]),
            "audio_layout_cross_side_bias": float(pair_bias[1]),
            "metrics": pair_report,
        }
    multiplicity_bias, multiplicity_report = search_multiplicity_bias(
        multiplicity_logits, multiplicity_targets
    )
    selected_multiplicity_bias = torch.tensor([float(multiplicity_bias[0]), 0.0])
    selected_multiplicity_logits = multiplicity_logits.clone()
    selected_multiplicity_logits[:, 1:] += selected_multiplicity_bias[0]
    selected_multiplicity_logits[:, 2:] += selected_multiplicity_bias[1]
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "split": args.split,
        "windows_per_chart": args.windows_per_chart,
        "examples": len(targets),
        "audio_layout_side_bias": float(fitted_bias[0]),
        "audio_layout_cross_side_bias": float(fitted_bias[1]),
        "decision_audio_layout_side_bias": float(decision_bias[0]),
        "decision_audio_layout_cross_side_bias": float(decision_bias[1]),
        "baseline_nll": baseline_loss,
        "fitted_nll": float(
            symmetry_aware_nll(fitted_logits, targets, left_region, right_region)
        ),
        "baseline": metrics(
            baseline_logits, targets, left_region, right_region, counts
        ),
        "fitted": metrics(fitted_logits, targets, left_region, right_region, counts),
        "decision_calibrated": decision_report,
        "region_pair_decision_calibration": region_pair_calibration,
        "multiplicity_decision_calibration": {
            "multiplicity_chord_bias": float(selected_multiplicity_bias[0]),
            "multiplicity_high_chord_bias": float(selected_multiplicity_bias[1]),
            "validation_fitted_high_chord_bias": float(multiplicity_bias[1]),
            "baseline": multiplicity_metrics(
                multiplicity_logits, multiplicity_targets
            ),
            "calibrated": multiplicity_metrics(
                selected_multiplicity_logits, multiplicity_targets
            ),
            "validation_fitted": multiplicity_report,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
