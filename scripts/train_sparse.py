from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from dyffusion.rhythm_data import SparseEventWindowDataset
from dyffusion.rhythm_model import RhythmPlanner, parameter_count
from dyffusion.sparse_decode import geometry_interaction_training_losses
from dyffusion.sparse_model import (
    FIELD_NAMES,
    SparseEventGenerator,
    decode_position_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the sparse Dynamix event decoder.")
    parser.add_argument("--config", type=Path, default=Path("configs/sparse_decoder_v1.yaml"))
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if not bool(mask.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[mask], targets[mask], weight=weight)


def conditional_onset_layout_logits(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Mask layout classes to the teacher-forced onset multiplicity."""
    class_ids = torch.arange(logits.shape[-1], device=logits.device)
    class_sums = (
        class_ids.remainder(4)
        + torch.div(class_ids, 4, rounding_mode="floor").remainder(4)
        + torch.div(class_ids, 16, rounding_mode="floor").remainder(4)
    )
    target_sums = (
        targets.remainder(4)
        + torch.div(targets, 4, rounding_mode="floor").remainder(4)
        + torch.div(targets, 16, rounding_mode="floor").remainder(4)
    )
    valid_classes = class_sums.view(*([1] * targets.ndim), -1) == target_sums.unsqueeze(-1)
    return logits.masked_fill(~valid_classes, -1e4)


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    action_weight: torch.Tensor,
    field_weights: dict[str, torch.Tensor] | None = None,
    position_ordinal_weight: float = 0.0,
    position_continuous_weight: float = 0.0,
    position_hierarchical_weight: float = 0.0,
    timing_multiplicity_weight: float = 0.0,
    timing_side_multiplicity_weight: float = 0.0,
    onset_layout_weight: float = 0.0,
    audio_onset_layout_weight: float = 0.0,
    positive_multiplicity_weight: float = 0.0,
    geometry_interaction_weights: dict[str, float] | None = None,
    geometry_interaction_config: dict[str, float | int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    field_weights = field_weights or {}
    event_mask = batch["event_target_mask"]
    hold_mask = batch["hold_target_mask"]
    losses = {
        "action": masked_cross_entropy(
            outputs["action"],
            batch["decoder_action_target"],
            batch["decoder_valid_mask"],
            weight=action_weight,
        )
    }
    for name in FIELD_NAMES[:7]:
        losses[name] = masked_cross_entropy(
            outputs[name],
            batch[f"decoder_target_{name}"],
            event_mask,
            weight=field_weights.get(name),
        )
    for name in FIELD_NAMES[7:]:
        losses[name] = masked_cross_entropy(
            outputs[name], batch[f"decoder_target_{name}"], hold_mask
        )
    event_loss = sum(losses[name] for name in FIELD_NAMES[:7]) / 7
    duration_loss = sum(losses[name] for name in FIELD_NAMES[7:]) / 3
    if position_ordinal_weight > 0 and bool(event_mask.any()):
        position_values = torch.arange(
            outputs["position"].shape[-1],
            dtype=outputs["position"].dtype,
            device=outputs["position"].device,
        )
        expected_position = (
            outputs["position"].softmax(dim=-1) * position_values
        ).sum(dim=-1)
        losses["position_ordinal"] = F.smooth_l1_loss(
            expected_position[event_mask] / 10.0,
            batch["decoder_target_position"][event_mask].to(expected_position.dtype) / 10.0,
        )
    else:
        losses["position_ordinal"] = outputs["position"].sum() * 0.0
    if "position_continuous" in outputs and bool(event_mask.any()):
        continuous_target = batch["decoder_target_position"].to(outputs["position_continuous"].dtype) / max(
            1, outputs["position"].shape[-1] - 1
        )
        losses["position_continuous"] = F.smooth_l1_loss(
            outputs["position_continuous"].sigmoid()[event_mask],
            continuous_target[event_mask],
        )
    else:
        losses["position_continuous"] = outputs["position"].sum() * 0.0
    if "position_coarse" in outputs and bool(event_mask.any()):
        bin_size = outputs["position_residual"].shape[-1]
        position_target = batch["decoder_target_position"]
        losses["position_coarse"] = masked_cross_entropy(
            outputs["position_coarse"],
            torch.div(position_target, bin_size, rounding_mode="floor"),
            event_mask,
        )
        losses["position_residual"] = masked_cross_entropy(
            outputs["position_residual"], position_target.remainder(bin_size), event_mask
        )
        hierarchical_loss = 0.5 * (
            losses["position_coarse"] + losses["position_residual"]
        )
    else:
        losses["position_coarse"] = outputs["position"].sum() * 0.0
        losses["position_residual"] = outputs["position"].sum() * 0.0
        hierarchical_loss = outputs["position"].sum() * 0.0
    if "fine_count" in outputs:
        fine_mask = batch["valid_mask"].unsqueeze(-1).expand_as(
            batch["fine_event_count"]
        )
        losses["fine_count"] = masked_cross_entropy(
            outputs["fine_count"],
            batch["fine_event_count"].clamp_max(outputs["fine_count"].shape[-1] - 1),
            fine_mask,
            weight=field_weights.get("fine_count"),
        )
    else:
        losses["fine_count"] = outputs["position"].sum() * 0.0
    if "fine_side_count" in outputs:
        fine_side_mask = batch["valid_mask"].unsqueeze(-1).unsqueeze(-1).expand_as(
            batch["fine_side_event_count"]
        )
        losses["fine_side_count"] = masked_cross_entropy(
            outputs["fine_side_count"],
            batch["fine_side_event_count"].clamp_max(
                outputs["fine_side_count"].shape[-1] - 1
            ),
            fine_side_mask,
            weight=field_weights.get("fine_side_count"),
        )
    else:
        losses["fine_side_count"] = outputs["position"].sum() * 0.0
    if "onset_layout" in outputs:
        onset_layout_target = batch["onset_layout_target"].clamp_max(
            outputs["onset_layout"].shape[-1] - 1
        )
        losses["onset_layout"] = masked_cross_entropy(
            conditional_onset_layout_logits(
                outputs["onset_layout"], onset_layout_target
            ),
            onset_layout_target,
            batch["onset_start_mask"],
        )
    else:
        losses["onset_layout"] = outputs["position"].sum() * 0.0
    if "audio_onset_layout" in outputs:
        fine_side_counts = batch["fine_side_event_count"].clamp_max(3)
        audio_layout_target = (
            fine_side_counts[..., 0]
            + 4 * fine_side_counts[..., 1]
            + 16 * fine_side_counts[..., 2]
        ).clamp_max(outputs["audio_onset_layout"].shape[-1] - 1)
        audio_onset_mask = (
            batch["valid_mask"].unsqueeze(-1).expand_as(batch["fine_event_count"])
            & (batch["fine_event_count"] > 0)
        )
        losses["audio_onset_layout"] = masked_cross_entropy(
            conditional_onset_layout_logits(
                outputs["audio_onset_layout"], audio_layout_target
            ),
            audio_layout_target,
            audio_onset_mask,
            weight=field_weights.get("audio_onset_layout"),
        )
    else:
        losses["audio_onset_layout"] = outputs["position"].sum() * 0.0
    if "positive_fine_count" in outputs:
        positive_count_mask = (
            batch["valid_mask"].unsqueeze(-1).expand_as(batch["fine_event_count"])
            & (batch["fine_event_count"] > 0)
        )
        losses["positive_fine_count"] = masked_cross_entropy(
            outputs["positive_fine_count"],
            (batch["fine_event_count"] - 1).clamp(
                min=0, max=outputs["positive_fine_count"].shape[-1] - 1
            ),
            positive_count_mask,
            weight=field_weights.get("positive_fine_count"),
        )
    else:
        losses["positive_fine_count"] = outputs["position"].sum() * 0.0
    geometry_interaction_weights = geometry_interaction_weights or {}
    geometry_interaction_config = geometry_interaction_config or {}
    geometry_losses = geometry_interaction_training_losses(
        outputs,
        batch,
        coarse_bin_ms=int(geometry_interaction_config.get("coarse_bin_ms", 20)),
        fine_bin_ms=int(geometry_interaction_config.get("fine_bin_ms", 5)),
        width_min_10=int(geometry_interaction_config.get("width_min_10", 1)),
        side_width_scale=float(geometry_interaction_config.get("side_width_scale", 2.0)),
        tap_hold_repeat_lookback_ms=int(
            geometry_interaction_config.get("tap_hold_repeat_lookback_ms", 500)
        ),
        chain_sandwich_lookback_ms=int(
            geometry_interaction_config.get("chain_sandwich_lookback_ms", 1000)
        ),
    )
    for name, value in geometry_losses.items():
        losses[f"geometry_{name}"] = value
    total = (
        losses["action"]
        + event_loss
        + 0.5 * duration_loss
        + position_ordinal_weight * losses["position_ordinal"]
        + position_continuous_weight * losses["position_continuous"]
        + position_hierarchical_weight * hierarchical_loss
        + timing_multiplicity_weight * losses["fine_count"]
        + timing_side_multiplicity_weight * losses["fine_side_count"]
        + onset_layout_weight * losses["onset_layout"]
        + audio_onset_layout_weight * losses["audio_onset_layout"]
        + positive_multiplicity_weight * losses["positive_fine_count"]
        + sum(
            float(geometry_interaction_weights.get(name, 0.0)) * losses[f"geometry_{name}"]
            for name in geometry_losses
        )
    )
    return total, {name: float(value.detach()) for name, value in losses.items()}


@torch.inference_mode()
def evaluate(
    model: SparseEventGenerator,
    loader: DataLoader,
    device: torch.device,
    action_weight: torch.Tensor,
    field_weights: dict[str, torch.Tensor] | None = None,
    position_ordinal_weight: float = 0.0,
    position_continuous_weight: float = 0.0,
    position_hierarchical_weight: float = 0.0,
    timing_multiplicity_weight: float = 0.0,
    timing_side_multiplicity_weight: float = 0.0,
    onset_layout_weight: float = 0.0,
    audio_onset_layout_weight: float = 0.0,
    positive_multiplicity_weight: float = 0.0,
    geometry_interaction_weights: dict[str, float] | None = None,
    geometry_interaction_config: dict[str, float | int] | None = None,
    max_batches: int = 10,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    batch_count = 0
    action_true_positive = 0
    action_false_positive = 0
    action_false_negative = 0
    field_correct = {name: 0 for name in FIELD_NAMES}
    field_total = {name: 0 for name in FIELD_NAMES}
    truncated = 0
    geometry_clamped = 0
    duration_clamped = 0
    position_absolute_error = 0.0
    position_expectation_absolute_error = 0.0
    position_continuous_absolute_error = 0.0
    position_hierarchical_absolute_error = 0.0
    width_absolute_error = 0.0
    reference_available = 0
    reference_used = 0
    fine_count_correct = fine_count_total = 0
    chord_true_positive = chord_false_positive = chord_false_negative = 0
    side_slot_true_positive = side_slot_false_positive = side_slot_false_negative = 0
    cross_side_true_positive = cross_side_false_positive = cross_side_false_negative = 0
    onset_layout_correct = onset_layout_total = 0
    onset_side_true_positive = onset_side_false_positive = onset_side_false_negative = 0
    pure_side_correct = pure_side_total = 0
    positive_count_correct = positive_count_total = 0
    positive_chord_true_positive = 0
    positive_chord_false_positive = 0
    positive_chord_false_negative = 0
    audio_layout_correct = audio_layout_total = 0
    audio_side_true_positive = audio_side_false_positive = audio_side_false_negative = 0
    audio_pure_side_correct = audio_pure_side_total = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            outputs = model(batch)
            loss, components = compute_loss(
                outputs,
                batch,
                action_weight,
                field_weights,
                position_ordinal_weight,
                position_continuous_weight,
                position_hierarchical_weight,
                timing_multiplicity_weight,
                timing_side_multiplicity_weight,
                onset_layout_weight,
                audio_onset_layout_weight,
                positive_multiplicity_weight,
                geometry_interaction_weights,
                geometry_interaction_config,
            )
        totals["loss"] = totals.get("loss", 0.0) + float(loss)
        for name, value in components.items():
            totals[name] = totals.get(name, 0.0) + value
        batch_count += 1
        action_mask = batch["decoder_valid_mask"]
        action_prediction = outputs["action"].argmax(dim=-1)
        action_target = batch["decoder_action_target"]
        predicted_eos = (action_prediction == 1) & action_mask
        target_eos = (action_target == 1) & action_mask
        action_true_positive += int((predicted_eos & target_eos).sum())
        action_false_positive += int((predicted_eos & ~target_eos).sum())
        action_false_negative += int((~predicted_eos & target_eos).sum())
        for name in FIELD_NAMES:
            mask = batch["hold_target_mask"] if name.startswith("duration_") else batch["event_target_mask"]
            field_correct[name] += int(
                ((outputs[name].argmax(dim=-1) == batch[f"decoder_target_{name}"]) & mask).sum()
            )
            field_total[name] += int(mask.sum())
        event_mask = batch["event_target_mask"]
        position_absolute_error += float(
            (
                outputs["position"].argmax(dim=-1)[event_mask]
                - batch["decoder_target_position"][event_mask]
            )
            .abs()
            .sum()
        )
        position_values = torch.arange(
            outputs["position"].shape[-1],
            dtype=outputs["position"].dtype,
            device=outputs["position"].device,
        )
        expected_position = (
            outputs["position"].softmax(dim=-1) * position_values
        ).sum(dim=-1)
        position_expectation_absolute_error += float(
            (
                expected_position[event_mask]
                - batch["decoder_target_position"][event_mask].to(expected_position.dtype)
            )
            .abs()
            .sum()
        )
        if "position_continuous" in outputs:
            continuous_position = outputs["position_continuous"].sigmoid() * (
                outputs["position"].shape[-1] - 1
            )
            position_continuous_absolute_error += float(
                (
                    continuous_position[event_mask]
                    - batch["decoder_target_position"][event_mask].to(continuous_position.dtype)
                )
                .abs()
                .sum()
            )
        if "position_coarse" in outputs:
            hierarchical_position = decode_position_indices(
                outputs,
                outputs["position"].shape[-1],
                outputs["position_residual"].shape[-1],
            )
            position_hierarchical_absolute_error += float(
                (
                    hierarchical_position[event_mask]
                    - batch["decoder_target_position"][event_mask]
                )
                .abs()
                .sum()
            )
        width_absolute_error += float(
            (
                outputs["width"].argmax(dim=-1)[event_mask]
                - batch["decoder_target_width"][event_mask]
            )
            .abs()
            .sum()
        )
        truncated += int(batch["sequence_truncated"].sum())
        geometry_clamped += int(batch["geometry_clamped_count"].sum())
        duration_clamped += int(batch["duration_clamped_count"].sum())
        reference_available += int(batch.get("reference_available", torch.zeros(1, device=device)).sum())
        reference_used += int(batch.get("reference_used", torch.zeros(1, device=device)).sum())
        if "fine_count" in outputs:
            fine_mask = batch["valid_mask"].unsqueeze(-1).expand_as(
                batch["fine_event_count"]
            )
            fine_prediction = outputs["fine_count"].argmax(dim=-1)
            fine_target = batch["fine_event_count"].clamp_max(
                outputs["fine_count"].shape[-1] - 1
            )
            fine_count_correct += int(((fine_prediction == fine_target) & fine_mask).sum())
            fine_count_total += int(fine_mask.sum())
            predicted_chord = (fine_prediction > 1) & fine_mask
            target_chord = (fine_target > 1) & fine_mask
            chord_true_positive += int((predicted_chord & target_chord).sum())
            chord_false_positive += int((predicted_chord & ~target_chord).sum())
            chord_false_negative += int((~predicted_chord & target_chord).sum())
        if "fine_side_count" in outputs:
            fine_side_mask = batch["valid_mask"].unsqueeze(-1).unsqueeze(-1).expand_as(
                batch["fine_side_event_count"]
            )
            side_prediction = outputs["fine_side_count"].argmax(dim=-1)
            side_target = batch["fine_side_event_count"].clamp_max(
                outputs["fine_side_count"].shape[-1] - 1
            )
            predicted_side_slot = (side_prediction > 0) & fine_side_mask
            target_side_slot = (side_target > 0) & fine_side_mask
            side_slot_true_positive += int((predicted_side_slot & target_side_slot).sum())
            side_slot_false_positive += int((predicted_side_slot & ~target_side_slot).sum())
            side_slot_false_negative += int((~predicted_side_slot & target_side_slot).sum())
            predicted_cross_side = predicted_side_slot.sum(dim=-1) > 1
            target_cross_side = target_side_slot.sum(dim=-1) > 1
            valid_fine = batch["valid_mask"].unsqueeze(-1).expand_as(predicted_cross_side)
            cross_side_true_positive += int(
                (predicted_cross_side & target_cross_side & valid_fine).sum()
            )
            cross_side_false_positive += int(
                (predicted_cross_side & ~target_cross_side & valid_fine).sum()
            )
            cross_side_false_negative += int(
                (~predicted_cross_side & target_cross_side & valid_fine).sum()
            )
        if "onset_layout" in outputs:
            onset_mask = batch["onset_start_mask"]
            layout_target = batch["onset_layout_target"].clamp_max(
                outputs["onset_layout"].shape[-1] - 1
            )
            layout_prediction = conditional_onset_layout_logits(
                outputs["onset_layout"], layout_target
            ).argmax(dim=-1)
            onset_layout_correct += int(
                ((layout_prediction == layout_target) & onset_mask).sum()
            )
            onset_layout_total += int(onset_mask.sum())
            prediction_counts = torch.stack(
                (
                    layout_prediction.remainder(4),
                    torch.div(layout_prediction, 4, rounding_mode="floor").remainder(4),
                    torch.div(layout_prediction, 16, rounding_mode="floor").remainder(4),
                ),
                dim=-1,
            )
            target_counts = torch.stack(
                (
                    layout_target.remainder(4),
                    torch.div(layout_target, 4, rounding_mode="floor").remainder(4),
                    torch.div(layout_target, 16, rounding_mode="floor").remainder(4),
                ),
                dim=-1,
            )
            prediction_active = prediction_counts > 0
            target_active = target_counts > 0
            expanded_onset_mask = onset_mask.unsqueeze(-1)
            onset_side_true_positive += int(
                (prediction_active & target_active & expanded_onset_mask).sum()
            )
            onset_side_false_positive += int(
                (prediction_active & ~target_active & expanded_onset_mask).sum()
            )
            onset_side_false_negative += int(
                (~prediction_active & target_active & expanded_onset_mask).sum()
            )
            predicted_pure_side = (prediction_counts[..., 0] == 0) & (
                prediction_counts[..., 1:].sum(dim=-1) > 0
            )
            target_pure_side = (target_counts[..., 0] == 0) & (
                target_counts[..., 1:].sum(dim=-1) > 0
            )
            pure_side_correct += int(
                ((predicted_pure_side == target_pure_side) & onset_mask).sum()
            )
            pure_side_total += int(onset_mask.sum())
        if "audio_onset_layout" in outputs:
            fine_side_counts = batch["fine_side_event_count"].clamp_max(3)
            audio_layout_target = (
                fine_side_counts[..., 0]
                + 4 * fine_side_counts[..., 1]
                + 16 * fine_side_counts[..., 2]
            ).clamp_max(outputs["audio_onset_layout"].shape[-1] - 1)
            audio_onset_mask = (
                batch["valid_mask"].unsqueeze(-1).expand_as(batch["fine_event_count"])
                & (batch["fine_event_count"] > 0)
            )
            audio_layout_prediction = conditional_onset_layout_logits(
                outputs["audio_onset_layout"], audio_layout_target
            ).argmax(dim=-1)
            audio_layout_correct += int(
                ((audio_layout_prediction == audio_layout_target) & audio_onset_mask).sum()
            )
            audio_layout_total += int(audio_onset_mask.sum())
            audio_prediction_counts = torch.stack(
                (
                    audio_layout_prediction.remainder(4),
                    torch.div(audio_layout_prediction, 4, rounding_mode="floor").remainder(4),
                    torch.div(audio_layout_prediction, 16, rounding_mode="floor").remainder(4),
                ),
                dim=-1,
            )
            audio_target_counts = torch.stack(
                (
                    audio_layout_target.remainder(4),
                    torch.div(audio_layout_target, 4, rounding_mode="floor").remainder(4),
                    torch.div(audio_layout_target, 16, rounding_mode="floor").remainder(4),
                ),
                dim=-1,
            )
            audio_prediction_active = audio_prediction_counts > 0
            audio_target_active = audio_target_counts > 0
            expanded_audio_mask = audio_onset_mask.unsqueeze(-1)
            audio_side_true_positive += int(
                (audio_prediction_active & audio_target_active & expanded_audio_mask).sum()
            )
            audio_side_false_positive += int(
                (audio_prediction_active & ~audio_target_active & expanded_audio_mask).sum()
            )
            audio_side_false_negative += int(
                (~audio_prediction_active & audio_target_active & expanded_audio_mask).sum()
            )
            audio_predicted_pure_side = (audio_prediction_counts[..., 0] == 0) & (
                audio_prediction_counts[..., 1:].sum(dim=-1) > 0
            )
            audio_target_pure_side = (audio_target_counts[..., 0] == 0) & (
                audio_target_counts[..., 1:].sum(dim=-1) > 0
            )
            audio_pure_side_correct += int(
                (
                    (audio_predicted_pure_side == audio_target_pure_side)
                    & audio_onset_mask
                ).sum()
            )
            audio_pure_side_total += int(audio_onset_mask.sum())
        if "positive_fine_count" in outputs:
            positive_count_mask = (
                batch["valid_mask"].unsqueeze(-1).expand_as(batch["fine_event_count"])
                & (batch["fine_event_count"] > 0)
            )
            positive_prediction = outputs["positive_fine_count"].argmax(dim=-1)
            positive_target = (batch["fine_event_count"] - 1).clamp(
                min=0, max=outputs["positive_fine_count"].shape[-1] - 1
            )
            positive_count_correct += int(
                ((positive_prediction == positive_target) & positive_count_mask).sum()
            )
            positive_count_total += int(positive_count_mask.sum())
            predicted_chord = (positive_prediction > 0) & positive_count_mask
            target_chord = (positive_target > 0) & positive_count_mask
            positive_chord_true_positive += int((predicted_chord & target_chord).sum())
            positive_chord_false_positive += int((predicted_chord & ~target_chord).sum())
            positive_chord_false_negative += int((~predicted_chord & target_chord).sum())
    precision = action_true_positive / max(1, action_true_positive + action_false_positive)
    recall = action_true_positive / max(1, action_true_positive + action_false_negative)
    result = {name: value / max(1, batch_count) for name, value in totals.items()}
    result.update(
        {
            "eos_precision": precision,
            "eos_recall": recall,
            "eos_f1": 2 * precision * recall / max(1e-12, precision + recall),
            "truncated_windows": float(truncated),
            "geometry_clamped_events": float(geometry_clamped),
            "duration_clamped_events": float(duration_clamped),
            "position_mae": position_absolute_error / max(1, field_total["position"]) / 10.0,
            "position_expectation_mae": position_expectation_absolute_error
            / max(1, field_total["position"])
            / 10.0,
            "position_continuous_mae": position_continuous_absolute_error
            / max(1, field_total["position"])
            / 10.0
            if position_continuous_absolute_error
            else 0.0,
            "position_hierarchical_mae": position_hierarchical_absolute_error
            / max(1, field_total["position"])
            / 10.0
            if "position_coarse" in outputs
            else 0.0,
            "width_mae": width_absolute_error / max(1, field_total["width"]) / 10.0,
            "reference_available_windows": float(reference_available),
            "reference_used_windows": float(reference_used),
            "fine_count_accuracy": fine_count_correct / max(1, fine_count_total),
            "chord_precision": chord_true_positive
            / max(1, chord_true_positive + chord_false_positive),
            "chord_recall": chord_true_positive
            / max(1, chord_true_positive + chord_false_negative),
            "side_slot_precision": side_slot_true_positive
            / max(1, side_slot_true_positive + side_slot_false_positive),
            "side_slot_recall": side_slot_true_positive
            / max(1, side_slot_true_positive + side_slot_false_negative),
            "cross_side_precision": cross_side_true_positive
            / max(1, cross_side_true_positive + cross_side_false_positive),
            "cross_side_recall": cross_side_true_positive
            / max(1, cross_side_true_positive + cross_side_false_negative),
            "onset_layout_accuracy": onset_layout_correct / max(1, onset_layout_total),
            "onset_side_precision": onset_side_true_positive
            / max(1, onset_side_true_positive + onset_side_false_positive),
            "onset_side_recall": onset_side_true_positive
            / max(1, onset_side_true_positive + onset_side_false_negative),
            "pure_side_accuracy": pure_side_correct / max(1, pure_side_total),
            "audio_onset_layout_accuracy": audio_layout_correct
            / max(1, audio_layout_total),
            "audio_onset_side_precision": audio_side_true_positive
            / max(1, audio_side_true_positive + audio_side_false_positive),
            "audio_onset_side_recall": audio_side_true_positive
            / max(1, audio_side_true_positive + audio_side_false_negative),
            "audio_pure_side_accuracy": audio_pure_side_correct
            / max(1, audio_pure_side_total),
            "positive_count_accuracy": positive_count_correct
            / max(1, positive_count_total),
            "positive_chord_precision": positive_chord_true_positive
            / max(1, positive_chord_true_positive + positive_chord_false_positive),
            "positive_chord_recall": positive_chord_true_positive
            / max(1, positive_chord_true_positive + positive_chord_false_negative),
        }
    )
    result.update(
        {
            f"{name}_accuracy": field_correct[name] / max(1, field_total[name])
            for name in FIELD_NAMES
        }
    )
    model.train()
    return result


def make_dataset(
    data_config: dict[str, object],
    split: str,
    windows_per_chart: int,
    seed: int,
    reference_mode: str = "auto",
    reference_required: bool = False,
    focus_required: bool = False,
    difficulty_feature_mode: str = "actual",
) -> SparseEventWindowDataset:
    return SparseEventWindowDataset(
        manifest_path=Path(str(data_config["manifest"])),
        split=split,
        window_ms=int(data_config["window_ms"]),
        coarse_bin_ms=int(data_config["coarse_bin_ms"]),
        fine_bin_ms=int(data_config["fine_bin_ms"]),
        max_events_per_bin=int(data_config["max_events_per_bin"]),
        feature_root=Path(str(data_config["feature_root"])),
        cached_only=True,
        windows_per_chart=windows_per_chart,
        seed=seed,
        phase_harmonics=int(data_config["phase_harmonics"]),
        use_base_phase=bool(data_config["use_base_phase"]),
        variable_song_ids_path=Path(str(data_config["variable_song_ids"])),
        max_sequence_events=int(data_config["max_sequence_events"]),
        max_duration_ms=int(data_config["max_duration_ms"]),
        position_min_10=int(data_config.get("position_min_10", -10)),
        position_max_10=int(data_config.get("position_max_10", 60)),
        width_min_10=int(data_config.get("width_min_10", 1)),
        width_max_10=int(data_config.get("width_max_10", 80)),
        side_width_scale=float(data_config.get("side_width_scale", 1.0)),
        include_reference_features=bool(data_config.get("include_reference_features", False)),
        reference_dropout_probability=float(
            data_config.get("reference_dropout_probability", 0.0)
        ),
        reference_mode=reference_mode,
        reference_required=reference_required,
        difficulty_overrides_path=(
            Path(str(data_config["difficulty_overrides"]))
            if data_config.get("difficulty_overrides")
            else None
        ),
        focus_required=focus_required,
        focus_difficulty_names=tuple(
            data_config.get("focus_difficulty_names", ["HARD", "MEGA", "GIGA", "TERA"])
        ),
        focus_min_level=int(data_config.get("focus_min_level", 13)),
        focus_max_level=int(data_config.get("focus_max_level", 17)),
        difficulty_feature_mode=difficulty_feature_mode,
    )


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_config = config["dataset"]
    train_config = config["training"]
    seed = int(train_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    output_dir = args.output_dir or Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    max_steps = args.max_steps or int(train_config["max_steps"])
    batch_size = args.batch_size or int(train_config["batch_size"])

    train_dataset = make_dataset(
        data_config, "train", int(data_config.get("train_windows_per_chart", 2)), seed
    )
    validation_dataset = make_dataset(
        data_config, "validation", int(data_config.get("validation_windows_per_chart", 1)), seed
    )
    candidate_flags = torch.tensor(
        [train_dataset.is_variable_index(index) for index in range(len(train_dataset))]
    )
    current_fraction = float(candidate_flags.float().mean())
    target_fraction = float(data_config.get("variable_candidate_sampling_fraction", 0.0))
    sampler = None
    weights = torch.ones(len(train_dataset), dtype=torch.double)
    weighted_sampling = False
    if current_fraction < target_fraction < 1.0 and current_fraction > 0:
        candidate_weight = (
            target_fraction * (1.0 - current_fraction)
            / (current_fraction * (1.0 - target_fraction))
        )
        weights[candidate_flags] = candidate_weight
        weighted_sampling = True
    focus_names = set(data_config.get("focus_difficulty_names", []))
    focus_fraction = float(data_config.get("focus_sampling_fraction", 0.0))
    focus_flags = torch.tensor(
        [
            train_dataset.is_focus_index(
                index,
                focus_names,
                int(data_config.get("focus_min_level", 13)),
                int(data_config.get("focus_max_level", 17)),
            )
            for index in range(len(train_dataset))
        ]
    )
    current_focus_fraction = float(focus_flags.float().mean())
    if current_focus_fraction < focus_fraction < 1.0 and current_focus_fraction > 0:
        focus_weight = (
            focus_fraction * (1.0 - current_focus_fraction)
            / (current_focus_fraction * (1.0 - focus_fraction))
        )
        weights[focus_flags] *= focus_weight
        weighted_sampling = True
    if weighted_sampling:
        sampler = WeightedRandomSampler(
            weights,
            len(train_dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(train_config["num_workers"]),
        pin_memory=True,
        persistent_workers=int(train_config["num_workers"]) > 0,
        drop_last=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    planner_checkpoint = torch.load(
        Path(config["audio_encoder_checkpoint"]), map_location="cpu", weights_only=True
    )
    planner_data_config = planner_checkpoint["config"]["dataset"]
    planner_input_dim = int(planner_data_config["n_mels"]) * (
        int(planner_data_config["coarse_bin_ms"]) // int(planner_data_config["fine_bin_ms"])
    )
    audio_encoder = RhythmPlanner(
        n_mels=planner_input_dim, **planner_checkpoint["config"]["model"]
    )
    audio_encoder.load_state_dict(planner_checkpoint["model"])
    field_classes = {
        "delta_coarse": train_dataset.delta_coarse_classes,
        "offset": train_dataset.offset_classes,
        "residual": train_dataset.residual_classes,
        "side": 3,
        "type": 3,
        "position": train_dataset.position_classes,
        "width": train_dataset.width_classes,
        "duration_coarse": train_dataset.duration_coarse_classes,
        "duration_offset": train_dataset.offset_classes,
        "duration_residual": train_dataset.residual_classes,
    }
    model = SparseEventGenerator(
        audio_encoder=audio_encoder,
        field_classes=field_classes,
        max_sequence_length=train_dataset.max_sequence_events + 1,
        **config["model"],
    )
    initialization_checkpoint = config.get("initialize_checkpoint")
    initialization_report = None
    if initialization_checkpoint:
        initial = torch.load(
            Path(str(initialization_checkpoint)), map_location="cpu", weights_only=True
        )
        initial_state = initial["model"]
        position_shift = int(config.get("initialize_position_class_shift", 0))
        if position_shift:
            if not 0 < position_shift < field_classes["position"]:
                raise ValueError("initialize_position_class_shift is out of range")
            initial_state = {key: value.clone() for key, value in initial_state.items()}
            class_count = field_classes["position"]
            embedding_key = "field_embeddings.field_position.weight"
            old_embedding = initial_state[embedding_key]
            new_embedding = old_embedding.clone()
            new_embedding[:position_shift] = old_embedding[0]
            new_embedding[position_shift:class_count] = old_embedding[: class_count - position_shift]
            new_embedding[class_count] = old_embedding[class_count]
            initial_state[embedding_key] = new_embedding
            for suffix in ("weight", "bias"):
                head_key = f"field_heads.field_position.{suffix}"
                old_head = initial_state[head_key]
                new_head = old_head.clone()
                new_head[:position_shift] = old_head[0]
                new_head[position_shift:] = old_head[: class_count - position_shift]
                initial_state[head_key] = new_head
        reinitialized_keys = []
        target_state = model.state_dict()
        initial_state = dict(initial_state)
        for key in (
            "timing_multiplicity_head.weight",
            "timing_multiplicity_head.bias",
            "timing_side_multiplicity_head.weight",
            "timing_side_multiplicity_head.bias",
            "onset_layout_head.weight",
            "onset_layout_head.bias",
            "audio_onset_layout_head.weight",
            "audio_onset_layout_head.bias",
            "positive_multiplicity_head.weight",
            "positive_multiplicity_head.bias",
        ):
            if key in initial_state and (
                key not in target_state or initial_state[key].shape != target_state[key].shape
            ):
                del initial_state[key]
                reinitialized_keys.append(key)
        incompatible = model.load_state_dict(initial_state, strict=False)
        allowed_missing = {
            "budget_projection.0.weight",
            "budget_projection.0.bias",
            "budget_projection.2.weight",
            "budget_projection.2.bias",
            "position_continuous_head.weight",
            "position_continuous_head.bias",
            "position_coarse_head.weight",
            "position_coarse_head.bias",
            "position_residual_head.weight",
            "position_residual_head.bias",
            "current_side_geometry_embedding.weight",
            "current_type_geometry_embedding.weight",
            "current_timing_layout_embeddings.delta_coarse.weight",
            "current_timing_layout_embeddings.offset.weight",
            "current_timing_layout_embeddings.residual.weight",
            "timing_multiplicity_head.weight",
            "timing_multiplicity_head.bias",
            "timing_side_multiplicity_head.weight",
            "timing_side_multiplicity_head.bias",
            "onset_layout_head.weight",
            "onset_layout_head.bias",
            "audio_onset_layout_head.weight",
            "audio_onset_layout_head.bias",
            "positive_multiplicity_head.weight",
            "positive_multiplicity_head.bias",
            "reference_projection.0.weight",
            "reference_projection.0.bias",
            "reference_projection.2.weight",
            "reference_projection.2.bias",
            "difficulty_projection.0.weight",
            "difficulty_projection.0.bias",
            "difficulty_projection.2.weight",
            "difficulty_projection.2.bias",
            "decoder_difficulty_embedding.weight",
            "decoder_ranked_embedding.weight",
            "decoder_left_region_embedding.weight",
            "decoder_right_region_embedding.weight",
        }
        if set(incompatible.missing_keys) - allowed_missing or incompatible.unexpected_keys:
            raise ValueError(
                f"incompatible initialization checkpoint: missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        initialization_report = {
            "checkpoint": str(Path(str(initialization_checkpoint)).resolve()),
            "missing_keys": incompatible.missing_keys,
            "position_class_shift": position_shift,
            "reinitialized_keys": reinitialized_keys,
        }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    warmup_steps = int(train_config["warmup_steps"])

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, (step + 1) / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    action_weight = torch.tensor(
        [1.0, float(train_config["eos_class_weight"])], device=device
    )
    field_weights = {
        "side": torch.tensor(
            train_config.get("side_class_weight", [1.0, 1.0, 1.0]), device=device
        ),
        "type": torch.tensor(
            train_config.get("type_class_weight", [1.0, 1.0, 1.0]), device=device
        ),
    }
    timing_multiplicity_classes = int(
        config["model"].get("timing_multiplicity_classes", 0)
    )
    if timing_multiplicity_classes > 0:
        field_weights["fine_count"] = torch.tensor(
            train_config.get(
                "fine_count_class_weight",
                [0.05] + [1.0] * (timing_multiplicity_classes - 1),
            ),
            device=device,
        )
    timing_side_multiplicity_classes = int(
        config["model"].get("timing_side_multiplicity_classes", 0)
    )
    if timing_side_multiplicity_classes > 0:
        field_weights["fine_side_count"] = torch.tensor(
            train_config.get(
                "fine_side_count_class_weight",
                [0.02] + [1.0] * (timing_side_multiplicity_classes - 1),
            ),
            device=device,
        )
    positive_multiplicity_classes = int(
        config["model"].get("positive_multiplicity_classes", 0)
    )
    if positive_multiplicity_classes > 0:
        field_weights["positive_fine_count"] = torch.tensor(
            train_config.get(
                "positive_multiplicity_class_weight",
                [1.0] * positive_multiplicity_classes,
            ),
            device=device,
        )
    audio_onset_layout_classes = int(
        config["model"].get("audio_onset_layout_classes", 0)
    )
    if audio_onset_layout_classes > 0:
        side_presence_weight = float(
            train_config.get("audio_onset_side_presence_weight", 1.0)
        )
        cross_side_weight = float(
            train_config.get("audio_onset_cross_side_weight", 1.0)
        )
        if side_presence_weight <= 0 or cross_side_weight <= 0:
            raise ValueError("audio onset layout weights must be positive")
        audio_layout_weights = []
        for layout_class in range(audio_onset_layout_classes):
            left = (layout_class // 4) % 4
            right = (layout_class // 16) % 4
            weight = side_presence_weight if left + right > 0 else 1.0
            if left > 0 and right > 0:
                weight *= cross_side_weight
            audio_layout_weights.append(weight)
        field_weights["audio_onset_layout"] = torch.tensor(
            audio_layout_weights, device=device
        )
    position_ordinal_weight = float(train_config.get("position_ordinal_weight", 0.0))
    position_continuous_weight = float(train_config.get("position_continuous_weight", 0.0))
    position_hierarchical_weight = float(
        train_config.get("position_hierarchical_weight", 0.0)
    )
    timing_multiplicity_weight = float(
        train_config.get("timing_multiplicity_weight", 0.0)
    )
    timing_side_multiplicity_weight = float(
        train_config.get("timing_side_multiplicity_weight", 0.0)
    )
    onset_layout_weight = float(train_config.get("onset_layout_weight", 0.0))
    audio_onset_layout_weight = float(
        train_config.get("audio_onset_layout_weight", 0.0)
    )
    positive_multiplicity_weight = float(
        train_config.get("positive_multiplicity_weight", 0.0)
    )
    geometry_interaction_weights = {
        name: float(train_config.get(f"geometry_{name}_weight", 0.0))
        for name in (
            "simultaneous_nonoverlap",
            "mixed_type_nonoverlap",
            "tap_hold_repeat_nonoverlap",
            "chain_sandwich_nonoverlap",
        )
    }
    if any(weight < 0 for weight in geometry_interaction_weights.values()):
        raise ValueError("geometry interaction weights must be non-negative")
    geometry_interaction_config: dict[str, float | int] = {
        "coarse_bin_ms": int(data_config["coarse_bin_ms"]),
        "fine_bin_ms": int(data_config["fine_bin_ms"]),
        "width_min_10": int(data_config.get("width_min_10", 1)),
        "side_width_scale": float(data_config.get("side_width_scale", 2.0)),
        "tap_hold_repeat_lookback_ms": int(
            train_config.get("tap_hold_repeat_lookback_ms", 500)
        ),
        "chain_sandwich_lookback_ms": int(
            train_config.get("chain_sandwich_lookback_ms", 1000)
        ),
    }
    accumulation = int(train_config["gradient_accumulation"])
    log_path = output_dir / "metrics.jsonl"
    print(
        json.dumps(
            {
                "device": str(device),
                "total_parameters": parameter_count(model),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in model.parameters() if parameter.requires_grad
                ),
                "train_rows": len(train_dataset.rows),
                "max_steps": max_steps,
                "batch_size": batch_size,
                "field_classes": field_classes,
                "initialization": initialization_report,
                "focus_training_fraction": current_focus_fraction,
                "focus_sampling_target": focus_fraction,
                "geometry_interaction_weights": geometry_interaction_weights,
            }
        ),
        flush=True,
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    micro_step = 0
    while step < max_steps:
        for batch in train_loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                outputs = model(batch)
                loss, components = compute_loss(
                    outputs,
                    batch,
                    action_weight,
                    field_weights,
                    position_ordinal_weight,
                    position_continuous_weight,
                    position_hierarchical_weight,
                    timing_multiplicity_weight,
                    timing_side_multiplicity_weight,
                    onset_layout_weight,
                    audio_onset_layout_weight,
                    positive_multiplicity_weight,
                    geometry_interaction_weights,
                    geometry_interaction_config,
                )
                scaled_loss = loss / accumulation
            scaler.scale(scaled_loss).backward()
            micro_step += 1
            if micro_step % accumulation:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_config["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "learning_rate": optimizer.param_groups[0]["lr"],
                **{f"loss_{name}": value for name, value in components.items()},
                "truncated_windows": int(batch["sequence_truncated"].sum()),
                "geometry_clamped_events": int(batch["geometry_clamped_count"].sum()),
                "duration_clamped_events": int(batch["duration_clamped_count"].sum()),
                "reference_available": int(batch["reference_available"].sum()),
                "reference_used": int(batch["reference_used"].sum()),
            }
            if step == 1 or step % 10 == 0 or step == max_steps:
                print(json.dumps(record), flush=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            if step == 1 or step % int(train_config["validate_every"]) == 0 or step == max_steps:
                validation = evaluate(
                    model,
                    validation_loader,
                    device,
                    action_weight,
                    field_weights,
                    position_ordinal_weight,
                    position_continuous_weight,
                    position_hierarchical_weight,
                    timing_multiplicity_weight,
                    timing_side_multiplicity_weight,
                    onset_layout_weight,
                    audio_onset_layout_weight,
                    positive_multiplicity_weight,
                    geometry_interaction_weights,
                    geometry_interaction_config,
                )
                validation_record = {
                    "step": step,
                    **{f"validation_{key}": value for key, value in validation.items()},
                }
                print(json.dumps(validation_record), flush=True)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(validation_record) + "\n")
            if step % int(train_config["save_every"]) == 0 or step == max_steps:
                torch.save(
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "config": config,
                        "field_classes": field_classes,
                    },
                    output_dir / f"checkpoint_{step:07d}.pt",
                )
            if step >= max_steps:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
