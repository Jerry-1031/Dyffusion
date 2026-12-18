from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from dyffusion.sparse_model import (
    FIELD_NAMES,
    SparseEventGenerator,
    decode_position_indices,
    hierarchical_position_scores,
)


@dataclass
class PreparedWindow:
    memory: torch.Tensor
    batch: dict[str, torch.Tensor]
    planner_count: torch.Tensor
    planner_side: torch.Tensor
    planner_type: torch.Tensor
    planner_fine_probability: torch.Tensor
    planner_fine_count: torch.Tensor | None
    planner_fine_side_count: torch.Tensor | None
    audio_onset_layout_logits: torch.Tensor | None
    candidate_slots: list[tuple[float, int, int | None]]
    predicted_event_budget: int
    local_start_ms: int
    local_end_ms: int


def allocate_fine_indices(
    fine_scores: torch.Tensor, count: int, chord_relative_threshold: float
) -> list[int]:
    """Allocate event slots across fine offsets, reusing strong peaks for chords."""
    if count < 1:
        raise ValueError("planner count must be positive")
    if not 0 <= chord_relative_threshold <= 1:
        raise ValueError("chord relative threshold must be in [0, 1]")
    ranked = fine_scores.argsort(descending=True).tolist()
    if chord_relative_threshold == 0:
        return [ranked[index % len(ranked)] for index in range(count)]
    cutoff = float(fine_scores[ranked[0]]) * chord_relative_threshold
    active = [index for index in ranked if float(fine_scores[index]) >= cutoff]
    active = active[:count] or ranked[:1]
    return [active[index % len(active)] for index in range(count)]


def output_width(
    width_index: int,
    width_min_10: int,
    width_max_10: int,
    side: int,
    side_width_scale: float,
) -> float:
    width_10 = width_index + width_min_10
    if side > 0:
        width_10 = round(width_10 * side_width_scale)
    return min(width_max_10, max(width_min_10, width_10)) / 10


def select_candidate_slots(
    slots: list[tuple[float, int, int | None]],
    total: int,
    preserve_time_groups: bool,
) -> list[tuple[float, int, int | None]]:
    if total < 0 or total > len(slots):
        raise ValueError("candidate slot selection total is out of range")
    if not preserve_time_groups:
        return sorted(slots, key=lambda slot: slot[0], reverse=True)[:total]
    groups: dict[int, list[tuple[float, int, int | None]]] = {}
    for slot in slots:
        groups.setdefault(slot[1], []).append(slot)
    ranked_groups = sorted(
        groups.values(),
        key=lambda group: max(slot[0] for slot in group),
        reverse=True,
    )
    selected: list[tuple[float, int, int | None]] = []
    for group in ranked_groups:
        remaining = total - len(selected)
        if remaining <= 0:
            break
        selected.extend(
            sorted(group, key=lambda slot: slot[0], reverse=True)[:remaining]
        )
    return selected


def allocate_side_multiplicities(
    probabilities: torch.Tensor,
    total: int,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Choose the most likely three-side count composition with an exact total."""
    if probabilities.shape[0] != 3 or probabilities.ndim != 2:
        raise ValueError("side multiplicity probabilities must have shape [3, classes]")
    if total < 0 or total >= probabilities.shape[1]:
        raise ValueError("side multiplicity total is outside the class range")
    if temperature < 0 or not math.isfinite(temperature):
        raise ValueError("side multiplicity temperature must be finite and non-negative")
    candidates: list[tuple[float, tuple[int, int, int]]] = []
    for front in range(total + 1):
        for left in range(total - front + 1):
            right = total - front - left
            score = sum(
                math.log(float(probabilities[side, count].clamp_min(1e-12)))
                for side, count in enumerate((front, left, right))
            )
            candidates.append((score, (front, left, right)))
    if temperature > 0:
        scores = torch.tensor(
            [score / temperature for score, _ in candidates],
            device=probabilities.device,
        )
        selected = int(torch.multinomial(scores.softmax(dim=0), 1, generator=generator))
        best_counts = candidates[selected][1]
    else:
        best_counts = max(candidates, key=lambda candidate: candidate[0])[1]
    return [side for side, count in enumerate(best_counts) for _ in range(count)]


def decode_onset_layout(layout_class: int) -> tuple[int, int, int]:
    if not 0 <= layout_class < 64:
        raise ValueError("onset layout class must be in [0, 64)")
    return (
        layout_class % 4,
        (layout_class // 4) % 4,
        (layout_class // 16) % 4,
    )


def select_onset_layout(
    logits: torch.Tensor,
    total: int,
    left_region: int,
    right_region: int,
    initial_side_counts: list[int] | None = None,
    remaining_side_counts: list[int] | None = None,
    consumed_events: int = 0,
    budget_weight: float = 0.0,
    merge_lateral_symmetry: bool = False,
    generated_side_counts: list[int] | None = None,
    side_presence_bias: float = 0.0,
    cross_side_bias: float = 0.0,
    front_side_bias: float = 0.0,
) -> list[int]:
    """Select an exact joint side composition, with MIXER capped at one event."""
    if logits.ndim != 1 or logits.shape[0] != 64:
        raise ValueError("onset layout logits must contain 64 classes")
    if total < 1:
        raise ValueError("onset layout total must be positive")
    regions = (None, left_region, right_region)
    candidates: list[tuple[float, tuple[int, int, int]]] = []
    fallback: list[tuple[float, int, tuple[int, int, int]]] = []
    for layout_class in range(1, 64):
        counts = decode_onset_layout(layout_class)
        if merge_lateral_symmetry and counts[1] > counts[2]:
            continue
        if any(regions[side] == 1 and counts[side] > 1 for side in (1, 2)):
            continue
        count_total = sum(counts)
        score = float(logits[layout_class])
        if merge_lateral_symmetry and counts[1] != counts[2]:
            mirrored_class = counts[0] + 4 * counts[2] + 16 * counts[1]
            score = float(torch.logaddexp(logits[layout_class], logits[mirrored_class]))
        if counts[1] + counts[2] > 0:
            score += side_presence_bias
        if counts[1] > 0 and counts[2] > 0:
            score += cross_side_bias
        if counts[0] > 0 and counts[1] + counts[2] > 0:
            score += front_side_bias
        if (
            initial_side_counts is not None
            and remaining_side_counts is not None
            and budget_weight > 0
        ):
            initial_total = sum(initial_side_counts)
            progress = (consumed_events + total) / max(1, initial_total)
            schedule_error = 0.0
            for side in range(3):
                consumed_after = (
                    initial_side_counts[side]
                    - remaining_side_counts[side]
                    + counts[side]
                )
                target_after = initial_side_counts[side] * progress
                schedule_error += abs(consumed_after - target_after)
            score -= budget_weight * schedule_error
        if count_total == total:
            candidates.append((score, counts))
        elif count_total < total:
            fallback.append((score, count_total, counts))
    if candidates:
        counts = max(candidates, key=lambda item: item[0])[1]
    elif fallback:
        _, _, selected = max(
            fallback, key=lambda item: (item[1], item[0])
        )
        counts_list = list(selected)
        while sum(counts_list) < total:
            counts_list[0] += 1
        counts = tuple(counts_list)
    else:
        counts = (total, 0, 0)
    if merge_lateral_symmetry and counts[1] != counts[2]:
        mirrored = (counts[0], counts[2], counts[1])
        if generated_side_counts is not None:
            if generated_side_counts[1] < generated_side_counts[2]:
                counts = mirrored
            elif generated_side_counts[1] == generated_side_counts[2]:
                original_class = counts[0] + 4 * counts[1] + 16 * counts[2]
                mirrored_class = counts[0] + 4 * counts[2] + 16 * counts[1]
                if float(logits[mirrored_class]) > float(logits[original_class]):
                    counts = mirrored
    return [side for side, count in enumerate(counts) for _ in range(count)]


def smoothed_budget_log_prior(count: int, total: int, categories: int = 9) -> float:
    """Return a finite categorical log prior even after a soft budget reaches zero."""
    if count < 0 or total < 0 or categories < 1:
        raise ValueError("budget counts must be non-negative and categories must be positive")
    return math.log((count + 1) / (total + categories))


def sample_positive_multiplicity(
    probabilities: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None,
) -> int:
    if temperature <= 0:
        return int(probabilities.argmax())
    positive = probabilities[1:].clamp_min(1e-12)
    scores = positive.log() / temperature
    return 1 + int(torch.multinomial(scores.softmax(dim=0), 1, generator=generator))


def sample_strictly_positive_multiplicity(
    probabilities: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None,
) -> int:
    if temperature <= 0:
        return 1 + int(probabilities.argmax())
    scores = probabilities.clamp_min(1e-12).log() / temperature
    return 1 + int(torch.multinomial(scores.softmax(dim=0), 1, generator=generator))


def position_history_penalty(
    generated: list[dict[str, object]],
    current_time_ms: int,
    current_side: str,
    position_classes: int,
    position_min_10: int,
    repeat_weight: float,
    chord_weight: float,
    radius_10: int,
    lookback_ms: int,
    device: torch.device,
) -> torch.Tensor:
    penalty = torch.zeros(position_classes, device=device)
    if repeat_weight <= 0 and chord_weight <= 0:
        return penalty
    indices = torch.arange(position_classes, device=device)
    radius = max(1, radius_10)
    for event in reversed(generated):
        delta = current_time_ms - int(event["time_ms"])
        if delta < 0:
            continue
        if delta > lookback_ms:
            break
        if delta == 0:
            weight = chord_weight
        elif event["side"] == current_side:
            weight = repeat_weight * (1.0 - delta / max(1, lookback_ms))
        else:
            continue
        if weight <= 0:
            continue
        previous_index = round(float(event["position"]) * 10) - position_min_10
        penalty -= weight * torch.exp(-(indices - previous_index).abs() / radius)
    return penalty.clamp_min(-2.0)


def interval_overlap_fraction(
    candidate_positions: torch.Tensor,
    candidate_width: float,
    existing_position: float,
    existing_width: float,
) -> torch.Tensor:
    """Return overlap/min-width for XML left-boundary intervals."""
    candidate_end = candidate_positions + candidate_width
    existing_end = existing_position + existing_width
    overlap = (
        torch.minimum(candidate_end, torch.tensor(existing_end, device=candidate_positions.device))
        - torch.maximum(
            candidate_positions,
            torch.tensor(existing_position, device=candidate_positions.device),
        )
    ).clamp_min(0.0)
    return overlap / max(1e-6, min(candidate_width, existing_width))


def geometry_interaction_training_losses(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    coarse_bin_ms: int = 20,
    fine_bin_ms: int = 5,
    width_min_10: int = 1,
    side_width_scale: float = 2.0,
    tap_hold_repeat_lookback_ms: int = 500,
    chain_sandwich_lookback_ms: int = 1000,
) -> dict[str, torch.Tensor]:
    """Build differentiable geometry negatives from teacher-forced events.

    Only target pairs that are spatially disjoint are used as negatives. This
    preserves deliberate overlaps in source charts while teaching the decoder
    not to invent them. Chain-Chain repeats are intentionally absent.
    """
    position_logits = outputs["position"]
    zero = position_logits.sum() * 0.0
    losses = {
        "simultaneous_nonoverlap": zero,
        "mixed_type_nonoverlap": zero,
        "tap_hold_repeat_nonoverlap": zero,
        "chain_sandwich_nonoverlap": zero,
    }
    event_mask = batch["event_target_mask"]
    if not bool(event_mask.any()):
        return losses

    target_position = batch["decoder_target_position"]
    target_side = batch["decoder_target_side"]
    target_type = batch["decoder_target_type"]
    target_width = (batch["decoder_target_width"] + int(width_min_10)).to(
        position_logits.dtype
    )
    width_scale = torch.where(
        target_side == 0,
        torch.ones_like(target_width),
        torch.full_like(target_width, float(side_width_scale)),
    )
    target_width = target_width * width_scale
    delta_ms = (
        batch["decoder_target_delta_coarse"] * int(coarse_bin_ms)
        + batch["decoder_target_offset"] * int(fine_bin_ms)
        + batch["decoder_target_residual"]
    )
    target_time = delta_ms.cumsum(dim=1)
    position_grid = torch.arange(
        position_logits.shape[-1], device=position_logits.device, dtype=position_logits.dtype
    )
    predicted_position = (position_logits.softmax(dim=-1) * position_grid).sum(dim=-1)

    predicted_start = predicted_position
    predicted_end = predicted_start + target_width
    predicted_overlap = (
        torch.minimum(predicted_end.unsqueeze(2), predicted_end.unsqueeze(1))
        - torch.maximum(predicted_start.unsqueeze(2), predicted_start.unsqueeze(1))
    ).clamp_min(0.0) / torch.minimum(
        target_width.unsqueeze(2), target_width.unsqueeze(1)
    ).clamp_min(1e-6)

    target_start = target_position.to(position_logits.dtype)
    target_end = target_start + target_width
    target_overlap = torch.maximum(
        target_start.unsqueeze(2), target_start.unsqueeze(1)
    ) < torch.minimum(target_end.unsqueeze(2), target_end.unsqueeze(1))
    time_delta = target_time.unsqueeze(1) - target_time.unsqueeze(2)
    same_time = time_delta == 0
    same_side = target_side.unsqueeze(2) == target_side.unsqueeze(1)
    same_type = target_type.unsqueeze(2) == target_type.unsqueeze(1)
    upper_triangle = torch.triu(
        torch.ones(
            target_time.shape[1],
            target_time.shape[1],
            dtype=torch.bool,
            device=target_time.device,
        ),
        diagonal=1,
    )
    valid_pairs = (
        event_mask.unsqueeze(2)
        & event_mask.unsqueeze(1)
        & upper_triangle.unsqueeze(0)
    )
    disjoint_target = ~target_overlap

    simultaneous_mask = valid_pairs & same_time & same_side & disjoint_target
    mixed_type_mask = simultaneous_mask & ~same_type
    tap_or_hold = target_type < 2
    tap_hold_repeat_mask = (
        valid_pairs
        & same_side
        & same_type
        & tap_or_hold.unsqueeze(2)
        & (time_delta > 0)
        & (time_delta <= int(tap_hold_repeat_lookback_ms))
        & disjoint_target
    )

    def masked_overlap_mean(mask: torch.Tensor) -> torch.Tensor:
        count = mask.sum()
        if not bool(count):
            return zero
        return predicted_overlap[mask].mean()

    losses["simultaneous_nonoverlap"] = masked_overlap_mean(simultaneous_mask)
    losses["mixed_type_nonoverlap"] = masked_overlap_mean(mixed_type_mask)
    losses["tap_hold_repeat_nonoverlap"] = masked_overlap_mean(tap_hold_repeat_mask)

    sandwich_values: list[torch.Tensor] = []
    for batch_index in range(position_logits.shape[0]):
        indices = torch.nonzero(event_mask[batch_index], as_tuple=False).flatten().tolist()
        times = target_time[batch_index].detach().cpu().tolist()
        sides = target_side[batch_index].detach().cpu().tolist()
        types = target_type[batch_index].detach().cpu().tolist()
        positions = target_position[batch_index].detach().cpu().tolist()
        widths = target_width[batch_index].detach().cpu().tolist()
        for side in (0, 1, 2):
            side_indices = [index for index in indices if int(sides[index]) == side]
            for earlier, middle, current in zip(side_indices, side_indices[1:], side_indices[2:]):
                earlier_time = int(times[earlier])
                middle_time = int(times[middle])
                current_time = int(times[current])
                if not (
                    earlier_time < middle_time < current_time
                    and current_time - earlier_time <= chain_sandwich_lookback_ms
                    and int(types[earlier]) == 2
                    and int(types[middle]) != 2
                    and int(types[current]) == 2
                ):
                    continue
                earlier_position = int(positions[earlier])
                current_position = int(positions[current])
                earlier_width = float(widths[earlier])
                current_width = float(widths[current])
                endpoints_overlap = max(earlier_position, current_position) < min(
                    earlier_position + earlier_width, current_position + current_width
                )
                if not endpoints_overlap:
                    sandwich_values.append(predicted_overlap[batch_index, earlier, current])
    if sandwich_values:
        losses["chain_sandwich_nonoverlap"] = torch.stack(sandwich_values).mean()
    return losses


def geometry_interaction_position_penalty(
    generated: list[dict[str, object]],
    current_time_ms: int,
    current_side: str,
    current_type: str,
    candidate_width: float,
    position_classes: int,
    position_min_10: int,
    simultaneous_overlap_weight: float,
    mixed_type_overlap_weight: float,
    tap_hold_repeat_overlap_weight: float,
    chain_sandwich_weight: float,
    tap_hold_repeat_lookback_ms: int,
    chain_sandwich_lookback_ms: int,
    device: torch.device,
) -> torch.Tensor:
    penalty = torch.zeros(position_classes, device=device)
    if max(
        simultaneous_overlap_weight,
        mixed_type_overlap_weight,
        tap_hold_repeat_overlap_weight,
        chain_sandwich_weight,
    ) <= 0:
        return penalty
    positions = (
        torch.arange(position_classes, device=device, dtype=torch.float32)
        + position_min_10
    ) / 10.0
    same_side_recent: list[dict[str, object]] = []
    for event in reversed(generated):
        delta = current_time_ms - int(event["time_ms"])
        if delta < 0:
            continue
        if delta > max(tap_hold_repeat_lookback_ms, chain_sandwich_lookback_ms):
            break
        if event["side"] != current_side:
            continue
        same_side_recent.append(event)
        weight = 0.0
        if delta == 0:
            weight += simultaneous_overlap_weight
            if event["type"] != current_type:
                weight += mixed_type_overlap_weight
        elif (
            0 < delta <= tap_hold_repeat_lookback_ms
            and current_type in {"tap", "hold"}
            and event["type"] == current_type
        ):
            weight += tap_hold_repeat_overlap_weight
        if weight > 0:
            penalty -= weight * interval_overlap_fraction(
                positions,
                candidate_width,
                float(event["position"]),
                float(event["width"]),
            )

    if current_type == "chain" and chain_sandwich_weight > 0 and len(same_side_recent) >= 2:
        middle, earlier = same_side_recent[0], same_side_recent[1]
        if (
            middle["type"] != "chain"
            and earlier["type"] == "chain"
            and current_time_ms - int(earlier["time_ms"]) <= chain_sandwich_lookback_ms
        ):
            penalty -= chain_sandwich_weight * interval_overlap_fraction(
                positions,
                candidate_width,
                float(earlier["position"]),
                float(earlier["width"]),
            )
    return penalty.clamp_min(-2.0)


def recent_same_side_type_run(
    generated: list[dict[str, object]], side: str, note_type: str
) -> int:
    length = 0
    for event in reversed(generated):
        if event["side"] != side:
            continue
        if event["type"] != note_type:
            break
        length += 1
    return length


def select_position_and_width(
    outputs: dict[str, torch.Tensor],
    field_classes: dict[str, int],
    position_decode: str = "expectation",
    geometry_temperature: float = 0.0,
    generator: torch.Generator | None = None,
    position_temperature: float = 0.0,
    width_temperature: float = 0.0,
    geometry_top_p: float = 1.0,
    position_score_adjustment: torch.Tensor | None = None,
) -> tuple[int, int, float | None, float]:
    def sample(logits: torch.Tensor, temperature: float) -> tuple[int, float]:
        probability = (logits / temperature).softmax(dim=-1)
        if geometry_top_p < 1.0:
            sorted_probability, sorted_indices = probability.sort(descending=True)
            keep = sorted_probability.cumsum(dim=-1) - sorted_probability <= geometry_top_p
            filtered = torch.zeros_like(probability)
            filtered[sorted_indices[keep]] = probability[sorted_indices[keep]]
            probability = filtered / filtered.sum().clamp_min(1e-12)
        index = int(torch.multinomial(probability, 1, generator=generator))
        return index, float(logits.log_softmax(dim=-1)[index])

    continuous_position_index: float | None = None
    width = int(outputs["width"][0, -1].argmax())
    geometry_log_probability = 0.0
    effective_position_temperature = position_temperature or geometry_temperature
    effective_width_temperature = width_temperature or geometry_temperature
    if effective_position_temperature > 0:
        position_scores = hierarchical_position_scores(
            outputs,
            field_classes["position"],
            outputs["position_residual"].shape[-1]
            if "position_residual" in outputs
            else 1,
        )[0, -1]
        if position_score_adjustment is not None:
            position_scores = position_scores + position_score_adjustment
        position, log_probability = sample(position_scores, effective_position_temperature)
        geometry_log_probability += log_probability
    elif "position_continuous" in outputs:
        continuous_position_index = float(outputs["position_continuous"][0, -1].sigmoid()) * (
            field_classes["position"] - 1
        )
        position = round(continuous_position_index)
    elif "position_coarse" in outputs:
        position = int(
            decode_position_indices(
                outputs,
                field_classes["position"],
                outputs["position_residual"].shape[-1],
            )[0, -1]
        )
    elif position_decode == "expectation":
        probability = outputs["position"][0, -1].softmax(dim=-1)
        position = round(
            float((probability * torch.arange(probability.numel(), device=probability.device)).sum())
        )
    else:
        position = int(outputs["position"][0, -1].argmax())
    if effective_width_temperature > 0:
        width, log_probability = sample(
            outputs["width"][0, -1], effective_width_temperature
        )
        geometry_log_probability += log_probability
    return position, width, continuous_position_index, geometry_log_probability


def allowed_side_type(
    side: int, note_type: int, left_region: int, right_region: int
) -> bool:
    if side == 0:
        return True
    region = left_region if side == 1 else right_region
    if region == 0:
        return note_type in (0, 1)
    if region == 1:
        return note_type == 2
    return True


def select_timing_near_anchor(
    outputs: dict[str, torch.Tensor],
    prepared: PreparedWindow,
    anchor_time_ms: int,
    previous_time_ms: int,
    coarse_bin_ms: int,
    fine_bin_ms: int,
    relax_ms: int,
    decoder_weight: float,
    planner_weight: float,
    anchor_weight: float,
) -> tuple[int, int, int, int]:
    if relax_ms < 0:
        raise ValueError("timing relaxation must be non-negative")
    residual_scores = outputs["residual"][0, -1].log_softmax(dim=-1)
    if relax_ms == 0:
        residual = int(residual_scores.argmax())
        time_ms = min(
            prepared.local_end_ms - 1,
            max(previous_time_ms, anchor_time_ms + residual),
        )
        delta_coarse, within_coarse = divmod(time_ms - previous_time_ms, coarse_bin_ms)
        offset, residual = divmod(within_coarse, fine_bin_ms)
        return time_ms, delta_coarse, offset, residual

    delta_scores = outputs["delta_coarse"][0, -1].log_softmax(dim=-1)
    offset_scores = outputs["offset"][0, -1].log_softmax(dim=-1)
    minimum = max(previous_time_ms, prepared.local_start_ms, anchor_time_ms - relax_ms)
    maximum = min(prepared.local_end_ms - 1, anchor_time_ms + relax_ms)
    times = torch.arange(minimum, maximum + 1, device=delta_scores.device)
    deltas = times - previous_time_ms
    delta_coarse = torch.div(deltas, coarse_bin_ms, rounding_mode="floor")
    valid = delta_coarse < delta_scores.numel()
    if not bool(valid.any()):
        raise RuntimeError("no valid timing candidate near planner anchor")
    times = times[valid]
    deltas = deltas[valid]
    delta_coarse = delta_coarse[valid]
    within_coarse = deltas.remainder(coarse_bin_ms)
    offsets = torch.div(within_coarse, fine_bin_ms, rounding_mode="floor")
    residuals = within_coarse.remainder(fine_bin_ms)
    coarse_indices = torch.div(times, coarse_bin_ms, rounding_mode="floor").clamp_max(
        prepared.planner_fine_probability.shape[0] - 1
    )
    fine_indices = torch.div(
        times.remainder(coarse_bin_ms), fine_bin_ms, rounding_mode="floor"
    ).clamp_max(prepared.planner_fine_probability.shape[1] - 1)
    scores = decoder_weight * (
        delta_scores[delta_coarse] + offset_scores[offsets] + residual_scores[residuals]
    )
    scores = scores + planner_weight * prepared.planner_fine_probability[
        coarse_indices, fine_indices
    ].clamp_min(1e-8).log()
    scores = scores - anchor_weight * (times - anchor_time_ms).abs() / max(1, relax_ms)
    best = int(scores.argmax())
    return (
        int(times[best]),
        int(delta_coarse[best]),
        int(offsets[best]),
        int(residuals[best]),
    )


@torch.inference_mode()
def prepare_window(
    model: SparseEventGenerator,
    batch: dict[str, torch.Tensor],
    window_ms: int,
    coarse_bin_ms: int,
    fine_bin_ms: int,
    planner_threshold: float = 0.5,
    local_start_ms: int = 0,
    local_end_ms: int | None = None,
    chord_relative_threshold: float = 0.0,
    multiplicity_temperature: float = 0.0,
    side_multiplicity_temperature: float = 0.0,
    generator: torch.Generator | None = None,
    multiplicity_chord_bias: float = 0.0,
    multiplicity_high_chord_bias: float = 0.0,
) -> PreparedWindow:
    local_end_ms = window_ms if local_end_ms is None else local_end_ms
    if not 0 <= local_start_ms < local_end_ms <= window_ms:
        raise ValueError("invalid local ownership interval")
    audio_memory = model.encode_audio(batch)
    memory = model.condition_memory(audio_memory, batch)
    planner_presence = model.audio_encoder.presence_head(audio_memory).squeeze(-1).sigmoid()[0]
    planner_count = model.audio_encoder.count_head(audio_memory).argmax(dim=-1)[0]
    side_logits = model.audio_encoder.side_head(audio_memory)
    type_logits = model.audio_encoder.type_head(audio_memory)
    side_correction = torch.tensor(
        model.planner_side_logit_correction,
        dtype=side_logits.dtype,
        device=side_logits.device,
    )
    type_correction = torch.tensor(
        model.planner_type_logit_correction,
        dtype=type_logits.dtype,
        device=type_logits.device,
    )
    planner_side = (side_logits - side_correction).sigmoid()[0]
    planner_type = (type_logits - type_correction).sigmoid()[0]
    planner_offset = model.audio_encoder.fine_offset_head(audio_memory).sigmoid()[0]
    planner_fine_probability = planner_presence.unsqueeze(-1) * planner_offset
    planner_fine_count = None
    planner_fine_count_probability = None
    positive_multiplicity = False
    if model.positive_multiplicity_head is not None:
        fine_count_logits = model.predict_positive_multiplicity(memory)
        fine_count_logits = fine_count_logits.clone()
        fine_count_logits[..., 1:] += multiplicity_chord_bias
        fine_count_logits[..., 2:] += multiplicity_high_chord_bias
        planner_fine_count_probability = fine_count_logits.softmax(dim=-1)[0]
        planner_fine_count = fine_count_logits.argmax(dim=-1)[0] + 1
        positive_multiplicity = True
    elif model.timing_multiplicity_head is not None:
        fine_count_logits = model.predict_timing_multiplicity(memory)
        planner_fine_count_probability = fine_count_logits.softmax(dim=-1)[0]
        planner_fine_count = fine_count_logits.argmax(dim=-1)[0]
    planner_fine_side_count = None
    planner_fine_side_probability = None
    if model.timing_side_multiplicity_head is not None:
        side_logits = model.predict_timing_side_multiplicity(memory)
        planner_fine_side_probability = side_logits.softmax(dim=-1)[0]
        planner_fine_side_count = side_logits.argmax(dim=-1)[0]
    audio_onset_layout_logits = None
    if model.audio_onset_layout_head is not None:
        audio_onset_layout_logits = model.predict_audio_onset_layout(memory)[0]

    slots: list[tuple[float, int, int | None]] = []
    predicted_event_budget = 0
    for coarse_index in range(planner_count.shape[0]):
        coarse_start = coarse_index * coarse_bin_ms
        if not bool(batch["valid_mask"][0, coarse_index]):
            continue
        fine_scores = planner_fine_probability[coarse_index]
        count = max(1, int(planner_count[coarse_index]))
        owned_slots = []
        side_hints: list[int | None]
        if planner_fine_count is not None:
            fine_indices = []
            side_hints = []
            for fine_index, multiplicity in enumerate(planner_fine_count[coarse_index]):
                slot_count = int(multiplicity)
                if slot_count > 0 and planner_fine_count_probability is not None:
                    if positive_multiplicity:
                        slot_count = sample_strictly_positive_multiplicity(
                            planner_fine_count_probability[coarse_index, fine_index],
                            multiplicity_temperature,
                            generator,
                        )
                    else:
                        slot_count = sample_positive_multiplicity(
                            planner_fine_count_probability[coarse_index, fine_index],
                            multiplicity_temperature,
                            generator,
                        )
                fine_indices.extend([fine_index] * slot_count)
                if planner_fine_side_probability is None:
                    side_hints.extend([None] * slot_count)
                    continue
                probabilities = planner_fine_side_probability[coarse_index, fine_index]
                side_hints.extend(
                    allocate_side_multiplicities(
                        probabilities,
                        slot_count,
                        side_multiplicity_temperature,
                        generator,
                    )
                )
            if len(fine_indices) < count:
                fallback = allocate_fine_indices(
                    fine_scores,
                    count - len(fine_indices),
                    max(chord_relative_threshold, 0.5),
                )
                fine_indices.extend(fallback)
                side_hints.extend([None] * len(fallback))
        else:
            fine_indices = allocate_fine_indices(fine_scores, count, chord_relative_threshold)
            side_hints = [None] * len(fine_indices)
        for fine_index, side_hint in zip(fine_indices, side_hints):
            time_ms = coarse_start + fine_index * fine_bin_ms
            if local_start_ms <= time_ms < local_end_ms:
                score = float(fine_scores[fine_index].clamp_min(1e-12).log())
                slots.append((score, time_ms, side_hint))
                owned_slots.append(float(fine_scores[fine_index]))
        if owned_slots and max(owned_slots) >= planner_threshold:
            predicted_event_budget += len(owned_slots)
    return PreparedWindow(
        memory=memory,
        batch=batch,
        planner_count=planner_count,
        planner_side=planner_side,
        planner_type=planner_type,
        planner_fine_probability=planner_fine_probability,
        planner_fine_count=planner_fine_count,
        planner_fine_side_count=planner_fine_side_count,
        audio_onset_layout_logits=audio_onset_layout_logits,
        candidate_slots=slots,
        predicted_event_budget=predicted_event_budget,
        local_start_ms=local_start_ms,
        local_end_ms=local_end_ms,
    )


@torch.inference_mode()
def decode_prepared_window(
    model: SparseEventGenerator,
    prepared: PreparedWindow,
    field_classes: dict[str, int],
    coarse_bin_ms: int,
    fine_bin_ms: int,
    position_min_10: int,
    width_min_10: int,
    target_event_count: int,
    window_start_ms: int,
    target_pair_counts: list[list[int]] | None = None,
    planner_layout_weight: float = 1.0,
    budget_weight: float = 1.0,
    position_decode: str = "expectation",
    geometry_temperature: float = 0.0,
    generator: torch.Generator | None = None,
    timing_relax_ms: int = 0,
    decoder_timing_weight: float = 1.0,
    planner_timing_weight: float = 1.0,
    anchor_timing_weight: float = 0.5,
    position_temperature: float = 0.0,
    width_temperature: float = 0.0,
    geometry_top_p: float = 1.0,
    side_width_scale: float = 1.0,
    position_repeat_penalty: float = 0.0,
    chord_position_penalty: float = 0.0,
    position_penalty_radius_10: int = 2,
    position_penalty_lookback_ms: int = 1000,
    type_repeat_penalty: float = 0.0,
    type_repeat_free_run: int = 2,
    audio_layout_side_bias: float = 0.0,
    audio_layout_cross_side_bias: float = 0.0,
    audio_layout_front_side_bias: float = 0.0,
    simultaneous_overlap_penalty: float = 0.0,
    mixed_type_overlap_penalty: float = 0.0,
    tap_hold_repeat_overlap_penalty: float = 0.0,
    chain_sandwich_penalty: float = 0.0,
    tap_hold_repeat_lookback_ms: int = 500,
    chain_sandwich_lookback_ms: int = 1000,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if target_event_count < 0:
        raise ValueError("target_event_count must be non-negative")
    if geometry_temperature < 0:
        raise ValueError("geometry_temperature must be non-negative")
    if position_temperature < 0 or width_temperature < 0:
        raise ValueError("geometry temperatures must be non-negative")
    if not 0 < geometry_top_p <= 1:
        raise ValueError("geometry_top_p must be in (0, 1]")
    if side_width_scale <= 0 or not math.isfinite(side_width_scale):
        raise ValueError("side width scale must be finite and positive")
    if target_event_count > model.max_sequence_length - 1:
        raise ValueError("target budget exceeds decoder sequence capacity")
    if target_pair_counts is not None:
        if len(target_pair_counts) != 3 or any(len(row) != 3 for row in target_pair_counts):
            raise ValueError("target_pair_counts must be a 3x3 matrix")
        if sum(map(sum, target_pair_counts)) != target_event_count:
            raise ValueError("pair counts must sum to target_event_count")
        remaining_pairs = [row.copy() for row in target_pair_counts]
    else:
        remaining_pairs = None

    initial_pairs = [row.copy() for row in remaining_pairs] if remaining_pairs is not None else None

    def budget_state() -> list[float]:
        if remaining_pairs is None or initial_pairs is None:
            return [0.0] * 8
        initial_types = [sum(initial_pairs[side][note_type] for side in range(3)) for note_type in range(3)]
        remaining_types = [sum(remaining_pairs[side][note_type] for side in range(3)) for note_type in range(3)]
        remaining_sides = [sum(remaining_pairs[side]) for side in range(3)]
        initial_game_notes = initial_types[0] + 2 * initial_types[1] + initial_types[2]
        remaining_game_notes = remaining_types[0] + 2 * remaining_types[1] + remaining_types[2]
        remaining_events = sum(remaining_types)
        denominator = max(1, target_event_count)
        return [
            remaining_events / denominator,
            remaining_game_notes / max(1, initial_game_notes),
            *(value / denominator for value in remaining_sides),
            *(value / denominator for value in remaining_types),
        ]

    if target_event_count > len(prepared.candidate_slots):
        raise ValueError(
            f"target budget {target_event_count} exceeds {len(prepared.candidate_slots)} planner slots"
        )
    chosen_slots = select_candidate_slots(
        prepared.candidate_slots,
        target_event_count,
        preserve_time_groups=prepared.planner_fine_count is not None,
    )
    selected_slots = sorted(
        (
            (time_ms, side_hint)
            for _, time_ms, side_hint in chosen_slots
        ),
        key=lambda slot: (slot[0], -1 if slot[1] is None else slot[1]),
    )
    onset_slot_totals: dict[int, int] = {}
    for anchor_time_ms, _ in selected_slots:
        onset_slot_totals[anchor_time_ms] = onset_slot_totals.get(anchor_time_ms, 0) + 1
    onset_side_hints: dict[int, list[int]] = {}
    input_values = {name: [int(field_classes[name])] for name in FIELD_NAMES}
    budget_history = [budget_state()]
    generated: list[dict[str, object]] = []
    geometry_log_probability = 0.0
    timing_shifts: list[int] = []
    local_time_ms = prepared.local_start_ms
    left_region = int(prepared.batch["left_region"][0])
    right_region = int(prepared.batch["right_region"][0])

    for anchor_time_ms, side_hint in selected_slots:
        decoder_inputs = {
            name: torch.tensor(
                [values], dtype=torch.long, device=prepared.memory.device
            )
            for name, values in input_values.items()
        }
        decoder_valid_mask = torch.ones(
            1,
            len(input_values["type"]),
            dtype=torch.bool,
            device=prepared.memory.device,
        )
        outputs = model.decode(
            prepared.memory,
            prepared.batch["valid_mask"],
            decoder_inputs,
            decoder_valid_mask,
            torch.tensor(
                [budget_history], dtype=torch.float32, device=prepared.memory.device
            ),
            prepared.batch.get("difficulty_features"),
            prepared.batch.get("difficulty"),
            prepared.batch.get("ranked"),
            prepared.batch.get("left_region"),
            prepared.batch.get("right_region"),
        )
        predicted = {name: int(outputs[name][0, -1].argmax()) for name in FIELD_NAMES}
        (
            candidate_time_ms,
            predicted["delta_coarse"],
            predicted["offset"],
            predicted["residual"],
        ) = select_timing_near_anchor(
            outputs,
            prepared,
            anchor_time_ms,
            local_time_ms,
            coarse_bin_ms,
            fine_bin_ms,
            timing_relax_ms,
            decoder_timing_weight,
            planner_timing_weight,
            anchor_timing_weight,
        )
        timing_shifts.append(candidate_time_ms - anchor_time_ms)
        coarse_index = min(
            prepared.planner_count.shape[0] - 1, candidate_time_ms // coarse_bin_ms
        )

        if model.condition_layout_on_current_timing:
            outputs.update(
                model.condition_layout(
                    outputs["decoder_hidden"][:, -1:],
                    torch.tensor(
                        [[predicted["delta_coarse"]]], device=prepared.memory.device
                    ),
                    torch.tensor([[predicted["offset"]]], device=prepared.memory.device),
                    torch.tensor([[predicted["residual"]]], device=prepared.memory.device),
                )
            )
        if model.audio_onset_layout_head is not None or model.onset_layout_head is not None:
            if anchor_time_ms not in onset_side_hints:
                if prepared.audio_onset_layout_logits is not None:
                    anchor_coarse_index, within_coarse_ms = divmod(
                        anchor_time_ms, coarse_bin_ms
                    )
                    anchor_fine_index = min(
                        prepared.audio_onset_layout_logits.shape[1] - 1,
                        within_coarse_ms // fine_bin_ms,
                    )
                    onset_layout_logits = prepared.audio_onset_layout_logits[
                        min(
                            prepared.audio_onset_layout_logits.shape[0] - 1,
                            anchor_coarse_index,
                        ),
                        anchor_fine_index,
                    ]
                else:
                    onset_layout_logits = model.predict_onset_layout(
                        outputs["decoder_hidden"][:, -1:],
                        torch.tensor(
                            [[predicted["delta_coarse"]]], device=prepared.memory.device
                        ),
                        torch.tensor([[predicted["offset"]]], device=prepared.memory.device),
                        torch.tensor([[predicted["residual"]]], device=prepared.memory.device),
                    )[0, -1]
                initial_side_counts = None
                remaining_side_counts = None
                generated_side_counts = [
                    sum(event["side"] == side_name for event in generated)
                    for side_name in ("front", "left", "right")
                ]
                if (
                    prepared.audio_onset_layout_logits is None
                    and initial_pairs is not None
                    and remaining_pairs is not None
                ):
                    initial_side_counts = [sum(row) for row in initial_pairs]
                    remaining_side_counts = [
                        target - consumed
                        for target, consumed in zip(
                            initial_side_counts, generated_side_counts
                        )
                    ]
                onset_side_hints[anchor_time_ms] = select_onset_layout(
                    onset_layout_logits,
                    onset_slot_totals[anchor_time_ms],
                    left_region,
                    right_region,
                    initial_side_counts,
                    remaining_side_counts,
                    len(generated),
                    budget_weight,
                    prepared.audio_onset_layout_logits is not None
                    and left_region == right_region,
                    generated_side_counts,
                    audio_layout_side_bias
                    if prepared.audio_onset_layout_logits is not None
                    else 0.0,
                    audio_layout_cross_side_bias
                    if prepared.audio_onset_layout_logits is not None
                    else 0.0,
                    audio_layout_front_side_bias
                    if prepared.audio_onset_layout_logits is not None
                    else 0.0,
                )
            side_hint = onset_side_hints[anchor_time_ms].pop(0)
        side_scores = (
            outputs["side"][0, -1]
            - torch.tensor(
                model.planner_side_logit_correction,
                dtype=outputs["side"].dtype,
                device=outputs["side"].device,
            )
        ).log_softmax(dim=-1)
        type_scores = (
            outputs["type"][0, -1]
            - torch.tensor(
                model.planner_type_logit_correction,
                dtype=outputs["type"].dtype,
                device=outputs["type"].device,
            )
        ).log_softmax(dim=-1)
        candidates: list[tuple[float, int, int]] = []
        pair_total = sum(map(sum, remaining_pairs)) if remaining_pairs is not None else 0
        joint_layout = (
            model.audio_onset_layout_head is not None
            or model.onset_layout_head is not None
        )
        hint_available = side_hint is not None and any(
            allowed_side_type(side_hint, note_type, left_region, right_region)
            and (
                joint_layout
                or remaining_pairs is None
                or remaining_pairs[side_hint][note_type] > 0
            )
            for note_type in range(3)
        )
        for side in range(3):
            if hint_available and side != side_hint:
                continue
            for note_type in range(3):
                if not allowed_side_type(side, note_type, left_region, right_region):
                    continue
                if (
                    not joint_layout
                    and remaining_pairs is not None
                    and remaining_pairs[side][note_type] <= 0
                ):
                    continue
                score = float(side_scores[side] + type_scores[note_type])
                score += planner_layout_weight * (
                    math.log(float(prepared.planner_side[coarse_index, side].clamp_min(1e-6)))
                    + math.log(float(prepared.planner_type[coarse_index, note_type].clamp_min(1e-6)))
                )
                if remaining_pairs is not None:
                    score += budget_weight * smoothed_budget_log_prior(
                        remaining_pairs[side][note_type], pair_total
                    )
                if note_type in (0, 1) and type_repeat_penalty > 0:
                    run = recent_same_side_type_run(
                        generated,
                        ("front", "left", "right")[side],
                        ("tap", "hold", "chain")[note_type],
                    )
                    score -= type_repeat_penalty * max(0, run - type_repeat_free_run + 1)
                candidates.append((score, side, note_type))
        if not candidates:
            raise RuntimeError("no legal side/type pair remains during constrained decoding")
        _, predicted["side"], predicted["type"] = max(candidates)
        if model.condition_geometry_on_current_layout:
            outputs.update(
                model.condition_geometry(
                    outputs["decoder_hidden"][:, -1:],
                    torch.tensor([[predicted["side"]]], device=prepared.memory.device),
                    torch.tensor([[predicted["type"]]], device=prepared.memory.device),
                )
            )
        candidate_output_width = output_width(
            int(outputs["width"][0, -1].argmax()),
            width_min_10,
            width_min_10 + field_classes["width"] - 1,
            predicted["side"],
            side_width_scale,
        )
        position_adjustment = position_history_penalty(
            generated,
            window_start_ms + candidate_time_ms,
            ("front", "left", "right")[predicted["side"]],
            field_classes["position"],
            position_min_10,
            position_repeat_penalty,
            chord_position_penalty,
            position_penalty_radius_10,
            position_penalty_lookback_ms,
            prepared.memory.device,
        )
        position_adjustment += geometry_interaction_position_penalty(
            generated,
            window_start_ms + candidate_time_ms,
            ("front", "left", "right")[predicted["side"]],
            ("tap", "hold", "chain")[predicted["type"]],
            candidate_output_width,
            field_classes["position"],
            position_min_10,
            simultaneous_overlap_penalty,
            mixed_type_overlap_penalty,
            tap_hold_repeat_overlap_penalty,
            chain_sandwich_penalty,
            tap_hold_repeat_lookback_ms,
            chain_sandwich_lookback_ms,
            prepared.memory.device,
        )
        (
            predicted["position"],
            predicted["width"],
            continuous_position_index,
            event_geometry_log_probability,
        ) = select_position_and_width(
            outputs,
            field_classes,
            position_decode,
            geometry_temperature,
            generator,
            position_temperature,
            width_temperature,
            geometry_top_p,
            position_adjustment,
        )
        geometry_log_probability += event_geometry_log_probability
        if (
            remaining_pairs is not None
            and remaining_pairs[predicted["side"]][predicted["type"]] > 0
        ):
            remaining_pairs[predicted["side"]][predicted["type"]] -= 1
        budget_history.append(budget_state())

        local_time_ms = candidate_time_ms
        duration_ms = 0
        if predicted["type"] == 1:
            duration_ms = (
                predicted["duration_coarse"] * coarse_bin_ms
                + predicted["duration_offset"] * fine_bin_ms
                + predicted["duration_residual"]
            )
        event: dict[str, object] = {
            "time_ms": window_start_ms + local_time_ms,
            "side": ("front", "left", "right")[predicted["side"]],
            "type": ("tap", "hold", "chain")[predicted["type"]],
            "position": (
                (continuous_position_index if continuous_position_index is not None else predicted["position"])
                + position_min_10
            )
            / 10,
            "width": output_width(
                predicted["width"],
                width_min_10,
                width_min_10 + field_classes["width"] - 1,
                predicted["side"],
                side_width_scale,
            ),
        }
        if predicted["type"] == 1:
            event["duration_ms"] = duration_ms
        generated.append(event)
        for name in FIELD_NAMES:
            input_values[name].append(predicted[name])

    diagnostics = {
        "predicted_event_budget": prepared.predicted_event_budget,
        "requested_event_budget": target_event_count,
        "selected_slots": [time_ms for time_ms, _ in selected_slots],
        "selected_side_hints": [side for _, side in selected_slots],
        "local_start_ms": prepared.local_start_ms,
        "local_end_ms": prepared.local_end_ms,
        "geometry_log_probability": geometry_log_probability,
        "timing_relax_ms": timing_relax_ms,
        "mean_absolute_anchor_shift_ms": (
            sum(abs(value) for value in timing_shifts) / max(1, len(timing_shifts))
        ),
        "max_absolute_anchor_shift_ms": max((abs(value) for value in timing_shifts), default=0),
    }
    return generated, diagnostics
