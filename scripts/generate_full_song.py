from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from xml.etree import ElementTree as ET

import torch

from dyffusion.budgets import (
    allocate_counts,
    balanced_side_type_pairs,
    distribute_categories,
    game_notes_to_event_types,
)
from dyffusion.chart_xml import write_chart_xml
from dyffusion.count_prior import predict_count_prior
from dyffusion.rhythm_data import read_events
from dyffusion.sparse_decode import (
    PreparedWindow,
    decode_prepared_window,
    prepare_window,
    select_candidate_slots,
)
from evaluate_sparse import load_model
from train_sparse import make_dataset


def triple_weights(value: str) -> tuple[float, float, float]:
    values = tuple(float(item) for item in value.split(","))
    if len(values) != 3 or any(item < 0 or not math.isfinite(item) for item in values):
        raise argparse.ArgumentTypeError("expected three finite non-negative comma-separated values")
    if sum(values) <= 0:
        raise argparse.ArgumentTypeError("at least one weight must be positive")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and stitch a complete Dynamix chart.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--cid", required=True)
    parser.add_argument("--stride-ms", type=int, default=6000)
    parser.add_argument("--planner-threshold", type=float, default=0.5)
    parser.add_argument("--planner-layout-weight", type=float, default=1.0)
    parser.add_argument("--budget-weight", type=float, default=1.0)
    parser.add_argument("--chord-relative-threshold", type=float, default=0.0)
    parser.add_argument("--multiplicity-temperature", type=float, default=0.0)
    parser.add_argument("--side-multiplicity-temperature", type=float, default=0.0)
    parser.add_argument("--count-calibration", type=Path)
    parser.add_argument("--count-prior", type=Path)
    parser.add_argument("--target-game-notes", type=int)
    parser.add_argument("--side-weights", type=triple_weights, metavar="FRONT,LEFT,RIGHT")
    parser.add_argument("--type-weights", type=triple_weights, metavar="TAP,HOLD,CHAIN")
    parser.add_argument("--use-reference-budgets", action="store_true")
    parser.add_argument("--reference-cid", help="Sibling chart used as optional model context.")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--candidate-count", type=int, default=1)
    parser.add_argument("--geometry-temperature", type=float, default=0.0)
    # v16 manual baseline used stochastic geometry; deterministic argmax collapses positions near center.
    parser.add_argument("--position-temperature", type=float, default=0.25)
    parser.add_argument("--width-temperature", type=float, default=1.0)
    parser.add_argument("--geometry-top-p", type=float, default=0.95)
    parser.add_argument("--position-repeat-penalty", type=float, default=0.3)
    parser.add_argument("--chord-position-penalty", type=float, default=0.6)
    parser.add_argument("--position-penalty-radius-10", type=int, default=2)
    parser.add_argument("--position-penalty-lookback-ms", type=int, default=1000)
    parser.add_argument("--type-repeat-penalty", type=float, default=0.0)
    parser.add_argument("--type-repeat-free-run", type=int, default=2)
    parser.add_argument("--audio-layout-side-bias", type=float, default=0.0)
    parser.add_argument("--audio-layout-cross-side-bias", type=float, default=0.0)
    parser.add_argument("--audio-layout-front-side-bias", type=float, default=-0.15)
    parser.add_argument("--audio-layout-calibration", type=Path)
    parser.add_argument("--multiplicity-chord-bias", type=float, default=0.0)
    parser.add_argument("--multiplicity-high-chord-bias", type=float, default=0.0)
    parser.add_argument("--simultaneous-overlap-penalty", type=float, default=0.12)
    parser.add_argument("--mixed-type-overlap-penalty", type=float, default=0.08)
    parser.add_argument("--tap-hold-repeat-overlap-penalty", type=float, default=0.06)
    parser.add_argument("--chain-sandwich-penalty", type=float, default=0.08)
    parser.add_argument("--tap-hold-repeat-lookback-ms", type=int, default=500)
    parser.add_argument("--chain-sandwich-lookback-ms", type=int, default=1000)
    parser.add_argument("--side-width-scale", type=float)
    parser.add_argument("--rerank-overlap-weight", type=float, default=2.0)
    parser.add_argument("--rerank-collapse-weight", type=float, default=0.0)
    parser.add_argument("--timing-relax-ms", type=int, default=0)
    parser.add_argument("--decoder-timing-weight", type=float, default=1.0)
    parser.add_argument("--planner-timing-weight", type=float, default=1.0)
    parser.add_argument("--anchor-timing-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-xml", type=Path, required=True)
    return parser.parse_args()


def window_starts(duration_ms: int, window_ms: int, stride_ms: int, alignment_ms: int) -> list[int]:
    if not 0 < stride_ms <= window_ms or stride_ms % alignment_ms:
        raise ValueError("stride must be aligned and in (0, window_ms]")
    aligned_duration = math.ceil(duration_ms / alignment_ms) * alignment_ms
    last_start = max(0, aligned_duration - window_ms)
    starts = list(range(0, last_start + 1, stride_ms))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return sorted(set(starts))


def ownership_intervals(starts: list[int], window_ms: int, duration_ms: int, alignment_ms: int) -> list[tuple[int, int]]:
    boundaries = [0]
    for left, right in zip(starts, starts[1:]):
        midpoint = (left + window_ms + right) / 2
        boundaries.append(round(midpoint / alignment_ms) * alignment_ms)
    boundaries.append(math.ceil(duration_ms / alignment_ms) * alignment_ms)
    return [
        (max(0, boundaries[i] - start), min(window_ms, boundaries[i + 1] - start))
        for i, start in enumerate(starts)
    ]


def region_allowed(left_region: str, right_region: str) -> list[list[bool]]:
    def side_allowed(region: str) -> list[bool]:
        if region == "PAD":
            return [True, True, False]
        if region == "MIXER":
            return [False, False, True]
        return [True, True, True]

    return [[True, True, True], side_allowed(left_region), side_allowed(right_region)]


def event_counts(events: list[dict[str, object]], key: str, values: tuple[str, str, str]) -> list[int]:
    return [sum(event[key] == value for event in events) for value in values]


def allocate_global_planner_slots(prepared: list[PreparedWindow], total: int) -> list[int]:
    all_slots = [
        (score, window_index, time_ms, side_hint)
        for window_index, window in enumerate(prepared)
        for score, time_ms, side_hint in window.candidate_slots
    ]
    if total > len(all_slots):
        raise ValueError(f"target requires {total} events but planner exposes only {len(all_slots)} slots")
    groups: dict[tuple[int, int], list[tuple[float, int, int, int | None]]] = {}
    for slot in all_slots:
        groups.setdefault((slot[1], slot[2]), []).append(slot)
    ranked_groups = sorted(
        groups.values(), key=lambda group: max(slot[0] for slot in group), reverse=True
    )
    counts = [0] * len(prepared)
    selected = 0
    for group in ranked_groups:
        remaining = total - selected
        if remaining <= 0:
            break
        take = min(remaining, len(group))
        counts[group[0][1]] += take
        selected += take
    return counts


def infer_planner_layout_budgets(
    prepared: list[PreparedWindow], window_totals: list[int], coarse_bin_ms: int
) -> tuple[list[int], list[int]]:
    side_weights = [0.0, 0.0, 0.0]
    type_weights = [0.0, 0.0, 0.0]
    for window, total in zip(prepared, window_totals):
        selected = select_candidate_slots(
            window.candidate_slots,
            total,
            preserve_time_groups=window.planner_fine_count is not None,
        )
        for _, time_ms, _ in selected:
            coarse_index = min(window.planner_count.shape[0] - 1, time_ms // coarse_bin_ms)
            for index in range(3):
                side_weights[index] += float(window.planner_side[coarse_index, index])
                type_weights[index] += float(window.planner_type[coarse_index, index])
    total = sum(window_totals)
    return allocate_counts(total, side_weights), allocate_counts(total, type_weights)


def compare_events(generated: list[dict[str, object]], target: list[dict[str, object]], tolerance_ms: int) -> dict[str, float]:
    generated = sorted(generated, key=lambda event: int(event["time_ms"]))
    target = sorted(target, key=lambda event: int(event["time_ms"]))
    i = j = matches = 0
    matched_pairs: list[tuple[dict[str, object], dict[str, object]]] = []
    while i < len(generated) and j < len(target):
        generated_time = int(generated[i]["time_ms"])
        target_time = int(target[j]["time_ms"])
        if generated_time < target_time - tolerance_ms:
            i += 1
        elif target_time < generated_time - tolerance_ms:
            j += 1
        else:
            matches += 1
            matched_pairs.append((generated[i], target[j]))
            i += 1
            j += 1
    precision = matches / max(1, len(generated))
    recall = matches / max(1, len(target))
    result = {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "matches": matches,
    }
    if matched_pairs:
        result.update(
            {
                "side_accuracy": sum(a["side"] == b["side"] for a, b in matched_pairs) / matches,
                "type_accuracy": sum(a["type"] == b["type"] for a, b in matched_pairs) / matches,
                "position_mae": sum(abs(float(a["position"]) - float(b["position"])) for a, b in matched_pairs) / matches,
                "width_mae": sum(abs(float(a["width"]) - float(b["width"])) for a, b in matched_pairs) / matches,
            }
        )
    return result


def geometry_overlap_metrics(events: list[dict[str, object]]) -> dict[str, float]:
    groups: dict[tuple[int, str], list[dict[str, object]]] = {}
    for event in events:
        groups.setdefault((int(event["time_ms"]), str(event["side"])), []).append(event)
    pair_count = 0
    overlapping_pairs = 0
    overlap_fraction_sum = 0.0
    for group in groups.values():
        for left_index, left in enumerate(group):
            left_start = float(left["position"])
            left_width = max(1e-6, float(left["width"]))
            left_end = left_start + left_width
            for right in group[left_index + 1 :]:
                right_start = float(right["position"])
                right_width = max(1e-6, float(right["width"]))
                right_end = right_start + right_width
                pair_count += 1
                overlap = max(0.0, min(left_end, right_end) - max(left_start, right_start))
                if overlap > 0:
                    overlapping_pairs += 1
                    overlap_fraction_sum += overlap / min(left_width, right_width)
    return {
        "simultaneous_same_side_pairs": pair_count,
        "simultaneous_overlap_pairs": overlapping_pairs,
        "simultaneous_overlap_pair_fraction": overlapping_pairs / max(1, pair_count),
        "mean_overlap_fraction": overlap_fraction_sum / max(1, overlapping_pairs),
    }


def geometry_diversity_metrics(events: list[dict[str, object]]) -> dict[str, float]:
    positions = [float(event["position"]) for event in events]
    widths = [float(event["width"]) for event in events]
    repeated = transitions = 0
    for side in ("front", "left", "right"):
        side_events = [event for event in events if event["side"] == side]
        for left, right in zip(side_events, side_events[1:]):
            transitions += 1
            repeated += (
                abs(float(left["position"]) - float(right["position"])) < 0.05
                and abs(float(left["width"]) - float(right["width"])) < 0.05
            )
    return {
        "position_std": statistics.pstdev(positions) if len(positions) > 1 else 0.0,
        "width_std": statistics.pstdev(widths) if len(widths) > 1 else 0.0,
        "width_1_ratio": sum(abs(width - 1.0) < 0.05 for width in widths)
        / max(1, len(widths)),
        "exact_geometry_repeat_rate": repeated / max(1, transitions),
    }


def geometry_collapse_penalty(metrics: dict[str, float]) -> float:
    return (
        max(0.0, 1.0 - metrics["position_std"]) ** 2
        + max(0.0, 0.25 - metrics["width_std"]) ** 2
        + max(0.0, metrics["width_1_ratio"] - 0.90) ** 2
        + max(0.0, metrics["exact_geometry_repeat_rate"] - 0.20) ** 2
    )


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if args.candidate_count < 1:
        raise ValueError("candidate-count must be positive")
    if args.geometry_temperature < 0:
        raise ValueError("geometry-temperature must be non-negative")
    if args.position_temperature < 0 or args.width_temperature < 0:
        raise ValueError("geometry temperatures must be non-negative")
    if not 0 < args.geometry_top_p <= 1:
        raise ValueError("geometry-top-p must be in (0, 1]")
    if args.timing_relax_ms < 0:
        raise ValueError("timing-relax-ms must be non-negative")
    if args.candidate_count > 1 and max(
        args.geometry_temperature, args.position_temperature, args.width_temperature
    ) <= 0:
        raise ValueError("multiple candidates require a positive geometry-temperature")
    if args.use_reference_budgets and any(
        value is not None for value in (args.target_game_notes, args.side_weights, args.type_weights)
    ):
        raise ValueError("reference budgets cannot be combined with explicit budgets")
    if args.reference_cid and args.no_reference:
        raise ValueError("reference-cid cannot be combined with no-reference")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    count_scale = 1.0
    count_calibration = None
    planner_threshold = args.planner_threshold
    if args.count_calibration is not None:
        count_calibration = json.loads(args.count_calibration.read_text(encoding="utf-8"))[
            "selected"
        ]
        if count_calibration["method"] != "argmax":
            raise ValueError("full-song generation currently supports argmax count calibration")
        planner_threshold = float(count_calibration["threshold"])
        count_scale = float(count_calibration["scale"])
    count_prior = None
    if args.count_prior is not None:
        count_prior = json.loads(args.count_prior.read_text(encoding="utf-8"))["calibration"]
    config = checkpoint["config"]
    side_width_scale = (
        args.side_width_scale
        if args.side_width_scale is not None
        else float(config["dataset"].get("side_width_scale", 1.0))
    )
    dataset = make_dataset(config["dataset"], args.split, 1, int(config["training"]["seed"]))
    matches = [index for index, row in enumerate(dataset.rows) if row["cid"] == args.cid]
    if not matches:
        raise ValueError(f"CID not found in {args.split}: {args.cid}")
    row_index = matches[0]
    row = dataset.rows[row_index]
    audio_layout_side_bias = args.audio_layout_side_bias
    audio_layout_cross_side_bias = args.audio_layout_cross_side_bias
    audio_layout_front_side_bias = args.audio_layout_front_side_bias
    multiplicity_chord_bias = args.multiplicity_chord_bias
    multiplicity_high_chord_bias = args.multiplicity_high_chord_bias
    if args.audio_layout_calibration is not None:
        layout_calibration = json.loads(
            args.audio_layout_calibration.read_text(encoding="utf-8")
        )
        region_order = {"PAD": 0, "MIXER": 1, "MULTI": 2}
        region_pair = sorted(
            (row["left_region"], row["right_region"]),
            key=region_order.__getitem__,
        )
        region_key = "|".join(region_pair)
        pair_calibration = layout_calibration.get(
            "region_pair_decision_calibration", {}
        ).get(region_key)
        if pair_calibration is None:
            pair_calibration = {
                "audio_layout_side_bias": layout_calibration[
                    "decision_audio_layout_side_bias"
                ],
                "audio_layout_cross_side_bias": layout_calibration[
                    "decision_audio_layout_cross_side_bias"
                ],
            }
        audio_layout_side_bias += float(pair_calibration["audio_layout_side_bias"])
        audio_layout_cross_side_bias += float(
            pair_calibration["audio_layout_cross_side_bias"]
        )
        multiplicity_calibration = layout_calibration.get(
            "multiplicity_decision_calibration", {}
        )
        multiplicity_chord_bias += float(
            multiplicity_calibration.get("multiplicity_chord_bias", 0.0)
        )
        multiplicity_high_chord_bias += float(
            multiplicity_calibration.get("multiplicity_high_chord_bias", 0.0)
        )
    reference_row_index = None
    sibling_indices = dataset.reference_siblings[row_index]
    if not args.no_reference and bool(config["dataset"].get("include_reference_features", False)):
        if args.reference_cid:
            reference_matches = [
                index for index in sibling_indices if dataset.rows[index]["cid"] == args.reference_cid
            ]
            if not reference_matches:
                raise ValueError("reference CID is not a sibling chart in the selected split")
            reference_row_index = reference_matches[0]
        elif sibling_indices:
            reference_row_index = min(sibling_indices, key=lambda index: dataset.rows[index]["cid"])
    reference_cid = (
        dataset.rows[reference_row_index]["cid"] if reference_row_index is not None else None
    )
    target_events = read_events(Path(row["events_path"]))["events"]
    duration_ms = math.ceil(float(row["audio_duration_seconds"]) * 1000)
    starts = window_starts(duration_ms, dataset.window_ms, args.stride_ms, dataset.coarse_bin_ms)
    intervals = ownership_intervals(starts, dataset.window_ms, duration_ms, dataset.coarse_bin_ms)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, device)
    model.eval()
    prepared = []
    planner_generator = None
    if max(args.multiplicity_temperature, args.side_multiplicity_temperature) > 0:
        planner_generator = torch.Generator(device=device).manual_seed(args.seed)
    for start_ms, (local_start, local_end) in zip(starts, intervals):
        sample = dataset.get_window(
            row_index,
            start_ms,
            reference_row_index=reference_row_index,
            force_reference=False if reference_row_index is None else None,
        )
        batch = {key: value.unsqueeze(0).to(device) for key, value in sample.items()}
        prepared.append(
            prepare_window(
                model,
                batch,
                dataset.window_ms,
                dataset.coarse_bin_ms,
                dataset.fine_bin_ms,
                planner_threshold,
                local_start,
                local_end,
                args.chord_relative_threshold,
                args.multiplicity_temperature,
                args.side_multiplicity_temperature,
                planner_generator,
                multiplicity_chord_bias,
                multiplicity_high_chord_bias,
            )
        )

    pair_windows: list[list[list[int]]] | None = None
    budget_source = "planner"
    if args.use_reference_budgets:
        budget_source = "reference_high_level_only"
        side_totals = event_counts(target_events, "side", ("front", "left", "right"))
        type_totals = event_counts(target_events, "type", ("tap", "hold", "chain"))
        total_game_notes = type_totals[0] + 2 * type_totals[1] + type_totals[2]
    elif args.target_game_notes is not None:
        budget_source = "explicit"
        if args.target_game_notes < 0:
            raise ValueError("target-game-notes must be non-negative")
        type_totals = list(
            game_notes_to_event_types(args.target_game_notes, args.type_weights or (1.0, 1.0, 1.0))
        )
        side_totals = allocate_counts(sum(type_totals), args.side_weights or (1.0, 1.0, 1.0))
        total_game_notes = args.target_game_notes
    else:
        side_totals = type_totals = []
        total_game_notes = None

    if total_game_notes is not None:
        total_events = sum(type_totals)
        window_totals = allocate_global_planner_slots(prepared, total_events)
        if any(value > int(config["dataset"]["max_sequence_events"]) for value in window_totals):
            raise ValueError("a window budget exceeds decoder capacity; use a shorter stride")
        global_pairs = balanced_side_type_pairs(
            side_totals,
            type_totals,
            region_allowed(row["left_region"], row["right_region"]),
        )
        flat_pairs = [global_pairs[side][note_type] for side in range(3) for note_type in range(3)]
        distributed = distribute_categories(window_totals, flat_pairs)
        pair_windows = [
            [flat[side * 3 : side * 3 + 3] for side in range(3)] for flat in distributed
        ]
    else:
        raw_planner_event_count = sum(window.predicted_event_budget for window in prepared)
        calibrated_planner_count = round(raw_planner_event_count * count_scale)
        if count_prior is not None:
            metadata_count = predict_count_prior(
                row,
                count_prior["coefficients"],
                float(count_prior["metadata_scale"]),
            )
            planner_weight = float(count_prior["planner_weight"])
            calibrated_event_count = round(
                planner_weight * calibrated_planner_count
                + (1.0 - planner_weight) * metadata_count
            )
        else:
            metadata_count = None
            calibrated_event_count = calibrated_planner_count
        window_totals = allocate_global_planner_slots(prepared, calibrated_event_count)
        allowed = region_allowed(row["left_region"], row["right_region"])
        side_totals, type_totals = infer_planner_layout_budgets(
            prepared, window_totals, dataset.coarse_bin_ms
        )
        while True:
            try:
                global_pairs = balanced_side_type_pairs(side_totals, type_totals, allowed)
                break
            except ValueError:
                movable = max((1, 2), key=lambda index: side_totals[index])
                if side_totals[movable] == 0:
                    raise
                side_totals[movable] -= 1
                side_totals[0] += 1
        flat_pairs = [
            global_pairs[side][note_type]
            for side in range(3)
            for note_type in range(3)
        ]
        distributed = distribute_categories(window_totals, flat_pairs)
        pair_windows = [
            [flat[side * 3 : side * 3 + 3] for side in range(3)]
            for flat in distributed
        ]

    candidates = []
    for candidate_index in range(args.candidate_count):
        generator = None
        if max(
            args.geometry_temperature, args.position_temperature, args.width_temperature
        ) > 0:
            generator = torch.Generator(device=device).manual_seed(args.seed + candidate_index)
        candidate_events: list[dict[str, object]] = []
        candidate_windows = []
        geometry_log_probability = 0.0
        for index, (start_ms, window, target_count) in enumerate(zip(starts, prepared, window_totals)):
            events, diagnostics = decode_prepared_window(
                model,
                window,
                checkpoint["field_classes"],
                dataset.coarse_bin_ms,
                dataset.fine_bin_ms,
                dataset.position_min_10,
                dataset.width_min_10,
                target_count,
                start_ms,
                pair_windows[index] if pair_windows is not None else None,
                planner_layout_weight=args.planner_layout_weight,
                budget_weight=args.budget_weight,
                geometry_temperature=args.geometry_temperature,
                generator=generator,
                timing_relax_ms=args.timing_relax_ms,
                decoder_timing_weight=args.decoder_timing_weight,
                planner_timing_weight=args.planner_timing_weight,
                anchor_timing_weight=args.anchor_timing_weight,
                position_temperature=args.position_temperature,
                width_temperature=args.width_temperature,
                geometry_top_p=args.geometry_top_p,
                side_width_scale=side_width_scale,
                position_repeat_penalty=args.position_repeat_penalty,
                chord_position_penalty=args.chord_position_penalty,
                position_penalty_radius_10=args.position_penalty_radius_10,
                position_penalty_lookback_ms=args.position_penalty_lookback_ms,
                type_repeat_penalty=args.type_repeat_penalty,
                type_repeat_free_run=args.type_repeat_free_run,
                audio_layout_side_bias=audio_layout_side_bias,
                audio_layout_cross_side_bias=audio_layout_cross_side_bias,
                audio_layout_front_side_bias=audio_layout_front_side_bias,
                simultaneous_overlap_penalty=args.simultaneous_overlap_penalty,
                mixed_type_overlap_penalty=args.mixed_type_overlap_penalty,
                tap_hold_repeat_overlap_penalty=args.tap_hold_repeat_overlap_penalty,
                chain_sandwich_penalty=args.chain_sandwich_penalty,
                tap_hold_repeat_lookback_ms=args.tap_hold_repeat_lookback_ms,
                chain_sandwich_lookback_ms=args.chain_sandwich_lookback_ms,
            )
            geometry_log_probability += float(diagnostics["geometry_log_probability"])
            candidate_events.extend(events)
            absolute_start = start_ms + window.local_start_ms
            absolute_end = start_ms + window.local_end_ms
            window_targets = [
                event for event in target_events if absolute_start <= int(event["time_ms"]) < absolute_end
            ]
            candidate_windows.append(
                {
                    "start_ms": start_ms,
                    **diagnostics,
                    "generated": len(events),
                    "target_events_in_owned_interval": len(window_targets),
                    "comparison_20ms": compare_events(events, window_targets, 20),
                }
            )
        candidate_events.sort(
            key=lambda event: (int(event["time_ms"]), str(event["side"]), float(event["position"]))
        )
        for event in candidate_events:
            if event["type"] == "hold":
                event["duration_ms"] = min(
                    int(event["duration_ms"]), max(0, duration_ms - int(event["time_ms"]))
                )
        overlap = geometry_overlap_metrics(candidate_events)
        diversity = geometry_diversity_metrics(candidate_events)
        collapse_penalty = geometry_collapse_penalty(diversity)
        normalized_log_probability = geometry_log_probability / max(1, len(candidate_events))
        rerank_score = normalized_log_probability - args.rerank_overlap_weight * float(
            overlap["simultaneous_overlap_pair_fraction"]
        ) - args.rerank_collapse_weight * collapse_penalty
        candidates.append(
            {
                "index": candidate_index,
                "seed": args.seed + candidate_index,
                "events": candidate_events,
                "windows": candidate_windows,
                "geometry_log_probability_per_event": normalized_log_probability,
                "overlap": overlap,
                "diversity": diversity,
                "collapse_penalty": collapse_penalty,
                "rerank_score": rerank_score,
                "comparison_20ms": compare_events(candidate_events, target_events, 20),
            }
        )
    selected_candidate = max(candidates, key=lambda candidate: float(candidate["rerank_score"]))
    generated = selected_candidate["events"]
    window_reports = selected_candidate["windows"]

    generated_side = event_counts(generated, "side", ("front", "left", "right"))
    generated_type = event_counts(generated, "type", ("tap", "hold", "chain"))
    generated_game_notes = generated_type[0] + 2 * generated_type[1] + generated_type[2]
    payload = {
        "chart_context": {
            "map_path": f"generated/{row['cid']}",
            "map_id": f"_map_dyffusion_{row['cid']}",
            "bar_per_min": float(row["bar_per_min"]),
            "base_bpm": float(row["bpm"]),
            "time_offset": float(row["time_offset"]),
            "left_region": row["left_region"],
            "right_region": row["right_region"],
        },
        "events": generated,
    }
    write_chart_xml(payload, args.output_xml)
    xml_root = ET.parse(args.output_xml).getroot()
    xml_assets = len(xml_root.findall(".//CMapNoteAsset"))
    expected_assets = generated_game_notes
    if xml_assets != expected_assets:
        raise RuntimeError(f"XML asset count {xml_assets} != game note count {expected_assets}")

    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "split": args.split,
        "song_id": row["song_id"],
        "cid": row["cid"],
        "music_title": row["music_title"],
        "reference_cid": reference_cid,
        "reference_used": reference_cid is not None,
        "audio_duration_ms": duration_ms,
        "window_ms": dataset.window_ms,
        "stride_ms": args.stride_ms,
        "window_count": len(starts),
        "generated_event_count": len(generated),
        "generated_game_note_count": generated_game_notes,
        "generated_side_counts": dict(zip(("front", "left", "right"), generated_side)),
        "generated_type_counts": dict(zip(("tap", "hold", "chain"), generated_type)),
        "requested_game_note_count": total_game_notes,
        "count_calibration": str(args.count_calibration.resolve()) if args.count_calibration else None,
        "count_prior": str(args.count_prior.resolve()) if args.count_prior else None,
        "planner_threshold": planner_threshold,
        "planner_layout_weight": args.planner_layout_weight,
        "budget_weight": args.budget_weight,
        "chord_relative_threshold": args.chord_relative_threshold,
        "multiplicity_temperature": args.multiplicity_temperature,
        "side_multiplicity_temperature": args.side_multiplicity_temperature,
        "planner_raw_event_count": sum(window.predicted_event_budget for window in prepared),
        "planner_calibrated_event_count": sum(window_totals),
        "metadata_prior_event_count": metadata_count if total_game_notes is None else None,
        "budget_source": budget_source,
        "candidate_count": args.candidate_count,
        "geometry_temperature": args.geometry_temperature,
        "position_temperature": args.position_temperature,
        "width_temperature": args.width_temperature,
        "geometry_top_p": args.geometry_top_p,
        "side_width_scale": side_width_scale,
        "position_repeat_penalty": args.position_repeat_penalty,
        "chord_position_penalty": args.chord_position_penalty,
        "position_penalty_radius_10": args.position_penalty_radius_10,
        "position_penalty_lookback_ms": args.position_penalty_lookback_ms,
        "type_repeat_penalty": args.type_repeat_penalty,
        "type_repeat_free_run": args.type_repeat_free_run,
        "audio_layout_calibration": str(args.audio_layout_calibration.resolve())
        if args.audio_layout_calibration
        else None,
        "audio_layout_side_bias": audio_layout_side_bias,
        "audio_layout_cross_side_bias": audio_layout_cross_side_bias,
        "audio_layout_front_side_bias": audio_layout_front_side_bias,
        "simultaneous_overlap_penalty": args.simultaneous_overlap_penalty,
        "mixed_type_overlap_penalty": args.mixed_type_overlap_penalty,
        "tap_hold_repeat_overlap_penalty": args.tap_hold_repeat_overlap_penalty,
        "chain_sandwich_penalty": args.chain_sandwich_penalty,
        "tap_hold_repeat_lookback_ms": args.tap_hold_repeat_lookback_ms,
        "chain_sandwich_lookback_ms": args.chain_sandwich_lookback_ms,
        "multiplicity_chord_bias": multiplicity_chord_bias,
        "multiplicity_high_chord_bias": multiplicity_high_chord_bias,
        "rerank_collapse_weight": args.rerank_collapse_weight,
        "timing_relax_ms": args.timing_relax_ms,
        "decoder_timing_weight": args.decoder_timing_weight,
        "planner_timing_weight": args.planner_timing_weight,
        "anchor_timing_weight": args.anchor_timing_weight,
        "selected_candidate_index": selected_candidate["index"],
        "selected_candidate_rerank_score": selected_candidate["rerank_score"],
        "candidate_reports": [
            {key: value for key, value in candidate.items() if key not in {"events", "windows"}}
            for candidate in candidates
        ],
        "applied_side_counts": dict(zip(("front", "left", "right"), side_totals))
        if side_totals
        else None,
        "applied_type_counts": dict(zip(("tap", "hold", "chain"), type_totals))
        if type_totals
        else None,
        "xml_asset_count": xml_assets,
        "xml_path": str(args.output_xml.resolve()),
        "onset_comparison": {
            f"tolerance_{value}ms": compare_events(generated, target_events, value)
            for value in (5, 10, 20, 50)
        },
        "windows": window_reports,
        "events": generated,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in {"events", "windows"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
