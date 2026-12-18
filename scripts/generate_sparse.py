from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from dyffusion.rhythm_data import read_events
from dyffusion.sparse_decode import select_position_and_width
from dyffusion.sparse_model import FIELD_NAMES
from evaluate_sparse import load_model
from train_sparse import make_dataset


def triple_counts(value: str) -> tuple[int, int, int]:
    values = tuple(int(item) for item in value.split(","))
    if len(values) != 3 or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("Expected three non-negative comma-separated integers")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Greedy constrained sparse event generation.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--cid")
    parser.add_argument("--reference-cid")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--max-events", type=int, default=256)
    parser.add_argument("--min-events", type=int, default=8)
    parser.add_argument("--eos-threshold", type=float, default=0.5)
    parser.add_argument("--planner-threshold", type=float, default=0.5)
    parser.add_argument("--planner-time-weight", type=float, default=2.0)
    parser.add_argument("--planner-layout-weight", type=float, default=1.0)
    parser.add_argument("--target-event-count", type=int)
    parser.add_argument(
        "--target-side-counts",
        type=triple_counts,
        metavar="FRONT,LEFT,RIGHT",
    )
    parser.add_argument(
        "--target-type-counts",
        type=triple_counts,
        metavar="TAP,HOLD,CHAIN",
    )
    parser.add_argument("--budget-weight", type=float, default=1.0)
    parser.add_argument(
        "--position-decode",
        choices=("argmax", "expectation"),
        default="expectation",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def allowed_side_type(side: int, note_type: int, left_region: int, right_region: int) -> bool:
    if side == 0:
        return True
    region = left_region if side == 1 else right_region
    if region == 0:
        return note_type in (0, 1)
    if region == 1:
        return note_type == 2
    return True


def compare_events(
    generated: list[dict[str, object]],
    targets: list[dict[str, object]],
    tolerance_ms: int,
) -> dict[str, float]:
    generated = sorted(generated, key=lambda event: int(event["time_ms"]))
    targets = sorted(targets, key=lambda event: int(event["time_ms"]))
    generated_index = 0
    target_index = 0
    matches: list[tuple[dict[str, object], dict[str, object]]] = []
    while generated_index < len(generated) and target_index < len(targets):
        generated_time = int(generated[generated_index]["time_ms"])
        target_time = int(targets[target_index]["time_ms"])
        if generated_time < target_time - tolerance_ms:
            generated_index += 1
        elif target_time < generated_time - tolerance_ms:
            target_index += 1
        else:
            matches.append((generated[generated_index], targets[target_index]))
            generated_index += 1
            target_index += 1
    precision = len(matches) / max(1, len(generated))
    recall = len(matches) / max(1, len(targets))
    output = {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "matched": float(len(matches)),
    }
    if matches:
        output.update(
            {
                "side_accuracy": sum(a["side"] == b["side"] for a, b in matches)
                / len(matches),
                "type_accuracy": sum(a["type"] == b["type"] for a, b in matches)
                / len(matches),
                "position_mae": sum(
                    abs(float(a["position"]) - float(b["position"])) for a, b in matches
                )
                / len(matches),
                "width_mae": sum(
                    abs(float(a["width"]) - float(b["width"])) for a, b in matches
                )
                / len(matches),
            }
        )
    return output


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if args.reference_cid and args.no_reference:
        raise ValueError("reference-cid cannot be combined with no-reference")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.target_event_count is not None and args.target_event_count < 0:
        raise ValueError("target-event-count must be non-negative")
    for label, counts in (
        ("side", args.target_side_counts),
        ("type", args.target_type_counts),
    ):
        if counts is not None and args.target_event_count is not None:
            if sum(counts) != args.target_event_count:
                raise ValueError(f"{label} counts must sum to target-event-count")
    config = checkpoint["config"]
    dataset = make_dataset(
        config["dataset"], args.split, 1, int(config["training"]["seed"])
    )
    if args.cid:
        matching = [index for index, row in enumerate(dataset.rows) if row["cid"] == args.cid]
        if not matching:
            raise ValueError(f"CID not found in {args.split}: {args.cid}")
        index = matching[0]
    else:
        index = 0
    row = dataset.rows[index]
    reference_row_index = None
    sibling_indices = dataset.reference_siblings[index]
    if not args.no_reference and bool(config["dataset"].get("include_reference_features", False)):
        if args.reference_cid:
            matches = [
                sibling for sibling in sibling_indices
                if dataset.rows[sibling]["cid"] == args.reference_cid
            ]
            if not matches:
                raise ValueError("reference CID is not a sibling chart in the selected split")
            reference_row_index = matches[0]
        elif sibling_indices:
            reference_row_index = min(sibling_indices, key=lambda sibling: dataset.rows[sibling]["cid"])
    default_sample = dataset[index]
    sample = dataset.get_window(
        index,
        int(default_sample["window_start_ms"]),
        reference_row_index=reference_row_index,
        force_reference=False if reference_row_index is None else None,
    )
    window_start_ms = int(sample["window_start_ms"])
    target_events = [
        event
        for event in read_events(Path(row["events_path"]))["events"]
        if window_start_ms <= int(event["time_ms"]) < window_start_ms + dataset.window_ms
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = {key: value.unsqueeze(0).to(device) for key, value in sample.items()}
    model = load_model(checkpoint, device)
    model.eval()
    audio_memory = model.encode_audio(batch)
    memory = model.condition_memory(audio_memory, batch)
    planner_presence = model.audio_encoder.presence_head(audio_memory).squeeze(-1).sigmoid()
    planner_count = model.audio_encoder.count_head(audio_memory).argmax(dim=-1)
    planner_side = model.audio_encoder.side_head(audio_memory).sigmoid()
    planner_type = model.audio_encoder.type_head(audio_memory).sigmoid()
    planner_offset = model.audio_encoder.fine_offset_head(audio_memory).sigmoid()
    planner_fine_probability = planner_presence.unsqueeze(-1) * planner_offset
    predicted_active_coarse = planner_fine_probability[0].amax(dim=-1) >= args.planner_threshold
    predicted_event_budget = int(
        torch.where(
            predicted_active_coarse,
            planner_count[0].clamp_min(1),
            torch.zeros_like(planner_count[0]),
        ).sum()
    )
    budget_time_slots: list[int] | None = None
    if args.target_event_count is not None:
        scored_slots: list[tuple[float, int]] = []
        for coarse_index in range(dataset.window_bins):
            count = max(1, int(planner_count[0, coarse_index]))
            fine_scores = planner_fine_probability[0, coarse_index]
            ranked_fine = fine_scores.argsort(descending=True).tolist()
            for slot_index in range(count):
                fine_index = ranked_fine[slot_index % len(ranked_fine)]
                scored_slots.append(
                    (
                        float(fine_scores[fine_index]),
                        coarse_index * dataset.coarse_bin_ms
                        + fine_index * dataset.fine_bin_ms,
                    )
                )
        budget_time_slots = sorted(
            time_ms
            for _, time_ms in sorted(scored_slots, reverse=True)[: args.target_event_count]
        )
    target_positive_bins = batch["presence"].bool()
    planner_diagnostics = {
        "target_side_positive_bins": {
            name: int(batch["side_target"][0, :, side][target_positive_bins[0]].sum())
            for side, name in enumerate(("front", "left", "right"))
        },
        "target_type_positive_bins": {
            name: int(batch["type_target"][0, :, note_type][target_positive_bins[0]].sum())
            for note_type, name in enumerate(("tap", "hold", "chain"))
        },
        "planner_side_mean_on_target_bins": {
            name: float(planner_side[0, :, side][target_positive_bins[0]].mean())
            for side, name in enumerate(("front", "left", "right"))
        },
        "planner_type_mean_on_target_bins": {
            name: float(planner_type[0, :, note_type][target_positive_bins[0]].mean())
            for note_type, name in enumerate(("tap", "hold", "chain"))
        },
    }
    field_classes = checkpoint["field_classes"]
    input_values = {name: [int(field_classes[name])] for name in FIELD_NAMES}
    generated_events = []
    local_time_ms = 0
    left_region = int(batch["left_region"])
    right_region = int(batch["right_region"])
    stop_reason = "max_events"
    generated_per_coarse_bin: dict[int, int] = {}
    remaining_side = list(args.target_side_counts) if args.target_side_counts else None
    remaining_type = list(args.target_type_counts) if args.target_type_counts else None
    initial_type = remaining_type.copy() if remaining_type is not None else None
    budget_total = args.target_event_count or predicted_event_budget

    def budget_state() -> list[float]:
        denominator = max(1, budget_total)
        remaining_events = max(0, budget_total - len(generated_events))
        sides = remaining_side or [0, 0, 0]
        types = remaining_type or [0, 0, 0]
        if initial_type is not None:
            initial_game = initial_type[0] + 2 * initial_type[1] + initial_type[2]
            remaining_game = types[0] + 2 * types[1] + types[2]
        else:
            initial_game = denominator
            remaining_game = remaining_events
        return [
            remaining_events / denominator,
            remaining_game / max(1, initial_game),
            *(value / denominator for value in sides),
            *(value / denominator for value in types),
        ]

    budget_history = [budget_state()]
    maximum = min(args.max_events, int(config["dataset"]["max_sequence_events"]))
    for _ in range(maximum):
        if (
            args.target_event_count is not None
            and len(generated_events) >= args.target_event_count
        ):
            stop_reason = "target_budget"
            break
        decoder_inputs = {
            name: torch.tensor([values], dtype=torch.long, device=device)
            for name, values in input_values.items()
        }
        decoder_valid_mask = torch.ones(
            1, len(input_values["type"]), dtype=torch.bool, device=device
        )
        outputs = model.decode(
            memory,
            batch["valid_mask"],
            decoder_inputs,
            decoder_valid_mask,
            torch.tensor([budget_history], dtype=torch.float32, device=device),
            batch.get("difficulty_features"),
            batch.get("difficulty"),
            batch.get("ranked"),
            batch.get("left_region"),
            batch.get("right_region"),
        )
        action_probability = outputs["action"][:, -1].softmax(dim=-1)[0, 1].item()
        current_coarse = min(dataset.window_bins - 1, local_time_ms // dataset.coarse_bin_ms)
        has_future_planner_event = bool(
            (planner_fine_probability[0, current_coarse + 1 :] >= args.planner_threshold).any()
        )
        if (
            len(generated_events) >= args.min_events
            and action_probability >= args.eos_threshold
            and not has_future_planner_event
            and args.target_event_count is None
        ):
            stop_reason = "eos"
            break
        predicted = {name: int(outputs[name][0, -1].argmax()) for name in FIELD_NAMES}
        residual_scores = outputs["residual"][0, -1].log_softmax(dim=-1)
        if budget_time_slots is not None:
            anchor_time_ms = budget_time_slots[len(generated_events)]
            residual = int(residual_scores.argmax())
            candidate_time_ms = max(local_time_ms, anchor_time_ms + residual)
            delta_ms = candidate_time_ms - local_time_ms
            predicted["delta_coarse"], within_coarse = divmod(
                delta_ms, dataset.coarse_bin_ms
            )
            predicted["offset"], predicted["residual"] = divmod(
                within_coarse, dataset.fine_bin_ms
            )
            coarse_index = min(
                dataset.window_bins - 1, candidate_time_ms // dataset.coarse_bin_ms
            )
        else:
            delta_coarse_scores = outputs["delta_coarse"][0, -1].log_softmax(dim=-1)
            offset_scores = outputs["offset"][0, -1].log_softmax(dim=-1)
            top_delta_count = min(32, delta_coarse_scores.numel())
            time_candidates = []
            for delta_coarse in delta_coarse_scores.topk(top_delta_count).indices.tolist():
                for offset in range(dataset.offset_classes):
                    for residual in range(dataset.residual_classes):
                        delta_ms = (
                            delta_coarse * dataset.coarse_bin_ms
                            + offset * dataset.fine_bin_ms
                            + residual
                        )
                        candidate_time_ms = local_time_ms + delta_ms
                        if candidate_time_ms >= dataset.window_ms:
                            continue
                        coarse_index, within_coarse_ms = divmod(
                            candidate_time_ms, dataset.coarse_bin_ms
                        )
                        fine_index = within_coarse_ms // dataset.fine_bin_ms
                        count_budget = max(1, int(planner_count[0, coarse_index]))
                        if generated_per_coarse_bin.get(coarse_index, 0) >= count_budget:
                            continue
                        planner_probability = float(
                            planner_fine_probability[0, coarse_index, fine_index].clamp_min(1e-6)
                        )
                        if planner_probability < args.planner_threshold:
                            continue
                        score = float(
                            delta_coarse_scores[delta_coarse]
                            + offset_scores[offset]
                            + residual_scores[residual]
                        ) + args.planner_time_weight * math.log(planner_probability)
                        time_candidates.append(
                            (score, delta_coarse, offset, residual, candidate_time_ms, coarse_index)
                        )
            if not time_candidates:
                stop_reason = "no_valid_time"
                break
            (
                _,
                predicted["delta_coarse"],
                predicted["offset"],
                predicted["residual"],
                candidate_time_ms,
                coarse_index,
            ) = max(time_candidates)
        side_scores = outputs["side"][0, -1].log_softmax(dim=-1)
        type_scores = outputs["type"][0, -1].log_softmax(dim=-1)
        valid_pairs = []
        for side in range(3):
            for note_type in range(3):
                if not allowed_side_type(side, note_type, left_region, right_region):
                    continue
                if remaining_side is not None and remaining_side[side] <= 0:
                    continue
                if remaining_type is not None and remaining_type[note_type] <= 0:
                    continue
                score = float(side_scores[side] + type_scores[note_type])
                score += args.planner_layout_weight * (
                    math.log(float(planner_side[0, coarse_index, side].clamp_min(1e-6)))
                    + math.log(float(planner_type[0, coarse_index, note_type].clamp_min(1e-6)))
                )
                if remaining_side is not None:
                    score += args.budget_weight * math.log(
                        remaining_side[side] / max(1, sum(remaining_side))
                    )
                if remaining_type is not None:
                    score += args.budget_weight * math.log(
                        remaining_type[note_type] / max(1, sum(remaining_type))
                    )
                valid_pairs.append((score, side, note_type))
        if not valid_pairs:
            stop_reason = "no_valid_layout"
            break
        _, predicted["side"], predicted["type"] = max(valid_pairs)
        if model.condition_geometry_on_current_layout:
            outputs.update(
                model.condition_geometry(
                    outputs["decoder_hidden"][:, -1:],
                    torch.tensor([[predicted["side"]]], device=device),
                    torch.tensor([[predicted["type"]]], device=device),
                )
            )
        predicted["position"], predicted["width"], continuous_position_index, _ = (
            select_position_and_width(
                outputs,
                field_classes,
                args.position_decode,
            )
        )
        if remaining_side is not None:
            remaining_side[predicted["side"]] -= 1
        if remaining_type is not None:
            remaining_type[predicted["type"]] -= 1
        local_time_ms = candidate_time_ms
        generated_per_coarse_bin[coarse_index] = (
            generated_per_coarse_bin.get(coarse_index, 0) + 1
        )
        duration_ms = 0
        if predicted["type"] == 1:
            duration_ms = (
                predicted["duration_coarse"] * dataset.coarse_bin_ms
                + predicted["duration_offset"] * dataset.fine_bin_ms
                + predicted["duration_residual"]
            )
        event = {
            "time_ms": window_start_ms + local_time_ms,
            "side": ("front", "left", "right")[predicted["side"]],
            "type": ("tap", "hold", "chain")[predicted["type"]],
            "position": (
                (continuous_position_index if continuous_position_index is not None else predicted["position"])
                + dataset.position_min_10
            )
            / 10,
            "width": (predicted["width"] + dataset.width_min_10) / 10,
        }
        if predicted["type"] == 1:
            event["duration_ms"] = duration_ms
        generated_events.append(event)
        budget_history.append(budget_state())
        for name in FIELD_NAMES:
            input_values[name].append(predicted[name])

    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "split": args.split,
        "song_id": row["song_id"],
        "cid": row["cid"],
        "music_title": row["music_title"],
        "reference_cid": (
            dataset.rows[reference_row_index]["cid"] if reference_row_index is not None else None
        ),
        "window_start_ms": window_start_ms,
        "window_ms": dataset.window_ms,
        "left_region": row["left_region"],
        "right_region": row["right_region"],
        "target_event_count": int(sample["sequence_event_count"]),
        "generated_event_count": len(generated_events),
        "planner_predicted_event_budget": predicted_event_budget,
        "planner_diagnostics": planner_diagnostics,
        "requested_event_count": args.target_event_count,
        "requested_side_counts": args.target_side_counts,
        "requested_type_counts": args.target_type_counts,
        "budget_time_slots": budget_time_slots,
        "stop_reason": stop_reason,
        "target_comparison": {
            f"tolerance_{tolerance_ms}ms": compare_events(
                generated_events, target_events, tolerance_ms
            )
            for tolerance_ms in (5, 10, 20, 50)
        },
        "events": generated_events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "events"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
