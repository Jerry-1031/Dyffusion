from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dyffusion.rhythm_model import RhythmPlanner, parameter_count
from dyffusion.sparse_model import SparseEventGenerator
from train_sparse import evaluate, make_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate sparse decoder checkpoints.")
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--windows-per-chart", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--reference-mode", choices=("auto", "always", "never"), default="auto"
    )
    parser.add_argument(
        "--paired-reference",
        action="store_true",
        help="Evaluate sibling-capable charts twice with and without reference input.",
    )
    parser.add_argument("--focus-only", action="store_true")
    parser.add_argument(
        "--difficulty-feature-mode",
        choices=("actual", "integer_only", "none"),
        default="actual",
    )
    parser.add_argument(
        "--metadata-feature-mode", choices=("actual", "none"), default="actual"
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_model(
    checkpoint: dict[str, object], device: torch.device
) -> SparseEventGenerator:
    config = checkpoint["config"]
    planner_checkpoint = torch.load(
        Path(config["audio_encoder_checkpoint"]), map_location="cpu", weights_only=True
    )
    planner_data_config = planner_checkpoint["config"]["dataset"]
    planner_input_dim = int(planner_data_config["n_mels"]) * (
        int(planner_data_config["coarse_bin_ms"])
        // int(planner_data_config["fine_bin_ms"])
    )
    audio_encoder = RhythmPlanner(
        n_mels=planner_input_dim, **planner_checkpoint["config"]["model"]
    )
    audio_encoder.load_state_dict(planner_checkpoint["model"])
    model = SparseEventGenerator(
        audio_encoder=audio_encoder,
        field_classes=checkpoint["field_classes"],
        max_sequence_length=int(config["dataset"]["max_sequence_events"]) + 1,
        **config["model"],
    )
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for checkpoint_path in args.checkpoints:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        model = load_model(checkpoint, device)
        if args.metadata_feature_mode == "none" and model.condition_metadata_on_decoder_inputs:
            with torch.no_grad():
                for embedding in (
                    model.decoder_difficulty_embedding,
                    model.decoder_ranked_embedding,
                    model.decoder_left_region_embedding,
                    model.decoder_right_region_embedding,
                ):
                    assert embedding is not None
                    embedding.weight.zero_()
        action_weight = torch.tensor(
            [1.0, float(config["training"]["eos_class_weight"])], device=device
        )
        field_weights = {
            "side": torch.tensor(
                config["training"].get("side_class_weight", [1.0, 1.0, 1.0]),
                device=device,
            ),
            "type": torch.tensor(
                config["training"].get("type_class_weight", [1.0, 1.0, 1.0]),
                device=device,
            ),
        }
        timing_multiplicity_classes = int(
            config["model"].get("timing_multiplicity_classes", 0)
        )
        if timing_multiplicity_classes > 0:
            field_weights["fine_count"] = torch.tensor(
                config["training"].get(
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
                config["training"].get(
                    "fine_side_count_class_weight",
                    [0.02] + [1.0] * (timing_side_multiplicity_classes - 1),
                ),
                device=device,
            )
        modes = ("never", "always") if args.paired_reference else (args.reference_mode,)
        for reference_mode in modes:
            dataset = make_dataset(
                config["dataset"],
                args.split,
                args.windows_per_chart,
                int(config["training"]["seed"]),
                reference_mode=reference_mode,
                reference_required=args.paired_reference,
                focus_required=args.focus_only,
                difficulty_feature_mode=args.difficulty_feature_mode,
            )
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            metrics = evaluate(
                model,
                loader,
                device,
                action_weight,
                field_weights,
                float(config["training"].get("position_ordinal_weight", 0.0)),
                float(config["training"].get("position_continuous_weight", 0.0)),
                float(config["training"].get("position_hierarchical_weight", 0.0)),
                float(config["training"].get("timing_multiplicity_weight", 0.0)),
                float(config["training"].get("timing_side_multiplicity_weight", 0.0)),
                max_batches=len(loader),
            )
            result = {
                "checkpoint": str(checkpoint_path.resolve()),
                "step": int(checkpoint["step"]),
                "split": args.split,
                "reference_mode": reference_mode,
                "reference_only_subset": args.paired_reference,
                "focus_only_subset": args.focus_only,
                "difficulty_feature_mode": args.difficulty_feature_mode,
                "metadata_feature_mode": args.metadata_feature_mode,
                "charts": len(dataset.rows),
                "windows_per_chart": args.windows_per_chart,
                "model_parameters": parameter_count(model),
                **metrics,
            }
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
