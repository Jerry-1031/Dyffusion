from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Phase 3 training artifacts.")
    parser.add_argument("--runs", type=Path, default=Path(r"D:\Dyffusion\runs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/training"))
    return parser.parse_args()


def load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    ab_validation = load(args.runs / "rhythm_absolute_ms_ab_validation.json")
    planner_test = load(args.runs / "rhythm_absolute_ms_b" / "test_metrics.json")[0]
    sparse_v2_validation = load(
        args.runs / "sparse_decoder_v2" / "validation_metrics_v2.json"
    )[0]
    sparse_v2_test = load(args.runs / "sparse_decoder_v2" / "test_metrics_v2.json")[0]
    sparse_v3_validation = load(
        args.runs / "sparse_decoder_v3" / "validation_metrics_v2.json"
    )[0]
    sparse_v3_test = load(args.runs / "sparse_decoder_v3" / "test_metrics_v2.json")[0]
    valanga = load(args.runs / "sparse_decoder_v2" / "generation_validation_0_metrics.json")
    jacky = load(
        args.runs / "sparse_decoder_v2" / "generation_validation_jacky_budgeted_v3.json"
    )

    planner_rows = []
    for result in ab_validation:
        run = "A_ms_only" if "_ms_a" in result["checkpoint"] else "B_base_clock"
        planner_rows.append(
            {
                "run": run,
                "step": result["step"],
                "average_precision": result["average_precision"],
                "strict_f1": result["strict_f1"],
                "tolerance_5ms_f1": result["tolerance_5ms_f1"],
                "tolerance_10ms_f1": result["tolerance_10ms_f1"],
                "tolerance_20ms_f1": result["tolerance_20ms_f1"],
                "stable_average_precision": result["stable_average_precision"],
                "variable_average_precision": result["variable_average_precision"],
                "variable_strict_f1": result["variable_strict_f1"],
                "variable_tolerance_20ms_f1": result["variable_tolerance_20ms_f1"],
            }
        )
    summary = {
        "planner_validation": planner_rows,
        "selected_planner": {
            "checkpoint": str(
                args.runs / "rhythm_absolute_ms_b" / "checkpoint_0002000.pt"
            ),
            "test_average_precision": planner_test["average_precision"],
            "test_strict_f1": planner_test["strict_f1"],
            "test_tolerance_5ms_f1": planner_test["tolerance_5ms_f1"],
            "test_tolerance_10ms_f1": planner_test["tolerance_10ms_f1"],
            "test_tolerance_20ms_f1": planner_test["tolerance_20ms_f1"],
            "test_stable_average_precision": planner_test["stable_average_precision"],
            "test_variable_average_precision": planner_test["variable_average_precision"],
            "test_variable_strict_f1": planner_test["variable_strict_f1"],
            "test_variable_tolerance_20ms_f1": planner_test["variable_tolerance_20ms_f1"],
        },
        "sparse_decoder": {
            "selected_checkpoint": str(
                args.runs / "sparse_decoder_v2" / "checkpoint_0001000.pt"
            ),
            "v2_validation": {
                key: sparse_v2_validation[key]
                for key in (
                    "loss",
                    "eos_f1",
                    "delta_coarse_accuracy",
                    "offset_accuracy",
                    "residual_accuracy",
                    "side_accuracy",
                    "type_accuracy",
                    "position_accuracy",
                    "position_mae",
                    "position_expectation_mae",
                    "width_accuracy",
                    "width_mae",
                    "duration_coarse_accuracy",
                )
            },
            "v2_test": {
                key: sparse_v2_test[key]
                for key in (
                    "loss",
                    "eos_f1",
                    "delta_coarse_accuracy",
                    "offset_accuracy",
                    "residual_accuracy",
                    "side_accuracy",
                    "type_accuracy",
                    "position_accuracy",
                    "position_mae",
                    "position_expectation_mae",
                    "width_accuracy",
                    "width_mae",
                    "duration_coarse_accuracy",
                )
            },
            "v3_ordinal_validation_position_expectation_mae": sparse_v3_validation[
                "position_expectation_mae"
            ],
            "v3_ordinal_test_position_expectation_mae": sparse_v3_test[
                "position_expectation_mae"
            ],
        },
        "free_running_examples": {
            "valanga_natural": {
                "target_events": valanga["target_event_count"],
                "generated_events": valanga["generated_event_count"],
                "stop_reason": valanga["stop_reason"],
                "tolerance_20ms": valanga["target_comparison"]["tolerance_20ms"],
            },
            "jacky_budgeted": {
                "target_events": jacky["target_event_count"],
                "generated_events": jacky["generated_event_count"],
                "stop_reason": jacky["stop_reason"],
                "requested_side_counts": jacky["requested_side_counts"],
                "requested_type_counts": jacky["requested_type_counts"],
                "tolerance_20ms": jacky["target_comparison"]["tolerance_20ms"],
            },
        },
        "decisions": [
            "Select planner B step 2000; stable base-clock phase is strongly beneficial.",
            "Do not run tempo-sidecar experiment C now; the masked variable subset did not regress.",
            "Select sparse decoder v2 step 1000 as the current baseline.",
            "Keep v3 ordinal position as a marginal experiment, not the main checkpoint.",
            "Planner-guided time selection and explicit count/side/type budgets are required for robust free-running decoding.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "phase3_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    planner_b = next(
        row for row in planner_rows if row["run"] == "B_base_clock" and row["step"] == 2000
    )
    planner_a = next(
        row for row in planner_rows if row["run"] == "A_ms_only" and row["step"] == 2000
    )
    valanga_metrics = summary["free_running_examples"]["valanga_natural"]["tolerance_20ms"]
    jacky_metrics = summary["free_running_examples"]["jacky_budgeted"]["tolerance_20ms"]
    markdown = f"""# Phase 3 absolute-time planner and sparse decoder

Generated by `scripts/summarize_phase3.py` from frozen run artifacts.

## Planner A/B

| Run | Step | AP | strict F1 | +/-5 ms | +/-10 ms | +/-20 ms | variable strict | variable +/-20 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A ms-only | 2000 | {planner_a['average_precision']:.4f} | {planner_a['strict_f1']:.4f} | {planner_a['tolerance_5ms_f1']:.4f} | {planner_a['tolerance_10ms_f1']:.4f} | {planner_a['tolerance_20ms_f1']:.4f} | {planner_a['variable_strict_f1']:.4f} | {planner_a['variable_tolerance_20ms_f1']:.4f} |
| B stable base clock | 2000 | {planner_b['average_precision']:.4f} | {planner_b['strict_f1']:.4f} | {planner_b['tolerance_5ms_f1']:.4f} | {planner_b['tolerance_10ms_f1']:.4f} | {planner_b['tolerance_20ms_f1']:.4f} | {planner_b['variable_strict_f1']:.4f} | {planner_b['variable_tolerance_20ms_f1']:.4f} |

Selected planner: `D:\\Dyffusion\\runs\\rhythm_absolute_ms_b\\checkpoint_0002000.pt`.
Held-out test AP/strict/+/-20 ms F1: {planner_test['average_precision']:.4f} / {planner_test['strict_f1']:.4f} / {planner_test['tolerance_20ms_f1']:.4f}.

## Sparse decoder

Selected baseline: `D:\\Dyffusion\\runs\\sparse_decoder_v2\\checkpoint_0001000.pt`.

| Split | loss | EOS F1 | delta | offset | residual | side | type | position exact | position expectation MAE | width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | {sparse_v2_validation['loss']:.3f} | {sparse_v2_validation['eos_f1']:.3f} | {sparse_v2_validation['delta_coarse_accuracy']:.3f} | {sparse_v2_validation['offset_accuracy']:.3f} | {sparse_v2_validation['residual_accuracy']:.3f} | {sparse_v2_validation['side_accuracy']:.3f} | {sparse_v2_validation['type_accuracy']:.3f} | {sparse_v2_validation['position_accuracy']:.3f} | {sparse_v2_validation['position_expectation_mae']:.3f} | {sparse_v2_validation['width_accuracy']:.3f} |
| test | {sparse_v2_test['loss']:.3f} | {sparse_v2_test['eos_f1']:.3f} | {sparse_v2_test['delta_coarse_accuracy']:.3f} | {sparse_v2_test['offset_accuracy']:.3f} | {sparse_v2_test['residual_accuracy']:.3f} | {sparse_v2_test['side_accuracy']:.3f} | {sparse_v2_test['type_accuracy']:.3f} | {sparse_v2_test['position_accuracy']:.3f} | {sparse_v2_test['position_expectation_mae']:.3f} | {sparse_v2_test['width_accuracy']:.3f} |

The v3 ordinal auxiliary loss only changes test expectation position MAE from {sparse_v2_test['position_expectation_mae']:.3f} to {sparse_v3_test['position_expectation_mae']:.3f}; it is not selected as the main checkpoint.

## Free-running diagnostics

- Valanga 2017, natural generation: {valanga['generated_event_count']} generated vs {valanga['target_event_count']} target; +/-20 ms F1 {valanga_metrics['f1']:.3f}, side/type accuracy {valanga_metrics['side_accuracy']:.3f}/{valanga_metrics['type_accuracy']:.3f}.
- JACKY [Remix], explicit budgets: {jacky['generated_event_count']} generated vs {jacky['target_event_count']} target; +/-20 ms F1 {jacky_metrics['f1']:.3f}, side/type accuracy {jacky_metrics['side_accuracy']:.3f}/{jacky_metrics['type_accuracy']:.3f}.

Natural greedy decoding without planner guidance collapsed into dense front taps. The current decoder therefore requires planner-guided time candidates; exact count/side/type requests use remaining-budget masks and globally selected planner time slots.
"""
    (args.output / "phase3_results.md").write_text(markdown, encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
