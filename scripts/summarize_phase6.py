from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Phase 6 geometry experiments.")
    parser.add_argument("--runs", type=Path, default=Path(r"D:\Dyffusion\runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/training"))
    return parser.parse_args()


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def tolerance20(payload: dict[str, object]) -> dict[str, float]:
    return payload["onset_comparison"]["tolerance_20ms"]


def main() -> int:
    args = parse_args()
    v2_root = args.runs / "sparse_decoder_v2"
    v7_root = args.runs / "sparse_decoder_v7_hierarchical_position"
    v8_root = args.runs / "sparse_decoder_v8_layout_conditioned_geometry"
    benchmark_files = {
        "first_death": (
            v2_root / "full_song_first_death_reference_budget_current.json",
            v8_root / "full_song_first_death_reference_budget.json",
        ),
        "confession": (
            v2_root / "full_song_confession_reference_budget.json",
            v8_root / "full_song_confession_reference_budget.json",
        ),
        "scarlet": (
            v2_root / "full_song_scarlet_reference_budget.json",
            v8_root / "full_song_scarlet_reference_budget.json",
        ),
        "urania_variable": (
            v2_root / "full_song_urania_variable_reference_budget.json",
            v8_root / "full_song_urania_variable_reference_budget.json",
        ),
    }
    comparisons = []
    for slug, (v2_path, v8_path) in benchmark_files.items():
        v2 = load(v2_path)
        v8 = load(v8_path)
        v2_metrics = tolerance20(v2)
        v8_metrics = tolerance20(v8)
        comparisons.append(
            {
                "slug": slug,
                "title": v2["music_title"],
                "variable_candidate": slug.endswith("_variable"),
                "f1_20ms": v8_metrics["f1"],
                "v2_position_mae": v2_metrics["position_mae"],
                "v8_position_mae": v8_metrics["position_mae"],
                "position_delta_v8_minus_v2": (
                    v8_metrics["position_mae"] - v2_metrics["position_mae"]
                ),
                "v2_width_mae": v2_metrics["width_mae"],
                "v8_width_mae": v8_metrics["width_mae"],
            }
        )
    v7_test = load(v7_root / "test_metrics.json")[0]
    v8_test = load(v8_root / "test_metrics.json")[0]
    v2_test = load(v2_root / "test_metrics_v2.json")[0]
    v7_first = tolerance20(load(v7_root / "full_song_first_death_reference_budget.json"))
    candidates_high = load(v2_root / "full_song_first_death_candidates8_t07.json")
    candidates_low = load(v2_root / "full_song_first_death_candidates8_t025.json")

    def candidate_summary(payload: dict[str, object]) -> dict[str, object]:
        reports = payload["candidate_reports"]
        return {
            "temperature": payload["geometry_temperature"],
            "selected_position_mae": tolerance20(payload)["position_mae"],
            "oracle_position_mae": min(
                report["comparison_20ms"]["position_mae"] for report in reports
            ),
            "selected_index": payload["selected_candidate_index"],
        }

    result = {
        "primary_decoder": str((v2_root / "checkpoint_0001000.pt").resolve()),
        "v7_hierarchical_position": {
            "checkpoint": str((v7_root / "checkpoint_0001000.pt").resolve()),
            "test_expectation_mae": v7_test["position_expectation_mae"],
            "test_hierarchical_mae": v7_test["position_hierarchical_mae"],
            "first_death_position_mae": v7_first["position_mae"],
            "decision": "negative; do not promote",
        },
        "v8_layout_conditioned_geometry": {
            "checkpoint": str((v8_root / "checkpoint_0001000.pt").resolve()),
            "test_v2_position_expectation_mae": v2_test["position_expectation_mae"],
            "test_v8_position_expectation_mae": v8_test["position_expectation_mae"],
            "test_v2_width_mae": v2_test["width_mae"],
            "test_v8_width_mae": v8_test["width_mae"],
            "full_song_v2_position_mae_mean": statistics.mean(
                row["v2_position_mae"] for row in comparisons
            ),
            "full_song_v8_position_mae_mean": statistics.mean(
                row["v8_position_mae"] for row in comparisons
            ),
            "decision": "marginal positive ablation; keep v2 as primary",
        },
        "full_song_comparisons": comparisons,
        "candidate_sampling": {
            "temperature_0_7": candidate_summary(candidates_high),
            "temperature_0_25": candidate_summary(candidates_low),
            "deterministic_v2_first_death_position_mae": tolerance20(
                load(v2_root / "full_song_first_death_reference_budget_current.json")
            )["position_mae"],
            "decision": "negative; direct categorical geometry sampling has no useful oracle gain",
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "phase6_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rows = "\n".join(
        "| {title} | {f1_20ms:.3f} | {v2_position_mae:.3f} | {v8_position_mae:.3f} | {position_delta_v8_minus_v2:+.3f} |".format(
            **row
        )
        for row in comparisons
    )
    markdown = f"""# Phase 6 geometry experiments

Primary decoder remains `D:\\Dyffusion\\runs\\sparse_decoder_v2\\checkpoint_0001000.pt`.

## v7 coarse + residual position

The warm-start hierarchical head did not improve geometry. Held-out test hierarchical position MAE was `{v7_test['position_hierarchical_mae']:.3f}` versus the original categorical expectation `{v7_test['position_expectation_mae']:.3f}`. Controlled `first death` full-song position MAE was `{v7_first['position_mae']:.3f}` versus v2 `1.039`. v7 is a negative experiment and is not promoted.

## v8 current-layout-conditioned geometry

v8 factors geometry after the current side/type decision. It conditions position and width on the Region- and budget-constrained side/type selected for that event. The new embeddings are zero-initialized and the run warm-starts from v2.

Held-out test position expectation MAE changed from `{v2_test['position_expectation_mae']:.3f}` to `{v8_test['position_expectation_mae']:.3f}`. Width MAE improved from `{v2_test['width_mae']:.3f}` to `{v8_test['width_mae']:.3f}`.

| Test chart | +/-20 ms F1 | v2 position MAE | v8 position MAE | v8 - v2 |
|---|---:|---:|---:|---:|
{rows}

Four-chart mean position MAE changed from `{result['v8_layout_conditioned_geometry']['full_song_v2_position_mae_mean']:.3f}` to `{result['v8_layout_conditioned_geometry']['full_song_v8_position_mae_mean']:.3f}`. This is directionally positive but too small and inconsistent to replace v2.

## Multi-candidate sampling

`generate_full_song.py` now supports deterministic multi-candidate geometry sampling while preserving exact count/layout budgets and Region legality. Default one-candidate inference is event-for-event identical to the previous v2 path.

For `first death`, eight candidates at temperature 0.7 had oracle position MAE `{candidate_summary(candidates_high)['oracle_position_mae']:.3f}`; temperature 0.25 had oracle `{candidate_summary(candidates_low)['oracle_position_mae']:.3f}`. Both are worse than deterministic expectation `{result['candidate_sampling']['deterministic_v2_first_death_position_mae']:.3f}`. Direct categorical sampling is therefore not a useful candidate strategy yet; retain the infrastructure for a future learned geometry proposal or critic.

## Decision

- Keep v2 as the primary full-song decoder.
- Archive v7 as negative.
- Retain v8 as a marginal, architecturally sound ablation; do not promote without broader or human-playability gains.
- Do not enable geometry sampling by default.
- Next geometry work should use a learned proposal/critic or reference-chart conditioning, not another scalar regressor or naive categorical sampling.
"""
    (args.output_dir / "phase6_results.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
