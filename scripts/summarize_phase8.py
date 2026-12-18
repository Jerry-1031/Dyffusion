from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("outputs/training")
QUALITY = Path("outputs/quality")


def load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def first(path: Path, checkpoint_name: str | None = None) -> dict[str, object]:
    payload = load(path)
    rows = payload if isinstance(payload, list) else [payload]
    if checkpoint_name is None:
        return rows[0]
    return next(row for row in rows if checkpoint_name in str(row["checkpoint"]))


def compact(row: dict[str, object]) -> dict[str, float]:
    keys = (
        "loss",
        "eos_f1",
        "delta_coarse_accuracy",
        "side_accuracy",
        "type_accuracy",
        "position_expectation_mae",
        "width_mae",
        "duration_coarse_accuracy",
    )
    return {key: float(row[key]) for key in keys}


def main() -> int:
    models = {
        "v2": {
            "all": compact(first(ROOT / "phase8_v10_test_all.json", "sparse_decoder_v2")),
            "focus": compact(first(ROOT / "phase8_v10_test_focus.json", "sparse_decoder_v2")),
        },
        "v10": {
            "all": compact(first(ROOT / "phase8_v10_test_all.json", "sparse_decoder_v10")),
            "focus": compact(first(ROOT / "phase8_v10_test_focus.json", "sparse_decoder_v10")),
        },
        "v11": {
            "all": compact(first(ROOT / "phase8_v11_test_all_actual.json")),
            "focus": compact(first(ROOT / "phase8_v11_test_focus_actual.json")),
        },
        "v12": {
            "all": compact(first(ROOT / "phase8_v12_test_all_actual.json")),
            "focus": compact(first(ROOT / "phase8_v12_test_focus_actual.json")),
        },
    }
    ablations = {
        "v12_actual": compact(first(ROOT / "phase8_v12_test_focus_actual.json")),
        "v12_no_level": compact(first(ROOT / "phase8_v12_test_focus_no_level.json")),
        "v12_no_direct_metadata": compact(first(ROOT / "phase8_v12_test_focus_no_metadata.json")),
    }
    listening = load(QUALITY / "listening_set.json")
    style_profiles = load(QUALITY / "selected_style_profiles.json")
    payload = {
        "current_controlled_checkpoint": "D:/Dyffusion/runs/sparse_decoder_v12_direct_controls/checkpoint_0000500.pt",
        "test_metrics": models,
        "control_ablations": ablations,
        "listening_set": {
            key: listening[key]
            for key in (
                "count",
                "evaluation_ranked_count",
                "evaluation_unranked_count",
                "metadata_group_mismatch_count",
                "variable_candidate_count",
            )
        },
        "selected_style_top_differences": style_profiles["group_differences"][:15],
        "decision": (
            "Promote v12 as the current controllable decoder because it accepts every required "
            "generation condition and improves broad/focus automatic metrics. Keep v2 as the "
            "human style baseline until blind reviews are collected."
        ),
    }
    (ROOT / "phase8_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Phase 8 difficulty controls and selected-map style calibration",
        "",
        "## Controlled decoder results",
        "",
        "| Model | Subset | Loss | EOS F1 | Side acc. | Type acc. | Position exp. MAE | Width MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, subsets in models.items():
        for subset, row in subsets.items():
            lines.append(
                f"| {model} | {subset} | {row['loss']:.4f} | {row['eos_f1']:.4f} | "
                f"{row['side_accuracy']:.4f} | {row['type_accuracy']:.4f} | "
                f"{row['position_expectation_mae']:.4f} | {row['width_mae']:.4f} |"
            )
    lines.extend(
        [
            "",
            "v10 injects integer and optional Ranked exact level through decoder memory. v11 moves "
            "the level condition to decoder token inputs. v12 additionally injects Ranked/class/left "
            "Region/right Region directly while retaining hard Region legality.",
            "",
            "On the focus test subset, disabling v12 level features changes EOS F1 from "
            f"{ablations['v12_actual']['eos_f1']:.4f} to {ablations['v12_no_level']['eos_f1']:.4f}. "
            "Disabling the new direct metadata embeddings has little effect because the same metadata "
            "already enters planner memory and Region is enforced by hard decoding.",
            "",
            "## Selected style set",
            "",
            f"The usable set contains {listening['count']} charts: "
            f"{listening['evaluation_ranked_count']} Ranked-style and "
            f"{listening['evaluation_unranked_count']} Unranked-style. Annihilator is excluded because "
            "its source XML is empty. 风屿 uses the user-confirmed integer level 18 override. Training "
            "metadata remains unchanged for style-group exceptions.",
            "",
            "A pre-adjustment v2/v11 blind pack was generated and then deleted after visual review "
            "confirmed severe deterministic geometry collapse. It must not be used for style judgments.",
            "",
            "## Decision",
            "",
            "Use v12 as the current controllable checkpoint. Its required inputs are audio, "
            "Ranked/Unranked, difficulty class, integer level, left Region and right Region; Ranked "
            "exact level is optional and carries an explicit availability mask. Keep v2 as the "
            "blind style baseline until reviews are returned.",
            "",
        ]
    )
    (ROOT / "phase8_results.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
