from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("outputs/training")


def load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def select(rows: list[dict[str, object]], checkpoint: str, mode: str) -> dict[str, object]:
    return next(
        row
        for row in rows
        if checkpoint in str(row["checkpoint"]) and row["reference_mode"] == mode
    )


def compact(row: dict[str, object]) -> dict[str, float]:
    keys = (
        "loss",
        "position_expectation_mae",
        "position_mae",
        "width_mae",
        "side_accuracy",
        "type_accuracy",
        "duration_coarse_accuracy",
    )
    return {key: float(row[key]) for key in keys}


def main() -> int:
    paired = {}
    for split in ("validation", "test"):
        rows = load(ROOT / f"phase7_v9_{split}_paired.json")
        assert isinstance(rows, list)
        paired[split] = {
            "v2": compact(select(rows, "sparse_decoder_v2", "never")),
            "v9_no_reference": compact(
                select(rows, "sparse_decoder_v9_optional_reference", "never")
            ),
            "v9_with_reference": compact(
                select(rows, "sparse_decoder_v9_optional_reference", "always")
            ),
        }
    with_reference = load(ROOT / "phase7_v9_lapis_with_reference.json")
    without_reference = load(ROOT / "phase7_v9_lapis_without_reference.json")
    assert isinstance(with_reference, dict) and isinstance(without_reference, dict)
    full_song = {
        "cid": with_reference["cid"],
        "reference_cid": with_reference["reference_cid"],
        "event_count": with_reference["generated_event_count"],
        "with_reference": with_reference["onset_comparison"]["tolerance_20ms"],
        "without_reference": without_reference["onset_comparison"]["tolerance_20ms"],
        "same_side_counts": with_reference["generated_side_counts"]
        == without_reference["generated_side_counts"],
        "same_type_counts": with_reference["generated_type_counts"]
        == without_reference["generated_type_counts"],
    }
    timing_default = load(ROOT / "phase7_lapis_timing_default_regression.json")
    timing_relaxed = load(ROOT / "phase7_lapis_timing_relax40.json")
    timing_decoder = load(ROOT / "phase7_lapis_timing_decoder_relax40.json")
    assert all(isinstance(item, dict) for item in (timing_default, timing_relaxed, timing_decoder))
    timing = {
        "default_f1_20ms": timing_default["onset_comparison"]["tolerance_20ms"]["f1"],
        "blended_relax40_f1_20ms": timing_relaxed["onset_comparison"]["tolerance_20ms"]["f1"],
        "decoder_relax40_f1_20ms": timing_decoder["onset_comparison"]["tolerance_20ms"]["f1"],
        "default_event_regression_exact": timing_default["events"] == without_reference["events"],
    }
    payload = {
        "checkpoint": "D:/Dyffusion/runs/sparse_decoder_v9_optional_reference/checkpoint_0001000.pt",
        "paired_teacher_forcing": paired,
        "full_song_lapis": full_song,
        "planner_anchor_relaxation": timing,
        "decision": (
            "The optional-reference infrastructure is valid, but local binned reference "
            "statistics added to decoder memory did not produce a meaningful paired gain. "
            "Keep v2 as primary; a future reference model should encode event sequences and "
            "use explicit cross-attention."
        ),
    }
    (ROOT / "phase7_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    test = paired["test"]
    lines = [
        "# Phase 7 optional same-song reference experiment",
        "",
        "v9 adds a 25-dimensional, absolute-millisecond sibling-chart summary to decoder memory. "
        "The planner remains audio-only, and 65% reference dropout preserves reference-free inference.",
        "",
        "## Paired sibling-capable test subset",
        "",
        "| Model | Reference | Loss | Position expectation MAE | Width MAE | Side acc. | Type acc. |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, reference in (
        ("v2", "no"),
        ("v9_no_reference", "no"),
        ("v9_with_reference", "yes"),
    ):
        row = test[label]
        lines.append(
            f"| {label} | {reference} | {row['loss']:.4f} | "
            f"{row['position_expectation_mae']:.4f} | {row['width_mae']:.4f} | "
            f"{row['side_accuracy']:.4f} | {row['type_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "v9 without reference improves several teacher-forcing metrics over v2, which is "
            "consistent with continued fine-tuning. Enabling the reference changes metrics only "
            "at noise scale and is directionally mixed.",
            "",
            "## Full-song free run",
            "",
            f"Lapis MEGA generated {full_song['event_count']} events with GIGA as sibling reference. "
            "With and without reference, timing F1, side/type counts, and width MAE were identical. "
            f"Position MAE changed from {full_song['without_reference']['position_mae']:.4f} to "
            f"{full_song['with_reference']['position_mae']:.4f}.",
            "",
            "## Planner anchor relaxation",
            "",
            f"The default 0 ms path is event-for-event regression exact. A blended +/-40 ms "
            f"search left 20 ms F1 unchanged at {timing['blended_relax40_f1_20ms']:.3f} but introduced "
            "one simultaneous overlap. A decoder-dominant upper-bound run collapsed 20 ms F1 to "
            f"{timing['decoder_relax40_f1_20ms']:.3f}. Inference-only relaxation is therefore kept "
            "disabled. A future correction model must be trained against noisy planner anchors.",
            "",
            "## Decision",
            "",
            "Do not promote v9 as a reference-conditioned model. Keep the data, dropout, CLI, and "
            "paired-evaluation infrastructure. If reference conditioning is revisited, preserve "
            "individual events with a sequence encoder and explicit cross-attention instead of "
            "compressing each 20 ms bin into one additive vector.",
            "",
        ]
    )
    (ROOT / "phase7_results.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
