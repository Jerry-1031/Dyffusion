from __future__ import annotations

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import torch

from dyffusion.rhythm_data import AbsoluteTimeRhythmWindowDataset, SparseEventWindowDataset
from dyffusion.rhythm_model import RhythmPlanner
from dyffusion.sparse_model import (
    SparseEventGenerator,
    decode_position_indices,
)
from dyffusion.sparse_decode import (
    allocate_fine_indices,
    allocate_side_multiplicities,
    geometry_interaction_position_penalty,
    geometry_interaction_training_losses,
    interval_overlap_fraction,
    output_width,
    sample_positive_multiplicity,
    select_candidate_slots,
    select_onset_layout,
    smoothed_budget_log_prior,
)


def geometry_training_case(
    note_types: list[int],
    times_ms: list[int],
    positions: list[int],
    sides: list[int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    sequence_length = len(note_types)
    sides = sides or [0] * sequence_length
    deltas = [times_ms[0], *(right - left for left, right in zip(times_ms, times_ms[1:]))]
    logits = torch.full((1, sequence_length, 31), -12.0)
    logits[0, :, 10] = 12.0
    outputs = {"position": logits.requires_grad_()}
    batch = {
        "event_target_mask": torch.ones(1, sequence_length, dtype=torch.bool),
        "decoder_target_delta_coarse": torch.tensor(
            [[delta // 20 for delta in deltas]], dtype=torch.long
        ),
        "decoder_target_offset": torch.tensor(
            [[(delta % 20) // 5 for delta in deltas]], dtype=torch.long
        ),
        "decoder_target_residual": torch.tensor(
            [[delta % 5 for delta in deltas]], dtype=torch.long
        ),
        "decoder_target_side": torch.tensor([sides], dtype=torch.long),
        "decoder_target_type": torch.tensor([note_types], dtype=torch.long),
        "decoder_target_position": torch.tensor([positions], dtype=torch.long),
        "decoder_target_width": torch.zeros(1, sequence_length, dtype=torch.long),
    }
    return outputs, batch


class AbsoluteTimeRhythmWindowDatasetTest(unittest.TestCase):
    def test_chord_slots_reuse_strong_fine_peaks(self) -> None:
        scores = torch.tensor([0.9, 0.8, 0.1, 0.05])
        self.assertEqual(allocate_fine_indices(scores, 3, 0.0), [0, 1, 2])
        self.assertEqual(allocate_fine_indices(scores, 3, 0.5), [0, 1, 0])
        self.assertEqual(allocate_fine_indices(scores, 3, 0.95), [0, 0, 0])

    def test_side_width_uses_visual_scale_and_clamps(self) -> None:
        self.assertEqual(output_width(9, 1, 80, 0, 2.0), 1.0)
        self.assertEqual(output_width(9, 1, 80, 2, 2.0), 2.0)
        self.assertEqual(output_width(79, 1, 80, 1, 2.0), 8.0)

    def test_grouped_slot_selection_preserves_learned_chords(self) -> None:
        slots = [(0.9, 100, 0), (0.9, 100, 1), (0.8, 200, 0), (0.7, 300, 0)]
        selected = select_candidate_slots(slots, 3, preserve_time_groups=True)
        self.assertEqual([slot[1] for slot in selected], [100, 100, 200])

    def test_side_multiplicity_uses_joint_exact_composition(self) -> None:
        same_side = torch.tensor(
            [[0.05, 0.15, 0.8], [0.9, 0.09, 0.01], [0.9, 0.09, 0.01]]
        )
        cross_side = torch.tensor(
            [[0.05, 0.9, 0.05], [0.05, 0.9, 0.05], [0.9, 0.09, 0.01]]
        )
        self.assertEqual(allocate_side_multiplicities(same_side, 2), [0, 0])
        self.assertEqual(allocate_side_multiplicities(cross_side, 2), [0, 1])
        sampled = sample_positive_multiplicity(
            torch.tensor([0.9, 0.01, 0.01, 0.01, 0.01, 0.05]),
            1.0,
            torch.Generator().manual_seed(7),
        )
        self.assertGreaterEqual(sampled, 1)
        self.assertLessEqual(sampled, 5)

    def test_onset_layout_is_exact_and_caps_mixer_multiplicity(self) -> None:
        logits = torch.full((64,), -10.0)
        logits[10] = 5.0  # front=2, left=2, right=0
        logits[6] = 4.0   # front=2, left=1, right=0
        self.assertEqual(select_onset_layout(logits, 4, 0, 0), [0, 0, 1, 1])
        self.assertEqual(select_onset_layout(logits, 3, 1, 0), [0, 0, 1])

    def test_soft_budget_prior_is_finite_at_zero(self) -> None:
        exhausted = smoothed_budget_log_prior(0, 10)
        available = smoothed_budget_log_prior(2, 10)
        self.assertTrue(torch.isfinite(torch.tensor(exhausted)))
        self.assertLess(exhausted, available)

    def test_xml_left_boundary_overlap_fraction(self) -> None:
        positions = torch.tensor([0.0, 0.5, 1.0, 1.5])
        overlap = interval_overlap_fraction(positions, 1.0, 1.0, 1.0)
        self.assertTrue(torch.allclose(overlap, torch.tensor([0.0, 0.5, 1.0, 0.5])))

    def test_geometry_interaction_penalizes_mixed_overlap_and_chain_sandwich(self) -> None:
        events = [
            {"time_ms": 0, "side": "front", "type": "chain", "position": 1.0, "width": 1.0},
            {"time_ms": 100, "side": "front", "type": "tap", "position": 1.0, "width": 1.0},
        ]
        penalty = geometry_interaction_position_penalty(
            events,
            200,
            "front",
            "chain",
            1.0,
            31,
            0,
            0.1,
            0.1,
            0.1,
            0.2,
            500,
            1000,
            torch.device("cpu"),
        )
        self.assertLess(float(penalty[10]), float(penalty[30]))

    def test_geometry_interaction_penalizes_tap_hold_repeats_but_not_chain_repeats(self) -> None:
        common = dict(
            candidate_width=1.0,
            position_classes=31,
            position_min_10=0,
            simultaneous_overlap_weight=0.0,
            mixed_type_overlap_weight=0.0,
            tap_hold_repeat_overlap_weight=0.5,
            chain_sandwich_weight=0.0,
            tap_hold_repeat_lookback_ms=500,
            chain_sandwich_lookback_ms=1000,
            device=torch.device("cpu"),
        )
        tap_events = [
            {"time_ms": 0, "side": "front", "type": "tap", "position": 1.0, "width": 1.0}
        ]
        tap_penalty = geometry_interaction_position_penalty(
            tap_events, 200, "front", "tap", **common
        )
        self.assertLess(float(tap_penalty[10]), 0.0)

        hold_events = [
            {"time_ms": 0, "side": "front", "type": "hold", "position": 1.0, "width": 1.0}
        ]
        hold_penalty = geometry_interaction_position_penalty(
            hold_events, 200, "front", "hold", **common
        )
        self.assertLess(float(hold_penalty[10]), 0.0)

        simultaneous_tap_penalty = geometry_interaction_position_penalty(
            tap_events, 0, "front", "tap", **common
        )
        self.assertEqual(float(simultaneous_tap_penalty.abs().max()), 0.0)

        chain_events = [
            {"time_ms": 0, "side": "front", "type": "chain", "position": 1.0, "width": 1.0}
        ]
        chain_penalty = geometry_interaction_position_penalty(
            chain_events, 200, "front", "chain", **common
        )
        self.assertEqual(float(chain_penalty.abs().max()), 0.0)

    def test_geometry_training_loss_excludes_chain_repeat(self) -> None:
        tap_outputs, tap_batch = geometry_training_case(
            [0, 0], [0, 200], [0, 20]
        )
        tap_losses = geometry_interaction_training_losses(tap_outputs, tap_batch)
        self.assertGreater(float(tap_losses["tap_hold_repeat_nonoverlap"]), 0.99)

        hold_outputs, hold_batch = geometry_training_case(
            [1, 1], [0, 200], [0, 20]
        )
        hold_losses = geometry_interaction_training_losses(hold_outputs, hold_batch)
        self.assertGreater(float(hold_losses["tap_hold_repeat_nonoverlap"]), 0.99)

        chain_outputs, chain_batch = geometry_training_case(
            [2, 2], [0, 200], [0, 20]
        )
        chain_losses = geometry_interaction_training_losses(chain_outputs, chain_batch)
        self.assertEqual(float(chain_losses["tap_hold_repeat_nonoverlap"]), 0.0)

    def test_geometry_training_loss_tracks_mixed_chords_and_chain_sandwiches(self) -> None:
        chord_outputs, chord_batch = geometry_training_case(
            [0, 1], [0, 0], [0, 20]
        )
        chord_losses = geometry_interaction_training_losses(chord_outputs, chord_batch)
        self.assertGreater(float(chord_losses["simultaneous_nonoverlap"]), 0.99)
        self.assertGreater(float(chord_losses["mixed_type_nonoverlap"]), 0.99)

        sandwich_outputs, sandwich_batch = geometry_training_case(
            [2, 0, 2], [0, 100, 200], [0, 20, 20]
        )
        sandwich_losses = geometry_interaction_training_losses(
            sandwich_outputs, sandwich_batch
        )
        self.assertGreater(float(sandwich_losses["chain_sandwich_nonoverlap"]), 0.99)

    def test_onset_layout_tracks_cumulative_side_schedule(self) -> None:
        logits = torch.full((64,), -10.0)
        logits[1] = 5.0   # front=1, left=0, right=0
        logits[4] = 4.5   # front=0, left=1, right=0
        selected = select_onset_layout(
            logits,
            1,
            0,
            0,
            initial_side_counts=[2, 2, 0],
            remaining_side_counts=[1, 2, 0],
            consumed_events=1,
            budget_weight=1.0,
        )
        self.assertEqual(selected, [1])

    def test_audio_layout_merges_mirrored_lateral_choices(self) -> None:
        logits = torch.full((64,), -10.0)
        logits[4] = 5.0    # left=1
        logits[16] = 4.0   # right=1
        selected = select_onset_layout(
            logits,
            1,
            1,
            1,
            merge_lateral_symmetry=True,
            generated_side_counts=[10, 4, 1],
        )
        self.assertEqual(selected, [2])

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.feature_path = self.root / "feature.pt"
        torch.save(
            {
                "log_mel": torch.arange(16, dtype=torch.float32).reshape(2, 8),
                "sample_rate": 1000,
                "hop_length": 5,
                "duration_seconds": 0.04,
            },
            self.feature_path,
        )
        events = [
            {"time_ms": 0, "side": "front", "type": "tap", "position": 0.0, "width": 1.0},
            {"time_ms": 0, "side": "left", "type": "chain", "position": 1.0, "width": 1.0},
            {
                "time_ms": 5,
                "side": "front",
                "type": "hold",
                "position": 2.0,
                "width": 1.5,
                "duration_ms": 17,
            },
            {"time_ms": 19, "side": "right", "type": "tap", "position": 3.0, "width": 1.0},
            {"time_ms": 20, "side": "front", "type": "tap", "position": 4.0, "width": 1.0},
            {"time_ms": 39, "side": "front", "type": "tap", "position": 5.0, "width": 1.0},
            {"time_ms": 40, "side": "front", "type": "tap", "position": 0.0, "width": 1.0},
        ]
        self.event_path = self.root / "events.json.gz"
        with gzip.open(self.event_path, "wt", encoding="utf-8") as handle:
            json.dump({"events": events}, handle)
        self.manifest_path = self.root / "manifest.csv"
        columns = [
            "song_id",
            "cid",
            "split",
            "feature_path",
            "events_path",
            "source_audio_sha256",
            "audio_duration_seconds",
            "bpm",
            "time_offset",
            "difficulty_class",
            "is_ranked",
            "left_region",
            "right_region",
        ]
        rows = [
            {
                "song_id": "variable-song",
                "cid": "variable-chart",
                "split": "validation",
                "feature_path": str(self.feature_path),
                "events_path": str(self.event_path),
                "source_audio_sha256": "a" * 64,
                "audio_duration_seconds": "0.04",
                "bpm": "165",
                "time_offset": "-0.125",
                "difficulty_class": "2",
                "is_ranked": "true",
                "left_region": "MIXER",
                "right_region": "PAD",
            },
            {
                "song_id": "stable-song",
                "cid": "stable-chart",
                "split": "validation",
                "feature_path": str(self.feature_path),
                "events_path": str(self.event_path),
                "source_audio_sha256": "b" * 64,
                "audio_duration_seconds": "0.04",
                "bpm": "165",
                "time_offset": "-0.125",
                "difficulty_class": "2",
                "is_ranked": "true",
                "left_region": "MIXER",
                "right_region": "PAD",
            },
            {
                "song_id": "stable-song",
                "cid": "stable-reference-chart",
                "split": "validation",
                "feature_path": str(self.feature_path),
                "events_path": str(self.event_path),
                "source_audio_sha256": "b" * 64,
                "audio_duration_seconds": "0.04",
                "bpm": "165",
                "time_offset": "-0.125",
                "difficulty_class": "4",
                "is_ranked": "false",
                "left_region": "MULTI",
                "right_region": "MIXER",
            },
        ]
        with self.manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        self.variable_path = self.root / "variable.csv"
        self.variable_path.write_text("song_id\nvariable-song\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def dataset(self, use_base_phase: bool) -> AbsoluteTimeRhythmWindowDataset:
        return AbsoluteTimeRhythmWindowDataset(
            manifest_path=self.manifest_path,
            split="validation",
            window_ms=40,
            coarse_bin_ms=20,
            fine_bin_ms=5,
            max_events_per_bin=15,
            windows_per_chart=1,
            phase_harmonics=2,
            use_base_phase=use_base_phase,
            variable_song_ids_path=self.variable_path,
        )

    def test_bins_offsets_counts_and_exclusive_window_end(self) -> None:
        sample = self.dataset(use_base_phase=False)[0]
        self.assertEqual(tuple(sample["mel"].shape), (2, 8))
        self.assertEqual(sample["presence"].tolist(), [1.0, 1.0])
        self.assertEqual(sample["event_count"].tolist(), [4, 2])
        self.assertEqual(sample["fine_offset_target"].tolist(), [[1, 1, 0, 1], [1, 0, 0, 1]])
        self.assertEqual(sample["fine_event_count"].tolist(), [[2, 1, 0, 1], [1, 0, 0, 1]])
        self.assertEqual(
            sample["fine_side_event_count"].tolist(),
            [
                [[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 1]],
                [[1, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]],
            ],
        )
        self.assertEqual(sample["fine_valid_mask"].tolist(), [True] * 8)
        self.assertEqual(int(sample["window_start_ms"]), 0)

    def test_forced_window_is_aligned_and_deterministic(self) -> None:
        dataset = self.dataset(use_base_phase=True)
        sample = dataset.get_window(1, 0)
        self.assertEqual(int(sample["window_start_ms"]), 0)
        self.assertTrue(torch.equal(sample["mel"], dataset.get_window(1, 0)["mel"]))
        with self.assertRaises(ValueError):
            dataset.get_window(1, 1)

    def test_candidate_mask_propagates_by_song_and_stable_phase_is_present(self) -> None:
        dataset = self.dataset(use_base_phase=True)
        candidate = dataset[0]
        stable = dataset[1]
        self.assertTrue(bool(candidate["variable_candidate"]))
        self.assertTrue(torch.equal(candidate["rhythm_features"], torch.zeros_like(candidate["rhythm_features"])))
        self.assertFalse(bool(stable["variable_candidate"]))
        self.assertTrue(torch.equal(stable["rhythm_features"][:, -1], torch.ones(2)))
        self.assertGreater(float(stable["rhythm_features"][:, :-1].abs().sum()), 0.0)

    def test_ms_only_keeps_identical_model_shape_with_zero_rhythm_features(self) -> None:
        dataset = self.dataset(use_base_phase=False)
        self.assertEqual(dataset.phase_feature_dim, 9)
        self.assertTrue(torch.equal(dataset[1]["rhythm_features"], torch.zeros(2, 9)))

    def sparse_dataset(
        self, include_reference_features: bool = False, side_width_scale: float = 1.0
    ) -> SparseEventWindowDataset:
        return SparseEventWindowDataset(
            manifest_path=self.manifest_path,
            split="validation",
            window_ms=40,
            coarse_bin_ms=20,
            fine_bin_ms=5,
            max_events_per_bin=15,
            windows_per_chart=1,
            phase_harmonics=2,
            use_base_phase=True,
            variable_song_ids_path=self.variable_path,
            max_sequence_events=10,
            max_duration_ms=100,
            include_reference_features=include_reference_features,
            side_width_scale=side_width_scale,
        )

    def test_sparse_sequence_has_shifted_inputs_exact_deltas_and_eos(self) -> None:
        dataset = self.sparse_dataset()
        sample = dataset[1]
        self.assertEqual(int(sample["sequence_event_count"]), 6)
        self.assertFalse(bool(sample["sequence_truncated"]))
        self.assertEqual(sample["decoder_action_target"][:7].tolist(), [0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(sample["decoder_target_delta_coarse"][:6].tolist(), [0, 0, 0, 0, 0, 0])
        self.assertEqual(sample["decoder_target_offset"][:6].tolist(), [0, 0, 1, 2, 0, 3])
        self.assertEqual(sample["decoder_target_residual"][:6].tolist(), [0, 0, 0, 4, 1, 4])
        self.assertEqual(
            int(sample["decoder_input_delta_coarse"][0]), dataset.delta_coarse_classes
        )
        self.assertEqual(
            int(sample["decoder_input_offset"][3]),
            int(sample["decoder_target_offset"][2]),
        )
        hold_position = 2
        self.assertTrue(bool(sample["hold_target_mask"][hold_position]))
        self.assertEqual(int(sample["decoder_target_duration_offset"][hold_position]), 3)
        self.assertEqual(int(sample["decoder_target_duration_residual"][hold_position]), 2)
        self.assertEqual(tuple(sample["decoder_budget_features"].shape), (11, 8))
        self.assertAlmostEqual(float(sample["decoder_budget_features"][0, 0]), 1.0)
        self.assertAlmostEqual(float(sample["decoder_budget_features"][0, 1]), 1.0)
        self.assertEqual(sample["decoder_budget_features"][6].tolist(), [0.0] * 8)
        self.assertEqual(
            sample["onset_start_mask"][:6].tolist(),
            [True, False, True, True, True, True],
        )
        self.assertEqual(
            sample["onset_layout_target"][:6].tolist(), [5, 0, 1, 16, 1, 1]
        )

    def test_sparse_side_width_is_visual_normalized(self) -> None:
        dataset = self.sparse_dataset(side_width_scale=2.0)
        sample = dataset[1]
        self.assertEqual(int(sample["decoder_target_width"][0]), 9)
        self.assertEqual(int(sample["decoder_target_width"][1]), 4)

    def test_sparse_model_forward_shapes(self) -> None:
        dataset = self.sparse_dataset(include_reference_features=True)
        sample = {key: value.unsqueeze(0) for key, value in dataset[1].items()}
        planner = RhythmPlanner(
            n_mels=8,
            d_model=16,
            num_heads=4,
            ffn_dim=32,
            num_layers=1,
            conv_kernel_size=3,
            count_classes=16,
            fine_offset_classes=4,
            rhythm_feature_dim=9,
        )
        field_classes = {
            "delta_coarse": dataset.delta_coarse_classes,
            "offset": dataset.offset_classes,
            "residual": dataset.residual_classes,
            "side": 3,
            "type": 3,
            "position": dataset.position_classes,
            "width": dataset.width_classes,
            "duration_coarse": dataset.duration_coarse_classes,
            "duration_offset": dataset.offset_classes,
            "duration_residual": dataset.residual_classes,
        }
        model = SparseEventGenerator(
            planner,
            field_classes,
            max_sequence_length=11,
            d_model=16,
            num_heads=4,
            ffn_dim=32,
            num_layers=1,
            budget_feature_dim=8,
            continuous_position=True,
            position_coarse_bin_size=5,
            condition_geometry_on_current_layout=True,
            reference_feature_dim=dataset.REFERENCE_FEATURE_DIM,
            difficulty_feature_dim=4,
            condition_layout_on_current_timing=True,
            timing_multiplicity_classes=16,
            timing_side_multiplicity_classes=16,
            onset_layout_classes=64,
            positive_multiplicity_classes=5,
        )
        output = model(sample)
        self.assertEqual(tuple(output["action"].shape), (1, 11, 2))
        self.assertEqual(
            tuple(output["duration_coarse"].shape),
            (1, 11, dataset.duration_coarse_classes),
        )
        self.assertEqual(tuple(output["position_continuous"].shape), (1, 11))
        self.assertEqual(tuple(output["position_coarse"].shape), (1, 11, 15))
        self.assertEqual(tuple(output["position_residual"].shape), (1, 11, 5))
        self.assertEqual(tuple(output["decoder_hidden"].shape), (1, 11, 16))
        self.assertEqual(tuple(output["fine_count"].shape), (1, 2, 4, 16))
        self.assertEqual(tuple(output["fine_side_count"].shape), (1, 2, 4, 3, 16))
        self.assertEqual(tuple(output["onset_layout"].shape), (1, 11, 64))
        self.assertEqual(tuple(output["positive_fine_count"].shape), (1, 2, 4, 5))
        self.assertEqual(tuple(decode_position_indices(output, 71, 5).shape), (1, 11))
        self.assertEqual(tuple(sample["difficulty_features"].shape), (1, 4))

    def test_reference_features_are_sibling_aligned_and_optional(self) -> None:
        dataset = self.sparse_dataset(include_reference_features=True)
        with_reference = dataset.get_window(1, 0, reference_row_index=2)
        without_reference = dataset.get_window(1, 0, force_reference=False)
        self.assertTrue(bool(with_reference["reference_available"]))
        self.assertTrue(bool(with_reference["reference_used"]))
        self.assertEqual(
            tuple(with_reference["reference_features"].shape),
            (2, dataset.REFERENCE_FEATURE_DIM),
        )
        self.assertGreater(float(with_reference["reference_features"].abs().sum()), 0.0)
        self.assertFalse(bool(without_reference["reference_used"]))
        self.assertTrue(
            torch.equal(
                without_reference["reference_features"],
                torch.zeros_like(without_reference["reference_features"]),
            )
        )
        self.assertFalse(bool(dataset.get_window(0, 0)["reference_available"]))


if __name__ == "__main__":
    unittest.main()
