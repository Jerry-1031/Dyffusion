from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from dyffusion.features import feature_path


SIDE_INDEX = {"front": 0, "left": 1, "right": 2}
TYPE_INDEX = {"tap": 0, "hold": 1, "chain": 2}
REGION_INDEX = {"PAD": 0, "MIXER": 1, "MULTI": 2}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_events(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def read_song_ids(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["song_id"] for row in csv.DictReader(handle)}


class RhythmWindowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        manifest_path: Path,
        split: str,
        window_beats: int = 8,
        ticks_per_beat: int = 48,
        max_events_per_tick: int = 7,
        planner_stride: int = 1,
        feature_root: Path | None = None,
        cached_only: bool = True,
        windows_per_chart: int = 1,
        seed: int = 20260717,
    ) -> None:
        rows = [row for row in read_manifest(manifest_path) if row["split"] == split]
        if feature_root is not None:
            rows = [
                {**row, "feature_path": str(feature_path(feature_root, row["source_audio_sha256"]))}
                for row in rows
            ]
        if cached_only:
            rows = [row for row in rows if Path(row["feature_path"]).exists()]
        if not rows:
            raise ValueError(f"No rows available for split={split!r}")
        self.rows = rows
        self.split = split
        if planner_stride < 1 or ticks_per_beat % planner_stride:
            raise ValueError("planner_stride must be a positive divisor of ticks_per_beat")
        self.fine_window_ticks = window_beats * ticks_per_beat
        self.window_ticks = self.fine_window_ticks // planner_stride
        self.ticks_per_beat = ticks_per_beat
        self.planner_stride = planner_stride
        self.max_events_per_tick = max_events_per_tick
        self.windows_per_chart = windows_per_chart
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows) * self.windows_per_chart

    def _rng(self, row: dict[str, str], replica: int) -> random.Random:
        if self.split == "train":
            return random.Random(random.getrandbits(64))
        digest = hashlib.sha256(f"{self.seed}:{row['cid']}:{replica}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index % len(self.rows)]
        replica = index // len(self.rows)
        rng = self._rng(row, replica)
        feature_payload = torch.load(row["feature_path"], map_location="cpu", weights_only=True)
        mel = feature_payload["log_mel"].float()
        mel = (mel - mel.mean(dim=1, keepdim=True)) / mel.std(dim=1, keepdim=True).clamp_min(1e-4)
        payload = read_events(Path(row["events_path"]))
        events = payload["events"]
        bpm = float(row["bpm"])
        offset = float(row["time_offset"])
        hop_seconds = float(feature_payload["hop_length"]) / float(feature_payload["sample_rate"])
        audio_seconds = mel.shape[1] * hop_seconds
        total_ticks = max(1, int(audio_seconds * bpm / 60.0 * self.ticks_per_beat))
        aligned_event_ticks = [
            round((float(event["time_raw"]) - offset) * 4 * self.ticks_per_beat)
            for event in events
        ]

        max_start_step = max(0, (total_ticks - self.fine_window_ticks) // self.planner_stride)
        if self.split == "train" and aligned_event_ticks and rng.random() < 0.75:
            anchor = rng.choice(aligned_event_ticks)
            candidate = max(0, anchor - rng.randrange(self.fine_window_ticks))
            start_step = min(max_start_step, candidate // self.planner_stride)
        else:
            start_step = rng.randrange(max_start_step + 1) if max_start_step else 0
        start_tick = start_step * self.planner_stride

        tick_positions = (
            start_tick
            + torch.arange(self.window_ticks, dtype=torch.float32) * self.planner_stride
            + (self.planner_stride - 1) / 2
        )
        seconds = tick_positions * 60.0 / (bpm * self.ticks_per_beat)
        mel_positions = seconds / hop_seconds
        lower = mel_positions.floor().long().clamp(0, mel.shape[1] - 1)
        upper = (lower + 1).clamp(0, mel.shape[1] - 1)
        weight = (mel_positions - lower.float()).unsqueeze(0)
        aligned_mel = (mel[:, lower] * (1.0 - weight) + mel[:, upper] * weight).transpose(0, 1)
        valid_mask = seconds <= audio_seconds
        fine_tick_positions = start_tick + torch.arange(self.fine_window_ticks, dtype=torch.float32)
        fine_valid_mask = fine_tick_positions * 60.0 / (bpm * self.ticks_per_beat) <= audio_seconds

        presence = torch.zeros(self.window_ticks, dtype=torch.float32)
        event_count = torch.zeros(self.window_ticks, dtype=torch.long)
        side_target = torch.zeros(self.window_ticks, 3, dtype=torch.float32)
        type_target = torch.zeros(self.window_ticks, 3, dtype=torch.float32)
        fine_offset_target = torch.zeros(
            self.window_ticks, self.planner_stride, dtype=torch.float32
        )
        for event, tick in zip(events, aligned_event_ticks):
            local_fine_tick = tick - start_tick
            if not 0 <= local_fine_tick < self.fine_window_ticks:
                continue
            local_tick, fine_offset = divmod(local_fine_tick, self.planner_stride)
            presence[local_tick] = 1.0
            event_count[local_tick] = min(self.max_events_per_tick, event_count[local_tick] + 1)
            side_target[local_tick, SIDE_INDEX[event["side"]]] = 1.0
            type_target[local_tick, TYPE_INDEX[event["type"]]] = 1.0
            fine_offset_target[local_tick, fine_offset] = 1.0

        return {
            "mel": aligned_mel,
            "valid_mask": valid_mask,
            "fine_valid_mask": fine_valid_mask,
            "presence": presence,
            "event_count": event_count,
            "side_target": side_target,
            "type_target": type_target,
            "fine_offset_target": fine_offset_target,
            "difficulty": torch.tensor(max(0, int(row["difficulty_class"]) - 1), dtype=torch.long),
            "ranked": torch.tensor(1 if row["is_ranked"].lower() == "true" else 0, dtype=torch.long),
            "left_region": torch.tensor(REGION_INDEX[row["left_region"]], dtype=torch.long),
            "right_region": torch.tensor(REGION_INDEX[row["right_region"]], dtype=torch.long),
        }


class AbsoluteTimeRhythmWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """Fixed-duration rhythm windows whose authoritative labels are integer milliseconds."""

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        window_ms: int = 8000,
        coarse_bin_ms: int = 20,
        fine_bin_ms: int = 5,
        max_events_per_bin: int = 15,
        feature_root: Path | None = None,
        cached_only: bool = True,
        windows_per_chart: int = 1,
        seed: int = 20260717,
        phase_harmonics: int = 4,
        use_base_phase: bool = False,
        variable_song_ids_path: Path | None = None,
    ) -> None:
        if window_ms <= 0 or coarse_bin_ms <= 0 or fine_bin_ms <= 0:
            raise ValueError("window_ms, coarse_bin_ms and fine_bin_ms must be positive")
        if window_ms % coarse_bin_ms or coarse_bin_ms % fine_bin_ms:
            raise ValueError("window_ms must divide into coarse bins and coarse bins into fine bins")
        if phase_harmonics < 1:
            raise ValueError("phase_harmonics must be positive")
        rows = [row for row in read_manifest(manifest_path) if row["split"] == split]
        if feature_root is not None:
            rows = [
                {**row, "feature_path": str(feature_path(feature_root, row["source_audio_sha256"]))}
                for row in rows
            ]
        if cached_only:
            rows = [row for row in rows if Path(row["feature_path"]).exists()]
        if not rows:
            raise ValueError(f"No rows available for split={split!r}")

        self.rows = rows
        self.split = split
        self.window_ms = window_ms
        self.coarse_bin_ms = coarse_bin_ms
        self.fine_bin_ms = fine_bin_ms
        self.window_bins = window_ms // coarse_bin_ms
        self.fine_bins_per_coarse = coarse_bin_ms // fine_bin_ms
        self.window_fine_bins = window_ms // fine_bin_ms
        self.max_events_per_bin = max_events_per_bin
        self.windows_per_chart = windows_per_chart
        self.seed = seed
        self.phase_harmonics = phase_harmonics
        self.phase_feature_dim = 4 * phase_harmonics + 1
        self.use_base_phase = use_base_phase
        self.variable_song_ids = (
            read_song_ids(variable_song_ids_path) if variable_song_ids_path is not None else set()
        )
        self.variable_candidate_by_row = [
            row["song_id"] in self.variable_song_ids for row in self.rows
        ]
        self.input_feature_dim: int | None = None
        self._cached_row_index: int | None = None
        self._cached_feature_payload: dict[str, Any] | None = None
        self._cached_events: list[dict[str, Any]] | None = None

    def __len__(self) -> int:
        return len(self.rows) * self.windows_per_chart

    def _rng(self, row: dict[str, str], replica: int) -> random.Random:
        if self.split == "train":
            return random.Random(random.getrandbits(64))
        digest = hashlib.sha256(f"{self.seed}:{row['cid']}:{replica}:ms".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def is_variable_index(self, index: int) -> bool:
        return self.variable_candidate_by_row[index % len(self.rows)]

    def _load_row_payload(
        self, row_index: int
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if self._cached_row_index != row_index:
            row = self.rows[row_index]
            feature_payload = torch.load(
                row["feature_path"], map_location="cpu", weights_only=True
            )
            mel = feature_payload["log_mel"].float()
            normalized_mel = (mel - mel.mean(dim=1, keepdim=True)) / mel.std(
                dim=1, keepdim=True
            ).clamp_min(1e-4)
            self._cached_feature_payload = {
                **feature_payload,
                "log_mel": normalized_mel,
            }
            self._cached_events = read_events(Path(row["events_path"]))["events"]
            self._cached_row_index = row_index
        assert self._cached_feature_payload is not None and self._cached_events is not None
        return self._cached_feature_payload, self._cached_events

    def _phase_features(
        self,
        row: dict[str, str],
        start_ms: int,
        variable_candidate: bool,
    ) -> torch.Tensor:
        features = torch.zeros(self.window_bins, self.phase_feature_dim, dtype=torch.float32)
        if not self.use_base_phase or variable_candidate:
            return features
        centers_ms = (
            start_ms
            + torch.arange(self.window_bins, dtype=torch.float64) * self.coarse_bin_ms
            + self.coarse_bin_ms / 2
        )
        m_time = centers_ms * float(row["bpm"]) / 240000.0 + float(row["time_offset"])
        bar_phase = torch.remainder(m_time, 1.0)
        beat_phase = torch.remainder(4.0 * m_time, 1.0)
        harmonics = torch.arange(1, self.phase_harmonics + 1, dtype=torch.float64)

        def encode(phase: torch.Tensor) -> torch.Tensor:
            angle = 2.0 * math.pi * phase.unsqueeze(1) * harmonics.unsqueeze(0)
            return torch.cat((torch.sin(angle), torch.cos(angle)), dim=1)

        encoded = torch.cat((encode(bar_phase), encode(beat_phase)), dim=1).float()
        features[:, :-1] = encoded
        features[:, -1] = 1.0
        return features

    def _build_window(
        self, index: int, forced_start_ms: int | None = None
    ) -> dict[str, torch.Tensor]:
        row_index = index % len(self.rows)
        row = self.rows[row_index]
        replica = index // len(self.rows)
        rng = self._rng(row, replica)
        feature_payload, events = self._load_row_payload(row_index)
        mel = feature_payload["log_mel"]

        hop_ms = float(feature_payload["hop_length"]) * 1000.0 / float(
            feature_payload["sample_rate"]
        )
        if not math.isclose(hop_ms, self.fine_bin_ms, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"Feature hop is {hop_ms:g} ms, expected fine_bin_ms={self.fine_bin_ms}"
            )
        audio_duration_ms = float(
            feature_payload.get("duration_seconds", row["audio_duration_seconds"])
        ) * 1000.0
        total_coarse_bins = max(1, math.ceil(audio_duration_ms / self.coarse_bin_ms))
        max_start_bin = max(0, total_coarse_bins - self.window_bins)
        event_bins = [int(event["time_ms"]) // self.coarse_bin_ms for event in events]
        if forced_start_ms is not None:
            if forced_start_ms < 0 or forced_start_ms % self.coarse_bin_ms:
                raise ValueError(
                    f"forced_start_ms must be a non-negative multiple of "
                    f"{self.coarse_bin_ms}"
                )
            start_bin = min(max_start_bin, forced_start_ms // self.coarse_bin_ms)
        elif self.split == "train" and event_bins and rng.random() < 0.75:
            anchor_bin = rng.choice(event_bins)
            minimum = max(0, anchor_bin - self.window_bins + 1)
            maximum = min(max_start_bin, anchor_bin)
            start_bin = rng.randint(minimum, maximum) if minimum <= maximum else 0
        else:
            start_bin = rng.randrange(max_start_bin + 1) if max_start_bin else 0
        start_ms = start_bin * self.coarse_bin_ms

        start_frame = start_ms // self.fine_bin_ms
        frame_indices = start_frame + torch.arange(self.window_fine_bins)
        frame_times_ms = frame_indices.to(torch.float64) * self.fine_bin_ms
        fine_valid_mask = (frame_times_ms < audio_duration_ms) & (frame_indices < mel.shape[1])
        safe_indices = frame_indices.clamp(0, mel.shape[1] - 1)
        fine_mel = mel[:, safe_indices].transpose(0, 1)
        fine_mel = fine_mel * fine_valid_mask.unsqueeze(1)
        aligned_mel = fine_mel.reshape(
            self.window_bins, self.fine_bins_per_coarse * mel.shape[0]
        )
        self.input_feature_dim = aligned_mel.shape[1]
        valid_mask = fine_valid_mask.reshape(self.window_bins, self.fine_bins_per_coarse).any(dim=1)

        presence = torch.zeros(self.window_bins, dtype=torch.float32)
        event_count = torch.zeros(self.window_bins, dtype=torch.long)
        side_target = torch.zeros(self.window_bins, 3, dtype=torch.float32)
        type_target = torch.zeros(self.window_bins, 3, dtype=torch.float32)
        fine_offset_target = torch.zeros(
            self.window_bins, self.fine_bins_per_coarse, dtype=torch.float32
        )
        fine_event_count = torch.zeros(
            self.window_bins, self.fine_bins_per_coarse, dtype=torch.long
        )
        fine_side_event_count = torch.zeros(
            self.window_bins, self.fine_bins_per_coarse, 3, dtype=torch.long
        )
        for event in events:
            local_ms = int(event["time_ms"]) - start_ms
            if not 0 <= local_ms < self.window_ms:
                continue
            local_bin, within_bin_ms = divmod(local_ms, self.coarse_bin_ms)
            fine_offset = min(
                self.fine_bins_per_coarse - 1, within_bin_ms // self.fine_bin_ms
            )
            presence[local_bin] = 1.0
            event_count[local_bin] = min(
                self.max_events_per_bin, event_count[local_bin] + 1
            )
            side_target[local_bin, SIDE_INDEX[event["side"]]] = 1.0
            type_target[local_bin, TYPE_INDEX[event["type"]]] = 1.0
            fine_offset_target[local_bin, fine_offset] = 1.0
            fine_event_count[local_bin, fine_offset] = min(
                self.max_events_per_bin, fine_event_count[local_bin, fine_offset] + 1
            )
            side_index = SIDE_INDEX[event["side"]]
            fine_side_event_count[local_bin, fine_offset, side_index] = min(
                self.max_events_per_bin,
                fine_side_event_count[local_bin, fine_offset, side_index] + 1,
            )

        variable_candidate = self.variable_candidate_by_row[row_index]
        return {
            "mel": aligned_mel,
            "rhythm_features": self._phase_features(row, start_ms, variable_candidate),
            "valid_mask": valid_mask,
            "fine_valid_mask": fine_valid_mask,
            "presence": presence,
            "event_count": event_count,
            "side_target": side_target,
            "type_target": type_target,
            "fine_offset_target": fine_offset_target,
            "fine_event_count": fine_event_count,
            "fine_side_event_count": fine_side_event_count,
            "difficulty": torch.tensor(max(0, int(row["difficulty_class"]) - 1), dtype=torch.long),
            "ranked": torch.tensor(1 if row["is_ranked"].lower() == "true" else 0, dtype=torch.long),
            "left_region": torch.tensor(REGION_INDEX[row["left_region"]], dtype=torch.long),
            "right_region": torch.tensor(REGION_INDEX[row["right_region"]], dtype=torch.long),
            "variable_candidate": torch.tensor(variable_candidate, dtype=torch.bool),
            "window_start_ms": torch.tensor(start_ms, dtype=torch.long),
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self._build_window(index)

    def get_window(self, row_index: int, start_ms: int) -> dict[str, torch.Tensor]:
        """Build a deterministic chart window at an aligned absolute start time."""
        if not 0 <= row_index < len(self.rows):
            raise IndexError(row_index)
        return self._build_window(row_index, forced_start_ms=start_ms)


class SparseEventWindowDataset(AbsoluteTimeRhythmWindowDataset):
    """Absolute-time windows with fixed-size teacher-forcing event sequences."""

    REFERENCE_FEATURE_DIM = 25

    def __init__(
        self,
        *args: Any,
        max_sequence_events: int = 512,
        max_duration_ms: int = 60000,
        position_min_10: int = -10,
        position_max_10: int = 60,
        width_min_10: int = 1,
        width_max_10: int = 80,
        side_width_scale: float = 1.0,
        include_reference_features: bool = False,
        reference_dropout_probability: float = 0.0,
        reference_mode: str = "auto",
        reference_required: bool = False,
        difficulty_overrides_path: Path | None = None,
        focus_required: bool = False,
        focus_difficulty_names: tuple[str, ...] = (),
        focus_min_level: int = 13,
        focus_max_level: int = 17,
        difficulty_feature_mode: str = "actual",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if max_sequence_events < 1 or max_duration_ms < 0:
            raise ValueError("max_sequence_events must be positive and max_duration_ms non-negative")
        self.max_sequence_events = max_sequence_events
        self.max_duration_ms = max_duration_ms
        self.position_min_10 = position_min_10
        self.position_max_10 = position_max_10
        self.width_min_10 = width_min_10
        self.width_max_10 = width_max_10
        if side_width_scale <= 0 or not math.isfinite(side_width_scale):
            raise ValueError("side_width_scale must be finite and positive")
        self.side_width_scale = side_width_scale
        if not 0.0 <= reference_dropout_probability <= 1.0:
            raise ValueError("reference_dropout_probability must be in [0, 1]")
        if reference_mode not in {"auto", "always", "never"}:
            raise ValueError("reference_mode must be auto, always or never")
        self.include_reference_features = include_reference_features
        self.reference_dropout_probability = reference_dropout_probability
        self.reference_mode = reference_mode
        self.difficulty_overrides = (
            json.loads(difficulty_overrides_path.read_text(encoding="utf-8"))
            if difficulty_overrides_path is not None and difficulty_overrides_path.exists()
            else {}
        )
        if difficulty_feature_mode not in {"actual", "integer_only", "none"}:
            raise ValueError("difficulty_feature_mode must be actual, integer_only or none")
        self.difficulty_feature_mode = difficulty_feature_mode
        if focus_required:
            keep = [
                row["difficulty_name"] in focus_difficulty_names
                and focus_min_level
                <= int(
                    self.difficulty_overrides.get(row["cid"], {}).get(
                        "difficulty_value", row.get("difficulty_value", "0") or 0
                    )
                )
                <= focus_max_level
                for row in self.rows
            ]
            self.rows = [row for row, selected in zip(self.rows, keep) if selected]
            self.variable_candidate_by_row = [
                value for value, selected in zip(self.variable_candidate_by_row, keep) if selected
            ]
            if not self.rows:
                raise ValueError(f"No focus rows available for split={self.split!r}")
        if reference_required:
            song_counts: dict[str, int] = {}
            for row in self.rows:
                song_counts[row["song_id"]] = song_counts.get(row["song_id"], 0) + 1
            keep = [song_counts[row["song_id"]] > 1 for row in self.rows]
            self.rows = [row for row, selected in zip(self.rows, keep) if selected]
            self.variable_candidate_by_row = [
                value for value, selected in zip(self.variable_candidate_by_row, keep) if selected
            ]
            if not self.rows:
                raise ValueError(f"No reference-capable rows available for split={self.split!r}")
        song_rows: dict[str, list[int]] = {}
        for row_index, row in enumerate(self.rows):
            song_rows.setdefault(row["song_id"], []).append(row_index)
        self.reference_siblings = [
            [candidate for candidate in song_rows[row["song_id"]] if candidate != row_index]
            for row_index, row in enumerate(self.rows)
        ]
        self.delta_coarse_classes = self.window_bins
        self.offset_classes = self.fine_bins_per_coarse
        self.residual_classes = self.fine_bin_ms
        self.position_classes = position_max_10 - position_min_10 + 1
        self.width_classes = width_max_10 - width_min_10 + 1
        self.duration_coarse_classes = max_duration_ms // self.coarse_bin_ms + 1

    def difficulty_value(self, row_index: int) -> int:
        row = self.rows[row_index]
        override = self.difficulty_overrides.get(row["cid"], {})
        return int(override.get("difficulty_value", row.get("difficulty_value", "0") or 0))

    def is_focus_index(
        self,
        index: int,
        difficulty_names: set[str],
        minimum_level: int,
        maximum_level: int,
    ) -> bool:
        row_index = index % len(self.rows)
        row = self.rows[row_index]
        return (
            row["difficulty_name"] in difficulty_names
            and minimum_level <= self.difficulty_value(row_index) <= maximum_level
        )

    def _difficulty_features(self, row_index: int) -> torch.Tensor:
        row = self.rows[row_index]
        integer_level = self.difficulty_value(row_index)
        signed_log_level = math.copysign(
            math.log1p(abs(integer_level)) / math.log1p(20), integer_level
        )
        regular_level = integer_level / 20 if -1 <= integer_level <= 20 else 0.0
        exact_level = float(row.get("r_value_training", "0") or 0)
        exact_available = row["is_ranked"].lower() == "true" and exact_level > 0
        features = torch.tensor(
            [
                signed_log_level,
                regular_level,
                exact_level / 20 if exact_available else 0.0,
                float(exact_available),
            ],
            dtype=torch.float32,
        )
        if self.difficulty_feature_mode == "integer_only":
            features[2:] = 0
        elif self.difficulty_feature_mode == "none":
            features.zero_()
        return features

    def _reference_features(
        self,
        target_row_index: int,
        reference_row_index: int,
        start_ms: int,
    ) -> torch.Tensor:
        target_row = self.rows[target_row_index]
        reference_row = self.rows[reference_row_index]
        features = torch.zeros(
            self.window_bins, self.REFERENCE_FEATURE_DIM, dtype=torch.float32
        )
        counts = torch.zeros(self.window_bins)
        game_counts = torch.zeros(self.window_bins)
        side_counts = torch.zeros(self.window_bins, 3)
        type_counts = torch.zeros(self.window_bins, 3)
        center_sums = torch.zeros(self.window_bins, 3)
        width_sums = torch.zeros(self.window_bins, 3)
        hold_duration_sums = torch.zeros(self.window_bins)
        hold_counts = torch.zeros(self.window_bins)
        events = read_events(Path(reference_row["events_path"]))["events"]
        for event in events:
            local_ms = int(event["time_ms"]) - start_ms
            if not 0 <= local_ms < self.window_ms:
                continue
            bin_index = local_ms // self.coarse_bin_ms
            side = SIDE_INDEX[event["side"]]
            note_type = TYPE_INDEX[event["type"]]
            width = float(event["width"])
            counts[bin_index] += 1
            game_counts[bin_index] += 2 if note_type == 1 else 1
            side_counts[bin_index, side] += 1
            type_counts[bin_index, note_type] += 1
            center_sums[bin_index, side] += float(event["position"]) + width / 2
            width_sums[bin_index, side] += width
            if note_type == 1:
                hold_duration_sums[bin_index] += min(
                    self.max_duration_ms, int(event.get("duration_ms", 0))
                )
                hold_counts[bin_index] += 1

        denominator = counts.clamp_min(1).unsqueeze(1)
        side_denominator = side_counts.clamp_min(1)
        features[:, 0] = counts.gt(0)
        features[:, 1] = torch.log1p(counts) / math.log1p(self.max_events_per_bin)
        features[:, 2] = torch.log1p(game_counts) / math.log1p(
            2 * self.max_events_per_bin
        )
        features[:, 3:6] = side_counts / denominator
        features[:, 6:9] = type_counts / denominator
        features[:, 9:12] = ((center_sums / side_denominator) + 1.0).clamp(0, 8) / 8
        features[:, 12:15] = (width_sums / side_denominator).clamp(0, 8) / 8
        mean_hold_duration = hold_duration_sums / hold_counts.clamp_min(1)
        features[:, 15] = torch.log1p(mean_hold_duration) / math.log1p(
            max(1, self.max_duration_ms)
        )
        reference_difficulty = max(0, int(reference_row["difficulty_class"]) - 1)
        target_difficulty = max(0, int(target_row["difficulty_class"]) - 1)
        features[:, 16] = reference_difficulty / 5
        features[:, 17] = (target_difficulty - reference_difficulty) / 5
        features[:, 18] = 1.0 if reference_row["is_ranked"].lower() == "true" else 0.0
        features[:, 19 + REGION_INDEX[reference_row["left_region"]]] = 1.0
        features[:, 22 + REGION_INDEX[reference_row["right_region"]]] = 1.0
        return features

    def _select_reference(
        self,
        row_index: int,
        rng: random.Random,
        reference_row_index: int | None,
        force_reference: bool | None,
    ) -> tuple[int | None, bool]:
        siblings = self.reference_siblings[row_index]
        available = bool(siblings)
        if reference_row_index is not None:
            if reference_row_index not in siblings:
                raise ValueError("explicit reference must be a sibling chart in the same split")
            return reference_row_index, True
        if not self.include_reference_features or not available:
            return None, available
        use_reference = force_reference
        if use_reference is None:
            if self.reference_mode == "never":
                use_reference = False
            elif self.reference_mode == "always" or self.split != "train":
                use_reference = True
            else:
                use_reference = rng.random() >= self.reference_dropout_probability
        return (rng.choice(siblings) if use_reference else None), available

    def _encode_event(
        self, event: dict[str, Any], previous_time_ms: int
    ) -> tuple[list[int], int, int]:
        time_ms = int(event["time_ms"])
        delta_ms = time_ms - previous_time_ms
        delta_coarse, within_coarse = divmod(delta_ms, self.coarse_bin_ms)
        delta_offset, delta_residual = divmod(within_coarse, self.fine_bin_ms)
        raw_position_10 = round(float(event["position"]) * 10)
        width_scale = self.side_width_scale if event["side"] != "front" else 1.0
        raw_width_10 = round(float(event["width"]) * 10 / width_scale)
        position_10 = min(self.position_max_10, max(self.position_min_10, raw_position_10))
        width_10 = min(self.width_max_10, max(self.width_min_10, raw_width_10))
        geometry_clamped = int(position_10 != raw_position_10 or width_10 != raw_width_10)
        duration_ms = int(event.get("duration_ms", 0)) if event["type"] == "hold" else 0
        clipped_duration_ms = min(self.max_duration_ms, duration_ms)
        duration_clamped = int(clipped_duration_ms != duration_ms)
        duration_coarse, duration_within_coarse = divmod(
            clipped_duration_ms, self.coarse_bin_ms
        )
        duration_offset, duration_residual = divmod(
            duration_within_coarse, self.fine_bin_ms
        )
        fields = [
            delta_coarse,
            delta_offset,
            delta_residual,
            SIDE_INDEX[event["side"]],
            TYPE_INDEX[event["type"]],
            position_10 - self.position_min_10,
            width_10 - self.width_min_10,
            duration_coarse,
            duration_offset,
            duration_residual,
        ]
        return fields, geometry_clamped, duration_clamped

    def _build_sparse_window(
        self,
        index: int,
        forced_start_ms: int | None = None,
        reference_row_index: int | None = None,
        force_reference: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        sample = super()._build_window(index, forced_start_ms)
        row_index = index % len(self.rows)
        row = self.rows[row_index]
        replica = index // len(self.rows)
        rng = self._rng(row, replica)
        start_ms = int(sample["window_start_ms"])
        end_ms = start_ms + self.window_ms
        _, all_events = self._load_row_payload(index % len(self.rows))
        events = [
            event for event in all_events if start_ms <= int(event["time_ms"]) < end_ms
        ]
        events.sort(
            key=lambda event: (
                int(event["time_ms"]),
                SIDE_INDEX[event["side"]],
                float(event["position"]),
                float(event["width"]),
                TYPE_INDEX[event["type"]],
            )
        )
        truncated = len(events) > self.max_sequence_events
        events = events[: self.max_sequence_events]
        onset_side_counts: dict[int, list[int]] = {}
        for event in events:
            time_ms = int(event["time_ms"])
            counts = onset_side_counts.setdefault(time_ms, [0, 0, 0])
            counts[SIDE_INDEX[event["side"]]] += 1
        sequence_length = self.max_sequence_events + 1
        field_classes = (
            self.delta_coarse_classes,
            self.offset_classes,
            self.residual_classes,
            3,
            3,
            self.position_classes,
            self.width_classes,
            self.duration_coarse_classes,
            self.offset_classes,
            self.residual_classes,
        )
        inputs = [torch.full((sequence_length,), classes, dtype=torch.long) for classes in field_classes]
        targets = [torch.zeros(sequence_length, dtype=torch.long) for _ in field_classes]
        action_target = torch.full((sequence_length,), -100, dtype=torch.long)
        decoder_valid_mask = torch.zeros(sequence_length, dtype=torch.bool)
        event_target_mask = torch.zeros(sequence_length, dtype=torch.bool)
        hold_target_mask = torch.zeros(sequence_length, dtype=torch.bool)
        onset_start_mask = torch.zeros(sequence_length, dtype=torch.bool)
        onset_layout_target = torch.zeros(sequence_length, dtype=torch.long)
        budget_features = torch.zeros(sequence_length, 8, dtype=torch.float32)
        geometry_clamped_count = 0
        duration_clamped_count = 0
        previous_time_ms = start_ms
        total_events = len(events)
        total_game_notes = sum(2 if event["type"] == "hold" else 1 for event in events)
        remaining_sides = [
            sum(event["side"] == side for event in events)
            for side in ("front", "left", "right")
        ]
        remaining_types = [
            sum(event["type"] == note_type for event in events)
            for note_type in ("tap", "hold", "chain")
        ]
        remaining_events = total_events
        remaining_game_notes = total_game_notes
        for position, event in enumerate(events):
            event_denominator = max(1, total_events)
            budget_features[position] = torch.tensor(
                [
                    remaining_events / event_denominator,
                    remaining_game_notes / max(1, total_game_notes),
                    *(value / event_denominator for value in remaining_sides),
                    *(value / event_denominator for value in remaining_types),
                ],
                dtype=torch.float32,
            )
            fields, geometry_clamped, duration_clamped = self._encode_event(
                event, previous_time_ms
            )
            previous_time_ms = int(event["time_ms"])
            geometry_clamped_count += geometry_clamped
            duration_clamped_count += duration_clamped
            for field_index, value in enumerate(fields):
                targets[field_index][position] = value
                if position + 1 < sequence_length:
                    inputs[field_index][position + 1] = value
            action_target[position] = 0
            decoder_valid_mask[position] = True
            event_target_mask[position] = True
            hold_target_mask[position] = event["type"] == "hold"
            event_time_ms = int(event["time_ms"])
            if position == 0 or event_time_ms != int(events[position - 1]["time_ms"]):
                onset_start_mask[position] = True
                front, left, right = (
                    min(3, value) for value in onset_side_counts[event_time_ms]
                )
                onset_layout_target[position] = front + 4 * left + 16 * right
            remaining_events -= 1
            remaining_game_notes -= 2 if event["type"] == "hold" else 1
            remaining_sides[SIDE_INDEX[event["side"]]] -= 1
            remaining_types[TYPE_INDEX[event["type"]]] -= 1
        if not truncated:
            eos_position = len(events)
            action_target[eos_position] = 1
            decoder_valid_mask[eos_position] = True

        names = (
            "delta_coarse",
            "offset",
            "residual",
            "side",
            "type",
            "position",
            "width",
            "duration_coarse",
            "duration_offset",
            "duration_residual",
        )
        for name, input_tensor, target_tensor in zip(names, inputs, targets):
            sample[f"decoder_input_{name}"] = input_tensor
            sample[f"decoder_target_{name}"] = target_tensor
        sample.update(
            {
                "decoder_action_target": action_target,
                "decoder_valid_mask": decoder_valid_mask,
                "event_target_mask": event_target_mask,
                "hold_target_mask": hold_target_mask,
                "onset_start_mask": onset_start_mask,
                "onset_layout_target": onset_layout_target,
                "sequence_truncated": torch.tensor(truncated, dtype=torch.bool),
                "sequence_event_count": torch.tensor(len(events), dtype=torch.long),
                "geometry_clamped_count": torch.tensor(geometry_clamped_count, dtype=torch.long),
                "duration_clamped_count": torch.tensor(duration_clamped_count, dtype=torch.long),
                "decoder_budget_features": budget_features,
            }
        )
        selected_reference, reference_available = self._select_reference(
            row_index, rng, reference_row_index, force_reference
        )
        reference_features = torch.zeros(
            self.window_bins, self.REFERENCE_FEATURE_DIM, dtype=torch.float32
        )
        if selected_reference is not None:
            reference_features = self._reference_features(
                row_index, selected_reference, start_ms
            )
        sample.update(
            {
                "reference_features": reference_features,
                "reference_available": torch.tensor(reference_available, dtype=torch.bool),
                "reference_used": torch.tensor(selected_reference is not None, dtype=torch.bool),
                "difficulty_value": torch.tensor(
                    self.difficulty_value(row_index), dtype=torch.long
                ),
                "difficulty_features": self._difficulty_features(row_index),
            }
        )
        return sample

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self._build_sparse_window(index)

    def get_window(
        self,
        row_index: int,
        start_ms: int,
        reference_row_index: int | None = None,
        force_reference: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        if not 0 <= row_index < len(self.rows):
            raise IndexError(row_index)
        return self._build_sparse_window(
            row_index,
            forced_start_ms=start_ms,
            reference_row_index=reference_row_index,
            force_reference=force_reference,
        )


def build_rhythm_dataset(
    data_config: Mapping[str, Any],
    split: str,
    cached_only: bool,
    windows_per_chart: int,
    seed: int,
) -> RhythmWindowDataset | AbsoluteTimeRhythmWindowDataset:
    common = {
        "manifest_path": Path(data_config["manifest"]),
        "split": split,
        "feature_root": Path(data_config["feature_root"]),
        "cached_only": cached_only,
        "windows_per_chart": windows_per_chart,
        "seed": seed,
    }
    if data_config.get("time_axis", "beat_tick") == "absolute_ms":
        variable_path = data_config.get("variable_song_ids")
        return AbsoluteTimeRhythmWindowDataset(
            window_ms=int(data_config["window_ms"]),
            coarse_bin_ms=int(data_config["coarse_bin_ms"]),
            fine_bin_ms=int(data_config["fine_bin_ms"]),
            max_events_per_bin=int(data_config["max_events_per_bin"]),
            phase_harmonics=int(data_config.get("phase_harmonics", 4)),
            use_base_phase=bool(data_config.get("use_base_phase", False)),
            variable_song_ids_path=Path(variable_path) if variable_path else None,
            **common,
        )
    return RhythmWindowDataset(
        window_beats=int(data_config["window_beats"]),
        ticks_per_beat=int(data_config["ticks_per_beat"]),
        max_events_per_tick=int(data_config["max_events_per_tick"]),
        planner_stride=int(data_config.get("planner_stride", 1)),
        **common,
    )
