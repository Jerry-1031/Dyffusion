from __future__ import annotations

import math

import torch
from torch import nn

from dyffusion.rhythm_model import RhythmPlanner


FIELD_NAMES = (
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


class SparseEventGenerator(nn.Module):
    def __init__(
        self,
        audio_encoder: RhythmPlanner,
        field_classes: dict[str, int],
        max_sequence_length: int = 513,
        d_model: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        num_layers: int = 6,
        dropout: float = 0.1,
        freeze_audio_encoder: bool = True,
        input_corruption_probability: float = 0.0,
        budget_feature_dim: int = 0,
        continuous_position: bool = False,
        position_coarse_bin_size: int = 0,
        condition_geometry_on_current_layout: bool = False,
        reference_feature_dim: int = 0,
        difficulty_feature_dim: int = 0,
        condition_difficulty_on_decoder_inputs: bool = False,
        condition_metadata_on_decoder_inputs: bool = False,
        condition_layout_on_current_timing: bool = False,
        timing_multiplicity_classes: int = 0,
        timing_side_multiplicity_classes: int = 0,
        onset_layout_classes: int = 0,
        audio_onset_layout_classes: int = 0,
        positive_multiplicity_classes: int = 0,
        planner_side_pos_weight: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
        planner_type_pos_weight: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
        planner_logit_correction_strength: float = 0.5,
    ) -> None:
        super().__init__()
        self.audio_encoder = audio_encoder
        self.field_classes = field_classes
        self.max_sequence_length = max_sequence_length
        self.freeze_audio_encoder = freeze_audio_encoder
        self.input_corruption_probability = input_corruption_probability
        self.budget_feature_dim = budget_feature_dim
        self.continuous_position = continuous_position
        self.position_coarse_bin_size = position_coarse_bin_size
        self.condition_geometry_on_current_layout = condition_geometry_on_current_layout
        self.reference_feature_dim = reference_feature_dim
        self.difficulty_feature_dim = difficulty_feature_dim
        self.condition_difficulty_on_decoder_inputs = condition_difficulty_on_decoder_inputs
        self.condition_metadata_on_decoder_inputs = condition_metadata_on_decoder_inputs
        self.condition_layout_on_current_timing = condition_layout_on_current_timing
        self.timing_multiplicity_classes = timing_multiplicity_classes
        self.timing_side_multiplicity_classes = timing_side_multiplicity_classes
        self.onset_layout_classes = onset_layout_classes
        self.audio_onset_layout_classes = audio_onset_layout_classes
        self.positive_multiplicity_classes = positive_multiplicity_classes
        if len(planner_side_pos_weight) != 3 or any(value <= 0 for value in planner_side_pos_weight):
            raise ValueError("planner_side_pos_weight must contain three positive values")
        if len(planner_type_pos_weight) != 3 or any(value <= 0 for value in planner_type_pos_weight):
            raise ValueError("planner_type_pos_weight must contain three positive values")
        if not 0.0 <= planner_logit_correction_strength <= 1.0:
            raise ValueError("planner_logit_correction_strength must be in [0, 1]")
        self.planner_side_logit_correction = tuple(
            planner_logit_correction_strength * math.log(float(value))
            for value in planner_side_pos_weight
        )
        self.planner_type_logit_correction = tuple(
            planner_logit_correction_strength * math.log(float(value))
            for value in planner_type_pos_weight
        )
        if position_coarse_bin_size < 0:
            raise ValueError("position_coarse_bin_size must be non-negative")
        if freeze_audio_encoder:
            self.audio_encoder.requires_grad_(False)
        self.field_embeddings = nn.ModuleDict(
            {
                f"field_{name}": nn.Embedding(field_classes[name] + 1, d_model)
                for name in FIELD_NAMES
            }
        )
        self.position_embedding = nn.Embedding(max_sequence_length, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.budget_projection = (
            nn.Sequential(nn.Linear(budget_feature_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            if budget_feature_dim > 0
            else None
        )
        if self.budget_projection is not None:
            nn.init.zeros_(self.budget_projection[-1].weight)
            nn.init.zeros_(self.budget_projection[-1].bias)
        self.reference_projection = (
            nn.Sequential(
                nn.Linear(reference_feature_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            if reference_feature_dim > 0
            else None
        )
        if self.reference_projection is not None:
            nn.init.zeros_(self.reference_projection[-1].weight)
            nn.init.zeros_(self.reference_projection[-1].bias)
        self.difficulty_projection = (
            nn.Sequential(
                nn.Linear(difficulty_feature_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            if difficulty_feature_dim > 0
            else None
        )
        if self.difficulty_projection is not None:
            nn.init.zeros_(self.difficulty_projection[-1].weight)
            nn.init.zeros_(self.difficulty_projection[-1].bias)
        self.decoder_difficulty_embedding = None
        self.decoder_ranked_embedding = None
        self.decoder_left_region_embedding = None
        self.decoder_right_region_embedding = None
        if condition_metadata_on_decoder_inputs:
            self.decoder_difficulty_embedding = nn.Embedding(6, d_model)
            self.decoder_ranked_embedding = nn.Embedding(2, d_model)
            self.decoder_left_region_embedding = nn.Embedding(3, d_model)
            self.decoder_right_region_embedding = nn.Embedding(3, d_model)
            nn.init.zeros_(self.decoder_difficulty_embedding.weight)
            nn.init.zeros_(self.decoder_ranked_embedding.weight)
            nn.init.zeros_(self.decoder_left_region_embedding.weight)
            nn.init.zeros_(self.decoder_right_region_embedding.weight)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.action_head = nn.Linear(d_model, 2)
        self.field_heads = nn.ModuleDict(
            {
                f"field_{name}": nn.Linear(d_model, field_classes[name])
                for name in FIELD_NAMES
            }
        )
        self.position_continuous_head = (
            nn.Linear(d_model, 1) if continuous_position else None
        )
        self.position_coarse_head = None
        self.position_residual_head = None
        if position_coarse_bin_size > 0:
            self.position_coarse_head = nn.Linear(
                d_model,
                math.ceil(field_classes["position"] / position_coarse_bin_size),
            )
            self.position_residual_head = nn.Linear(d_model, position_coarse_bin_size)
        self.current_side_geometry_embedding = None
        self.current_type_geometry_embedding = None
        if condition_geometry_on_current_layout:
            self.current_side_geometry_embedding = nn.Embedding(3, d_model)
            self.current_type_geometry_embedding = nn.Embedding(3, d_model)
            nn.init.zeros_(self.current_side_geometry_embedding.weight)
            nn.init.zeros_(self.current_type_geometry_embedding.weight)
        self.current_timing_layout_embeddings = None
        if condition_layout_on_current_timing:
            self.current_timing_layout_embeddings = nn.ModuleDict(
                {
                    name: nn.Embedding(field_classes[name], d_model)
                    for name in ("delta_coarse", "offset", "residual")
                }
            )
            for embedding in self.current_timing_layout_embeddings.values():
                nn.init.zeros_(embedding.weight)
        self.timing_multiplicity_head = (
            nn.Linear(d_model, field_classes["offset"] * timing_multiplicity_classes)
            if timing_multiplicity_classes > 0
            else None
        )
        self.timing_side_multiplicity_head = (
            nn.Linear(
                d_model,
                field_classes["offset"] * 3 * timing_side_multiplicity_classes,
            )
            if timing_side_multiplicity_classes > 0
            else None
        )
        self.onset_layout_head = (
            nn.Linear(d_model, onset_layout_classes) if onset_layout_classes > 0 else None
        )
        self.audio_onset_layout_head = (
            nn.Linear(
                d_model,
                field_classes["offset"] * audio_onset_layout_classes,
            )
            if audio_onset_layout_classes > 0
            else None
        )
        self.positive_multiplicity_head = (
            nn.Linear(
                d_model,
                field_classes["offset"] * positive_multiplicity_classes,
            )
            if positive_multiplicity_classes > 0
            else None
        )

    def train(self, mode: bool = True) -> SparseEventGenerator:
        super().train(mode)
        if self.freeze_audio_encoder:
            self.audio_encoder.eval()
        return self

    def encode_audio(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        arguments = (
            batch["mel"],
            batch["valid_mask"],
            batch["difficulty"],
            batch["ranked"],
            batch["left_region"],
            batch["right_region"],
            batch.get("rhythm_features"),
        )
        if self.freeze_audio_encoder:
            self.audio_encoder.eval()
            with torch.no_grad():
                return self.audio_encoder.encode(*arguments)
        return self.audio_encoder.encode(*arguments)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        memory = self.condition_memory(self.encode_audio(batch), batch)
        decoder_inputs = {
            name: batch[f"decoder_input_{name}"] for name in FIELD_NAMES
        }
        if self.training and self.input_corruption_probability > 0:
            corruption_mask = (
                torch.rand_like(batch["decoder_valid_mask"], dtype=torch.float32)
                < self.input_corruption_probability
            ) & batch["decoder_valid_mask"]
            corruption_mask[:, 0] = False
            decoder_inputs = {
                name: values.masked_fill(corruption_mask, self.field_classes[name])
                for name, values in decoder_inputs.items()
            }
        output = self.decode(
            memory,
            batch["valid_mask"],
            decoder_inputs,
            batch["decoder_valid_mask"],
            batch.get("decoder_budget_features"),
            batch.get("difficulty_features"),
            batch.get("difficulty"),
            batch.get("ranked"),
            batch.get("left_region"),
            batch.get("right_region"),
        )
        if self.condition_layout_on_current_timing:
            output.update(
                self.condition_layout(
                    output["decoder_hidden"],
                    batch["decoder_target_delta_coarse"],
                    batch["decoder_target_offset"],
                    batch["decoder_target_residual"],
                )
            )
        if self.onset_layout_head is not None:
            output["onset_layout"] = self.predict_onset_layout(
                output["decoder_hidden"],
                batch["decoder_target_delta_coarse"],
                batch["decoder_target_offset"],
                batch["decoder_target_residual"],
            )
        if self.audio_onset_layout_head is not None:
            output["audio_onset_layout"] = self.predict_audio_onset_layout(memory)
        if self.condition_geometry_on_current_layout:
            output.update(
                self.condition_geometry(
                    output["decoder_hidden"],
                    batch["decoder_target_side"],
                    batch["decoder_target_type"],
                )
            )
        if self.timing_multiplicity_head is not None:
            output["fine_count"] = self.predict_timing_multiplicity(memory)
        if self.timing_side_multiplicity_head is not None:
            output["fine_side_count"] = self.predict_timing_side_multiplicity(memory)
        if self.positive_multiplicity_head is not None:
            output["positive_fine_count"] = self.predict_positive_multiplicity(memory)
        return output

    def condition_memory(
        self, memory: torch.Tensor, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if self.difficulty_projection is not None and not self.condition_difficulty_on_decoder_inputs:
            difficulty_features = batch.get("difficulty_features")
            if difficulty_features is None:
                raise ValueError("difficulty features are required by this model")
            difficulty_condition = self.difficulty_projection(
                difficulty_features.to(memory.dtype)
            )
            memory = memory + difficulty_condition.unsqueeze(1)
        if self.reference_projection is None:
            return memory
        reference_features = batch.get("reference_features")
        reference_used = batch.get("reference_used")
        if reference_features is None or reference_used is None:
            return memory
        if reference_features.shape[:2] != memory.shape[:2]:
            raise ValueError("reference features must align with audio memory")
        projected = self.reference_projection(reference_features.to(memory.dtype))
        return memory + projected * reference_used.to(memory.dtype).view(-1, 1, 1)

    def condition_geometry(
        self,
        hidden: torch.Tensor,
        side: torch.Tensor,
        note_type: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if (
            self.current_side_geometry_embedding is None
            or self.current_type_geometry_embedding is None
        ):
            return {
                "position": self.field_heads["field_position"](hidden),
                "width": self.field_heads["field_width"](hidden),
            }
        conditioned = (
            hidden
            + self.current_side_geometry_embedding(side)
            + self.current_type_geometry_embedding(note_type)
        )
        return {
            "position": self.field_heads["field_position"](conditioned),
            "width": self.field_heads["field_width"](conditioned),
        }

    def condition_layout(
        self,
        hidden: torch.Tensor,
        delta_coarse: torch.Tensor,
        offset: torch.Tensor,
        residual: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.current_timing_layout_embeddings is None:
            return {
                "side": self.field_heads["field_side"](hidden),
                "type": self.field_heads["field_type"](hidden),
            }
        conditioned = hidden
        for name, values in (
            ("delta_coarse", delta_coarse),
            ("offset", offset),
            ("residual", residual),
        ):
            conditioned = conditioned + self.current_timing_layout_embeddings[name](values)
        return {
            "side": self.field_heads["field_side"](conditioned),
            "type": self.field_heads["field_type"](conditioned),
        }

    def predict_onset_layout(
        self,
        hidden: torch.Tensor,
        delta_coarse: torch.Tensor,
        offset: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        if self.onset_layout_head is None:
            raise RuntimeError("onset layout head is disabled")
        conditioned = hidden
        if self.current_timing_layout_embeddings is not None:
            for name, values in (
                ("delta_coarse", delta_coarse),
                ("offset", offset),
                ("residual", residual),
            ):
                conditioned = conditioned + self.current_timing_layout_embeddings[name](values)
        return self.onset_layout_head(conditioned)

    def predict_timing_multiplicity(self, memory: torch.Tensor) -> torch.Tensor:
        if self.timing_multiplicity_head is None:
            raise RuntimeError("timing multiplicity head is disabled")
        logits = self.timing_multiplicity_head(memory)
        return logits.reshape(
            *logits.shape[:2],
            self.field_classes["offset"],
            self.timing_multiplicity_classes,
        )

    def predict_timing_side_multiplicity(self, memory: torch.Tensor) -> torch.Tensor:
        if self.timing_side_multiplicity_head is None:
            raise RuntimeError("timing side multiplicity head is disabled")
        logits = self.timing_side_multiplicity_head(memory)
        return logits.reshape(
            *logits.shape[:2],
            self.field_classes["offset"],
            3,
            self.timing_side_multiplicity_classes,
        )

    def predict_positive_multiplicity(self, memory: torch.Tensor) -> torch.Tensor:
        if self.positive_multiplicity_head is None:
            raise RuntimeError("positive multiplicity head is disabled")
        logits = self.positive_multiplicity_head(memory)
        return logits.reshape(
            *logits.shape[:2],
            self.field_classes["offset"],
            self.positive_multiplicity_classes,
        )

    def predict_audio_onset_layout(self, memory: torch.Tensor) -> torch.Tensor:
        if self.audio_onset_layout_head is None:
            raise RuntimeError("audio onset layout head is disabled")
        logits = self.audio_onset_layout_head(memory)
        return logits.reshape(
            *logits.shape[:2],
            self.field_classes["offset"],
            self.audio_onset_layout_classes,
        )

    def decode(
        self,
        memory: torch.Tensor,
        memory_valid_mask: torch.Tensor,
        decoder_inputs: dict[str, torch.Tensor],
        decoder_valid_mask: torch.Tensor,
        budget_features: torch.Tensor | None = None,
        difficulty_features: torch.Tensor | None = None,
        difficulty: torch.Tensor | None = None,
        ranked: torch.Tensor | None = None,
        left_region: torch.Tensor | None = None,
        right_region: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        sequence_length = decoder_valid_mask.shape[1]
        if sequence_length > self.max_sequence_length:
            raise ValueError("Decoder sequence exceeds max_sequence_length")
        hidden = 0
        for name in FIELD_NAMES:
            hidden = hidden + self.field_embeddings[f"field_{name}"](
                decoder_inputs[name]
            )
        positions = torch.arange(sequence_length, device=memory.device)
        hidden = hidden + self.position_embedding(positions).unsqueeze(0)
        if self.budget_projection is not None:
            if budget_features is None:
                budget_features = torch.zeros(
                    hidden.shape[0], sequence_length, self.budget_feature_dim,
                    dtype=hidden.dtype, device=hidden.device
                )
            hidden = hidden + self.budget_projection(budget_features.to(hidden.dtype))
        if self.difficulty_projection is not None and self.condition_difficulty_on_decoder_inputs:
            if difficulty_features is None:
                raise ValueError("difficulty features are required by this model")
            hidden = hidden + self.difficulty_projection(
                difficulty_features.to(hidden.dtype)
            ).unsqueeze(1)
        if self.condition_metadata_on_decoder_inputs:
            if any(value is None for value in (difficulty, ranked, left_region, right_region)):
                raise ValueError("difficulty, ranked and Region metadata are required")
            assert self.decoder_difficulty_embedding is not None
            assert self.decoder_ranked_embedding is not None
            assert self.decoder_left_region_embedding is not None
            assert self.decoder_right_region_embedding is not None
            metadata_condition = (
                self.decoder_difficulty_embedding(difficulty)
                + self.decoder_ranked_embedding(ranked)
                + self.decoder_left_region_embedding(left_region)
                + self.decoder_right_region_embedding(right_region)
            )
            hidden = hidden + metadata_condition.unsqueeze(1)
        hidden = self.input_norm(hidden)
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=memory.device),
            diagonal=1,
        )
        decoded = self.decoder(
            hidden,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=~decoder_valid_mask,
            memory_key_padding_mask=~memory_valid_mask,
        )
        output = {"action": self.action_head(decoded)}
        output.update(
            {
                name: self.field_heads[f"field_{name}"](decoded)
                for name in FIELD_NAMES
            }
        )
        if self.position_continuous_head is not None:
            output["position_continuous"] = self.position_continuous_head(decoded).squeeze(-1)
        if self.position_coarse_head is not None and self.position_residual_head is not None:
            output["position_coarse"] = self.position_coarse_head(decoded)
            output["position_residual"] = self.position_residual_head(decoded)
        if self.condition_geometry_on_current_layout or self.condition_layout_on_current_timing:
            output["decoder_hidden"] = decoded
        return output


def hierarchical_position_scores(
    outputs: dict[str, torch.Tensor], position_classes: int, coarse_bin_size: int
) -> torch.Tensor:
    """Combine exact, coarse-mode, and within-mode evidence for each valid position."""
    exact_scores = outputs["position"].log_softmax(dim=-1)
    if "position_coarse" not in outputs or "position_residual" not in outputs:
        return exact_scores
    indices = torch.arange(position_classes, device=exact_scores.device)
    coarse_indices = torch.div(indices, coarse_bin_size, rounding_mode="floor")
    residual_indices = indices.remainder(coarse_bin_size)
    return (
        exact_scores
        + outputs["position_coarse"].log_softmax(dim=-1)[..., coarse_indices]
        + outputs["position_residual"].log_softmax(dim=-1)[..., residual_indices]
    )


def decode_position_indices(
    outputs: dict[str, torch.Tensor], position_classes: int, coarse_bin_size: int
) -> torch.Tensor:
    return hierarchical_position_scores(outputs, position_classes, coarse_bin_size).argmax(dim=-1)
