from __future__ import annotations

import torch
from torch import nn
from torchaudio.models import Conformer


class RhythmPlanner(nn.Module):
    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 192,
        num_heads: int = 6,
        ffn_dim: int = 768,
        num_layers: int = 6,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        count_classes: int = 8,
        fine_offset_classes: int = 0,
        rhythm_feature_dim: int = 0,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(n_mels, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.rhythm_projection = (
            nn.Sequential(
                nn.Linear(rhythm_feature_dim, d_model, bias=False),
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
            )
            if rhythm_feature_dim > 0
            else None
        )
        self.difficulty_embedding = nn.Embedding(6, d_model)
        self.ranked_embedding = nn.Embedding(2, d_model)
        self.left_region_embedding = nn.Embedding(3, d_model)
        self.right_region_embedding = nn.Embedding(3, d_model)
        self.encoder = Conformer(
            input_dim=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            use_group_norm=True,
            convolution_first=True,
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.presence_head = nn.Linear(d_model, 1)
        self.count_head = nn.Linear(d_model, count_classes)
        self.side_head = nn.Linear(d_model, 3)
        self.type_head = nn.Linear(d_model, 3)
        self.fine_offset_head = (
            nn.Linear(d_model, fine_offset_classes) if fine_offset_classes > 0 else None
        )

    def forward(
        self,
        mel: torch.Tensor,
        valid_mask: torch.Tensor,
        difficulty: torch.Tensor,
        ranked: torch.Tensor,
        left_region: torch.Tensor,
        right_region: torch.Tensor,
        rhythm_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.encode(
            mel,
            valid_mask,
            difficulty,
            ranked,
            left_region,
            right_region,
            rhythm_features,
        )
        outputs = {
            "presence": self.presence_head(hidden).squeeze(-1),
            "count": self.count_head(hidden),
            "side": self.side_head(hidden),
            "type": self.type_head(hidden),
        }
        if self.fine_offset_head is not None:
            outputs["fine_offset"] = self.fine_offset_head(hidden)
        return outputs

    def encode(
        self,
        mel: torch.Tensor,
        valid_mask: torch.Tensor,
        difficulty: torch.Tensor,
        ranked: torch.Tensor,
        left_region: torch.Tensor,
        right_region: torch.Tensor,
        rhythm_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.input_projection(mel)
        if self.rhythm_projection is not None:
            if rhythm_features is None:
                raise ValueError("rhythm_features are required when rhythm_feature_dim > 0")
            hidden = hidden + self.rhythm_projection(rhythm_features)
        condition = (
            self.difficulty_embedding(difficulty)
            + self.ranked_embedding(ranked)
            + self.left_region_embedding(left_region)
            + self.right_region_embedding(right_region)
        )
        hidden = hidden + condition.unsqueeze(1)
        lengths = valid_mask.long().sum(dim=1).clamp_min(1)
        hidden, _ = self.encoder(hidden, lengths)
        return self.output_norm(hidden)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
