from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from dyffusion.rhythm_data import AbsoluteTimeRhythmWindowDataset, build_rhythm_dataset
from dyffusion.rhythm_metrics import presence_metrics
from dyffusion.rhythm_model import RhythmPlanner, parameter_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/rhythm_baseline.yaml"))
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--cached-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize model weights without resuming optimizer state.")
    return parser.parse_args()


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    return (values * mask).sum() / mask.sum().clamp_min(1)


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    presence_pos_weight: float,
    side_pos_weight: torch.Tensor | None = None,
    type_pos_weight: torch.Tensor | None = None,
    fine_offset_pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = batch["valid_mask"].float()
    positive_ticks = valid * batch["presence"]
    presence_loss = F.binary_cross_entropy_with_logits(
        outputs["presence"],
        batch["presence"],
        pos_weight=torch.tensor(presence_pos_weight, device=outputs["presence"].device),
        reduction="none",
    )
    count_loss = F.cross_entropy(
        outputs["count"].transpose(1, 2), batch["event_count"], reduction="none"
    )
    side_loss = F.binary_cross_entropy_with_logits(
        outputs["side"], batch["side_target"], pos_weight=side_pos_weight, reduction="none"
    ).mean(dim=-1)
    type_loss = F.binary_cross_entropy_with_logits(
        outputs["type"], batch["type_target"], pos_weight=type_pos_weight, reduction="none"
    ).mean(dim=-1)
    losses = {
        "presence": masked_mean(presence_loss, valid),
        "count": masked_mean(count_loss, positive_ticks),
        "side": masked_mean(side_loss, positive_ticks),
        "type": masked_mean(type_loss, positive_ticks),
    }
    if "fine_offset" in outputs:
        offset_loss = F.binary_cross_entropy_with_logits(
            outputs["fine_offset"],
            batch["fine_offset_target"],
            pos_weight=fine_offset_pos_weight,
            reduction="none",
        ).mean(dim=-1)
        losses["fine_offset"] = masked_mean(offset_loss, positive_ticks)
    total = losses["presence"] + 0.5 * sum(
        value for name, value in losses.items() if name != "presence"
    )
    return total, {name: float(value.detach()) for name, value in losses.items()}


@torch.inference_mode()
def evaluate(
    model: RhythmPlanner,
    loader: DataLoader,
    device: torch.device,
    presence_pos_weight: float,
    side_pos_weight: torch.Tensor | None = None,
    type_pos_weight: torch.Tensor | None = None,
    fine_offset_pos_weight: torch.Tensor | None = None,
    max_batches: int = 20,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    batches = 0
    probabilities = []
    targets = []
    valid_masks = []
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        outputs = model(
            batch["mel"],
            batch["valid_mask"],
            batch["difficulty"],
            batch["ranked"],
            batch["left_region"],
            batch["right_region"],
            batch.get("rhythm_features"),
        )
        loss, _ = compute_loss(
            outputs,
            batch,
            presence_pos_weight,
            side_pos_weight=side_pos_weight,
            type_pos_weight=type_pos_weight,
            fine_offset_pos_weight=fine_offset_pos_weight,
        )
        if "fine_offset" in outputs:
            fine_probability = (
                outputs["presence"].sigmoid().unsqueeze(-1)
                * outputs["fine_offset"].sigmoid()
            ).flatten(1)
            probabilities.append(fine_probability.cpu())
            targets.append((batch["fine_offset_target"] > 0.5).flatten(1).cpu())
            valid_masks.append(batch["fine_valid_mask"].cpu())
        else:
            probabilities.append(outputs["presence"].sigmoid().cpu())
            targets.append((batch["presence"] > 0.5).cpu())
            valid_masks.append(batch["valid_mask"].cpu())
        total_loss += float(loss)
        batches += 1
    metrics = presence_metrics(
        torch.cat(probabilities),
        torch.cat(targets),
        torch.cat(valid_masks),
        tolerances=(0, 1, 2, 4)
        if isinstance(loader.dataset, AbsoluteTimeRhythmWindowDataset)
        else (0, 1, 2),
        time_step_ms=loader.dataset.fine_bin_ms
        if isinstance(loader.dataset, AbsoluteTimeRhythmWindowDataset)
        else None,
    )
    model.train()
    return {"loss": total_loss / max(1, batches), **metrics}


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_config = config["dataset"]
    model_config = config["model"]
    train_config = config["training"]
    seed = int(train_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    max_steps = args.max_steps or int(train_config["max_steps"])
    batch_size = args.batch_size or int(train_config["batch_size"])
    output_dir = args.output_dir or Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = build_rhythm_dataset(
        data_config,
        split="train",
        cached_only=args.cached_only,
        windows_per_chart=int(data_config.get("train_windows_per_chart", 4)),
        seed=seed,
    )
    validation_dataset = build_rhythm_dataset(
        data_config,
        split="validation",
        cached_only=args.cached_only,
        windows_per_chart=int(data_config.get("validation_windows_per_chart", 2)),
        seed=seed,
    )
    sampler = None
    target_candidate_fraction = float(
        data_config.get("variable_candidate_sampling_fraction", 0.0)
    )
    if target_candidate_fraction and isinstance(train_dataset, AbsoluteTimeRhythmWindowDataset):
        candidate_flags = torch.tensor(
            [train_dataset.is_variable_index(index) for index in range(len(train_dataset))],
            dtype=torch.bool,
        )
        current_fraction = float(candidate_flags.float().mean())
        if 0.0 < current_fraction < 1.0 and current_fraction < target_candidate_fraction < 1.0:
            candidate_weight = (
                target_candidate_fraction * (1.0 - current_fraction)
                / (current_fraction * (1.0 - target_candidate_fraction))
            )
            sample_weights = torch.ones(len(train_dataset), dtype=torch.double)
            sample_weights[candidate_flags] = candidate_weight
            generator = torch.Generator().manual_seed(seed)
            sampler = WeightedRandomSampler(
                sample_weights,
                num_samples=len(train_dataset),
                replacement=True,
                generator=generator,
            )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(train_config["num_workers"]),
        pin_memory=True,
        persistent_workers=int(train_config["num_workers"]) > 0,
        drop_last=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_feature_dim = int(data_config["n_mels"])
    if isinstance(train_dataset, AbsoluteTimeRhythmWindowDataset):
        input_feature_dim *= train_dataset.fine_bins_per_coarse
        expected_rhythm_dim = train_dataset.phase_feature_dim
        if int(model_config.get("rhythm_feature_dim", 0)) != expected_rhythm_dim:
            raise ValueError(
                "model.rhythm_feature_dim must equal "
                f"4 * phase_harmonics + 1 ({expected_rhythm_dim})"
            )
    model = RhythmPlanner(n_mels=input_feature_dim, **model_config).to(device)
    initialized_from = None
    if args.init_checkpoint:
        initialization = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(initialization["model"])
        initialized_from = str(args.init_checkpoint.resolve())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    warmup_steps = int(train_config["warmup_steps"])

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, (step + 1) / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    accumulation = int(train_config["gradient_accumulation"])
    presence_pos_weight = float(train_config["presence_pos_weight"])
    side_pos_weight = torch.tensor(
        train_config.get("side_pos_weight", [1.0, 1.0, 1.0]), device=device
    )
    type_pos_weight = torch.tensor(
        train_config.get("type_pos_weight", [1.0, 1.0, 1.0]), device=device
    )
    fine_offset_pos_weight = torch.tensor(
        train_config.get(
            "fine_offset_pos_weight",
            [1.0] * int(model_config.get("fine_offset_classes", 0)),
        ),
        device=device,
    )
    log_path = output_dir / "metrics.jsonl"
    print(
        json.dumps(
            {
                "device": str(device),
                "model_parameters": parameter_count(model),
                "train_rows_cached": len(train_dataset.rows),
                "validation_rows_cached": len(validation_dataset.rows),
                "max_steps": max_steps,
                "batch_size": batch_size,
                "initialized_from": initialized_from,
                "time_axis": data_config.get("time_axis", "beat_tick"),
                "input_feature_dim": input_feature_dim,
                "candidate_sampling_target": target_candidate_fraction,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    micro_step = 0
    while step < max_steps:
        for batch in train_loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outputs = model(
                    batch["mel"],
                    batch["valid_mask"],
                    batch["difficulty"],
                    batch["ranked"],
                    batch["left_region"],
                    batch["right_region"],
                    batch.get("rhythm_features"),
                )
                loss, components = compute_loss(
                    outputs,
                    batch,
                    presence_pos_weight,
                    side_pos_weight=side_pos_weight,
                    type_pos_weight=type_pos_weight,
                    fine_offset_pos_weight=fine_offset_pos_weight,
                )
                scaled_loss = loss / accumulation
            scaler.scale(scaled_loss).backward()
            micro_step += 1
            if micro_step % accumulation:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_config["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "learning_rate": optimizer.param_groups[0]["lr"],
                **{f"loss_{name}": value for name, value in components.items()},
            }
            if step == 1 or step % 10 == 0 or step == max_steps:
                print(json.dumps(record), flush=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            if step == 1 or step % int(train_config["validate_every"]) == 0 or step == max_steps:
                validation = evaluate(
                    model,
                    validation_loader,
                    device,
                    presence_pos_weight,
                    side_pos_weight=side_pos_weight,
                    type_pos_weight=type_pos_weight,
                    fine_offset_pos_weight=fine_offset_pos_weight,
                )
                validation_record = {"step": step, **{f"validation_{k}": v for k, v in validation.items()}}
                print(json.dumps(validation_record), flush=True)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(validation_record) + "\n")
            if step % int(train_config["save_every"]) == 0 or step == max_steps:
                torch.save(
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "config": config,
                    },
                    output_dir / f"checkpoint_{step:07d}.pt",
                )
            if step >= max_steps:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
