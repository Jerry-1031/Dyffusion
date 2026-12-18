from __future__ import annotations

import csv
import gzip
import json
import subprocess
from pathlib import Path
from typing import Any

import torch
import torchaudio


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_event_payload(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def alignment_coverage(row: dict[str, str], payload: dict[str, Any]) -> float | None:
    events = payload["events"]
    if not events:
        return None
    bpm = float(row["bpm"])
    offset = float(row["time_offset"])
    duration = float(row["audio_duration_seconds"])
    mapped = [(float(event["time_raw"]) - offset) * 240.0 / bpm for event in events]
    return sum(-0.25 <= time <= duration + 0.25 for time in mapped) / len(mapped)


def feature_path(feature_root: Path, audio_sha256: str) -> Path:
    return feature_root / audio_sha256[:2] / f"{audio_sha256}.pt"


class LogMelExtractor(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 1024,
        win_length: int = 1024,
        hop_length: int = 160,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=20.0,
            f_max=sample_rate / 2,
            n_mels=n_mels,
            power=2.0,
            normalized=False,
            center=True,
        )

    @torch.inference_mode()
    def forward(self, audio_path: Path, device: torch.device) -> dict[str, Any]:
        decode_backend = "torchcodec"
        try:
            waveform, source_rate = torchaudio.load(str(audio_path))
            waveform = waveform.mean(dim=0, keepdim=True)
            if source_rate != self.sample_rate:
                waveform = torchaudio.functional.resample(waveform, source_rate, self.sample_rate)
        except Exception as torchcodec_error:
            command = [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                "pipe:1",
            ]
            completed = subprocess.run(command, capture_output=True, timeout=180, check=False)
            if completed.returncode != 0 or not completed.stdout:
                raise RuntimeError(
                    f"TorchCodec failed ({torchcodec_error!r}); FFmpeg failed: "
                    f"{completed.stderr.decode(errors='replace')}"
                ) from torchcodec_error
            waveform = torch.frombuffer(bytearray(completed.stdout), dtype=torch.float32).clone().unsqueeze(0)
            source_rate = self.sample_rate
            decode_backend = "ffmpeg_fallback"
        waveform = waveform.to(device, non_blocking=True)
        mel = self.mel.to(device)(waveform).squeeze(0)
        log_mel = torch.log(mel.clamp_min(1e-5))
        return {
            "log_mel": log_mel.to(dtype=torch.float16, device="cpu"),
            "sample_rate": self.sample_rate,
            "hop_length": self.hop_length,
            "duration_seconds": waveform.shape[-1] / self.sample_rate,
            "decode_backend": decode_backend,
        }
