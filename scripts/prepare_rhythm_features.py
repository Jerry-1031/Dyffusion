from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm

from dyffusion.features import (
    LogMelExtractor,
    alignment_coverage,
    feature_path,
    load_event_payload,
    load_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path(r"D:\Dyffusion\processed\v1"))
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path(r"D:\Dyffusion\features\logmel_16k_80_10ms"),
    )
    parser.add_argument("--limit", type=int, default=0, help="Cache at most N unique audios; 0 means all.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-coverage", type=float, default=0.99)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--win-length", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=160)
    parser.add_argument(
        "--write-manifest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Update rhythm_manifest.csv feature paths; disable for side-by-side feature experiments.",
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    feature_root = args.feature_root.resolve()
    feature_root.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(dataset / "train_manifest.csv")
    rhythm_rows = []
    excluded_rows = []
    for row in tqdm(rows, desc="alignment audit"):
        payload = load_event_payload(Path(row["events_path"]))
        coverage = alignment_coverage(row, payload)
        output = dict(row)
        output["audio_alignment_formula"] = "(m_time - m_timeOffset) * 240 / BPM"
        output["audio_alignment_coverage"] = "" if coverage is None else coverage
        output["feature_path"] = str(feature_path(feature_root, row["source_audio_sha256"]))
        if coverage is None:
            output["rhythm_exclusion_reason"] = "empty_chart"
            excluded_rows.append(output)
        elif coverage < args.min_coverage:
            output["rhythm_exclusion_reason"] = "insufficient_audio_alignment"
            excluded_rows.append(output)
        else:
            output["rhythm_exclusion_reason"] = ""
            rhythm_rows.append(output)

    columns = list(rows[0]) + [
        "audio_alignment_formula",
        "audio_alignment_coverage",
        "feature_path",
        "rhythm_exclusion_reason",
    ]
    if args.write_manifest:
        write_csv(dataset / "rhythm_manifest.csv", rhythm_rows, columns)
        write_csv(dataset / "rhythm_excluded_charts.csv", excluded_rows, columns)

    unique_audio = {}
    for row in rhythm_rows:
        unique_audio.setdefault(
            row["source_audio_sha256"],
            (Path(row["source_audio_path"]), Path(row["feature_path"])),
        )
    items = sorted(unique_audio.items())
    if args.limit:
        items = items[: args.limit]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    extractor = LogMelExtractor(
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        n_fft=args.n_fft,
        win_length=args.win_length,
        hop_length=args.hop_length,
    ).to(device)
    failures = []
    generated = 0
    reused = 0
    global_sum = torch.zeros(args.n_mels, dtype=torch.float64)
    global_sumsq = torch.zeros(args.n_mels, dtype=torch.float64)
    global_frames = 0
    for digest, (audio_path, output_path) in tqdm(items, desc="log-Mel cache"):
        try:
            if output_path.exists():
                payload = torch.load(output_path, map_location="cpu", weights_only=True)
                reused += 1
            else:
                payload = extractor(audio_path, device)
                payload["audio_sha256"] = digest
                output_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(payload, output_path)
                generated += 1
            mel = payload["log_mel"].to(torch.float64)
            global_sum += mel.sum(dim=1)
            global_sumsq += (mel * mel).sum(dim=1)
            global_frames += mel.shape[1]
        except Exception as error:
            failures.append({"audio_sha256": digest, "audio_path": str(audio_path), "error": repr(error)})

    stats = {
        "dataset": str(dataset),
        "rhythm_charts": len(rhythm_rows),
        "rhythm_excluded_charts": len(excluded_rows),
        "rhythm_exclusion_counts": dict(Counter(row["rhythm_exclusion_reason"] for row in excluded_rows)),
        "unique_audio_total": len(unique_audio),
        "unique_audio_processed": len(items),
        "features_generated": generated,
        "features_reused": reused,
        "feature_failures": failures,
        "sample_rate": args.sample_rate,
        "n_mels": args.n_mels,
        "n_fft": args.n_fft,
        "win_length": args.win_length,
        "hop_length": args.hop_length,
        "global_frames_in_processed_subset": global_frames,
        "log_mel_mean": (global_sum / max(1, global_frames)).tolist(),
        "log_mel_std": (
            (global_sumsq / max(1, global_frames) - (global_sum / max(1, global_frames)) ** 2)
            .clamp_min(0)
            .sqrt()
            .tolist()
        ),
    }
    (feature_root / "feature_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
