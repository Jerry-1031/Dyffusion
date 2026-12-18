"""Infer a confidence-weighted tempo curve from Dynamite XML and audio.

The source chart remains on its canonical absolute-millisecond timeline.  The
inferred tempo curve is an auxiliary sidecar and is never used to rewrite the
source XML.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

import librosa
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import correlate, correlation_lags


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "work" / "6674c204f0680b773ec07ea9"
DEFAULT_XML = SAMPLE_DIR / "6674c204f0680b773ec07ea6.xml"
DEFAULT_AUDIO = SAMPLE_DIR / "6674c204f0680b773ec07ea9m.mp3"
DEFAULT_OSU = SAMPLE_DIR / "aa...hisuichazuke... - steganography (-mint-) [Cipher Encryption].osu"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "steganography"


@dataclass(frozen=True)
class TimingPoint:
    time_ms: float
    bpm: float
    meter: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--ground-truth-osu", type=Path, default=DEFAULT_OSU)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--analysis-step-ms", type=float, default=250.0)
    parser.add_argument("--window-seconds", type=float, default=6.0)
    parser.add_argument("--min-bpm", type=int, default=40)
    parser.add_argument("--max-bpm", type=int, default=360)
    return parser.parse_args()


def parse_xml_onsets(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    root = ET.parse(path).getroot()
    bar_per_min = float(root.findtext("m_barPerMin"))
    bpm = bar_per_min * 4.0
    offset = float(root.findtext("m_timeOffset"))
    counts: dict[int, int] = {}
    for asset in root.findall(".//CMapNoteAsset"):
        note_type = asset.findtext("m_type")
        if note_type == "SUB":
            continue
        raw_time = float(asset.findtext("m_time"))
        time_ms = int(round((raw_time - offset) * 240000.0 / bpm))
        counts[time_ms] = counts.get(time_ms, 0) + 1
    times = np.array(sorted(counts), dtype=np.float64)
    weights = np.array([math.sqrt(counts[int(t)]) for t in times], dtype=np.float64)
    return times, weights, {
        "bar_per_min": bar_per_min,
        "base_bpm": bpm,
        "time_offset": offset,
        "semantic_event_count": int(sum(counts.values())),
        "unique_onset_count": int(len(times)),
    }


def parse_osu_timing_points(path: Path) -> list[TimingPoint]:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    in_section = False
    result = []
    for line in lines:
        if line == "[TimingPoints]":
            in_section = True
            continue
        if in_section and line.startswith("["):
            break
        if not in_section or not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 7 or parts[6] != "1":
            continue
        beat_length = float(parts[1])
        if beat_length <= 0:
            continue
        result.append(
            TimingPoint(
                time_ms=float(parts[0]),
                bpm=60000.0 / beat_length,
                meter=int(parts[2]),
            )
        )
    if not result:
        raise ValueError(f"No uninherited timing points in {path}")
    return result


def parse_osu_hit_object_times(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    in_section = False
    result = []
    for line in lines:
        if line == "[HitObjects]":
            in_section = True
            continue
        if in_section and line.startswith("["):
            break
        if not in_section or not line.strip():
            continue
        parts = line.split(",")
        if len(parts) >= 3:
            result.append(float(parts[2]))
    if not result:
        raise ValueError(f"No hit objects in {path}")
    return np.array(result, dtype=np.float64)


def estimate_reference_shift_ms(
    xml_onsets_ms: np.ndarray,
    reference_onsets_ms: np.ndarray,
    duration_ms: float,
    coarse_ms: float = 10.0,
    maximum_shift_ms: float = 500.0,
) -> float:
    """Estimate the constant audio-version offset between two charts."""
    frame_count = int(math.ceil(duration_ms / coarse_ms)) + 1
    xml_impulses = np.zeros(frame_count, dtype=np.float64)
    ref_impulses = np.zeros(frame_count, dtype=np.float64)
    xml_indices = np.rint(xml_onsets_ms / coarse_ms).astype(int)
    ref_indices = np.rint(reference_onsets_ms / coarse_ms).astype(int)
    xml_indices = xml_indices[(xml_indices >= 0) & (xml_indices < frame_count)]
    ref_indices = ref_indices[(ref_indices >= 0) & (ref_indices < frame_count)]
    np.add.at(xml_impulses, xml_indices, 1)
    np.add.at(ref_impulses, ref_indices, 1)
    values = correlate(xml_impulses, ref_impulses, mode="full", method="fft")
    lags = correlation_lags(len(xml_impulses), len(ref_impulses), mode="full")
    allowed = np.abs(lags * coarse_ms) <= maximum_shift_ms
    coarse_shift = float(lags[allowed][np.argmax(values[allowed])] * coarse_ms)

    # Refine to 1 ms using a robust nearest-onset score. This only aligns the
    # external evaluation reference; it is never used by tempo inference.
    candidates = np.arange(coarse_shift - coarse_ms, coarse_shift + coarse_ms + 1, 1.0)
    scores = []
    sorted_xml = np.sort(xml_onsets_ms)
    for shift in candidates:
        shifted = reference_onsets_ms + shift
        errors = nearest_errors(shifted, sorted_xml)
        scores.append(float(np.mean(np.exp(-0.5 * (errors / 12.0) ** 2))))
    return float(candidates[int(np.argmax(scores))])


def load_audio_onsets(path: Path, sample_rate: int, hop_length: int) -> tuple[np.ndarray, float]:
    audio, sr = librosa.load(path, sr=sample_rate, mono=True)
    onset = librosa.onset.onset_strength(
        y=audio,
        sr=sr,
        hop_length=hop_length,
        aggregate=np.median,
    ).astype(np.float64)
    onset -= np.percentile(onset, 10)
    onset = np.maximum(onset, 0)
    scale = np.percentile(onset, 99.5)
    if scale > 0:
        onset = np.clip(onset / scale, 0, 1)
    duration_ms = len(audio) / sr * 1000.0
    return onset, duration_ms


def make_chart_envelope(
    onset_times_ms: np.ndarray,
    weights: np.ndarray,
    frame_count: int,
    hop_ms: float,
) -> np.ndarray:
    envelope = np.zeros(frame_count, dtype=np.float64)
    indices = np.rint(onset_times_ms / hop_ms).astype(int)
    valid = (indices >= 0) & (indices < frame_count)
    np.add.at(envelope, indices[valid], weights[valid])
    if envelope.max() > 0:
        envelope /= envelope.max()
    return envelope


def normalized_autocorrelation(window: np.ndarray, maximum_lag: int) -> np.ndarray:
    if len(window) < 4 or np.max(window) <= 0:
        return np.zeros(maximum_lag + 1, dtype=np.float64)
    centered = window - np.mean(window)
    tapered = centered * np.hanning(len(centered))
    corr = correlate(tapered, tapered, mode="full", method="fft")[len(tapered) - 1 :]
    corr = corr[: maximum_lag + 1]
    normalization = np.arange(len(tapered), len(tapered) - len(corr), -1)
    corr = corr / np.maximum(normalization, 1)
    corr = np.maximum(corr, 0)
    if corr[0] > 0:
        corr /= corr[0]
    return corr


def autocorrelation_emissions(
    envelope: np.ndarray,
    bpms: np.ndarray,
    analysis_frames: np.ndarray,
    frames_per_second: float,
    window_seconds: float,
) -> np.ndarray:
    half_window = max(8, int(round(window_seconds * frames_per_second / 2)))
    lags = 60.0 * frames_per_second / bpms
    maximum_lag = int(math.ceil(float(lags.max()))) + 2
    emissions = np.zeros((len(analysis_frames), len(bpms)), dtype=np.float64)
    for row, center in enumerate(analysis_frames):
        start = max(0, int(center) - half_window)
        end = min(len(envelope), int(center) + half_window + 1)
        corr = normalized_autocorrelation(envelope[start:end], maximum_lag)
        lag_axis = np.arange(len(corr), dtype=np.float64)
        direct = np.interp(lags, lag_axis, corr, left=0, right=0)
        half = np.interp(lags / 2.0, lag_axis, corr, left=0, right=0)
        double = np.interp(lags * 2.0, lag_axis, corr, left=0, right=0)
        # The direct beat lag is authoritative. Harmonics make the score less
        # brittle without forcing an arbitrary half/double-tempo convention.
        score = direct + 0.22 * half + 0.18 * double
        low, high = np.percentile(score, [10, 99])
        if high > low:
            score = np.clip((score - low) / (high - low), 0, 1)
        emissions[row] = score
    return emissions


def viterbi_tempo_track(
    emissions: np.ndarray,
    bpms: np.ndarray,
    initial_bpm: float,
    transition_weight: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    log_bpms = np.log2(bpms)
    canonical_bpms = canonicalize_bpm(bpms)
    canonical_logs = np.log2(canonical_bpms)
    canonical_distance = np.abs(canonical_logs[:, None] - canonical_logs[None, :])
    raw_distance = np.abs(log_bpms[:, None] - log_bpms[None, :])
    distance = 0.9 * canonical_distance + 0.1 * raw_distance
    transition = transition_weight * distance
    transition += 0.12 * (
        np.abs(canonical_bpms[:, None] - canonical_bpms[None, :]) > 8
    )
    initial_canonical = float(canonicalize_bpm(initial_bpm))
    scores = emissions[0] - 0.20 * np.abs(
        canonical_logs - math.log2(initial_canonical)
    )
    back = np.zeros((len(emissions), len(bpms)), dtype=np.int16)
    for frame in range(1, len(emissions)):
        candidates = scores[:, None] - transition
        previous = np.argmax(candidates, axis=0)
        scores = candidates[previous, np.arange(len(bpms))] + emissions[frame]
        back[frame] = previous
    indices = np.empty(len(emissions), dtype=np.int32)
    indices[-1] = int(np.argmax(scores))
    for frame in range(len(emissions) - 1, 0, -1):
        indices[frame - 1] = back[frame, indices[frame]]
    track = bpms[indices]
    track = median_filter(track, size=5, mode="nearest")
    selected = emissions[np.arange(len(emissions)), indices]
    baseline = np.percentile(emissions, 75, axis=1)
    ceiling = np.max(emissions, axis=1)
    confidence = np.clip((selected - baseline) / np.maximum(ceiling - baseline, 1e-6), 0, 1)
    return track, confidence


def combine_emissions(audio: np.ndarray, chart: np.ndarray) -> np.ndarray:
    agreement = np.sqrt(np.maximum(audio, 0) * np.maximum(chart, 0))
    return 0.45 * audio + 0.35 * chart + 0.20 * agreement


def bpm_at(times_ms: np.ndarray, timing_points: list[TimingPoint]) -> np.ndarray:
    starts = np.array([point.time_ms for point in timing_points])
    values = np.array([point.bpm for point in timing_points])
    indices = np.searchsorted(starts, times_ms, side="right") - 1
    indices = np.clip(indices, 0, len(values) - 1)
    return values[indices]


def octave_relative_error(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    ratios = np.stack([predicted / truth, predicted * 2 / truth, predicted / 2 / truth])
    return np.min(np.abs(np.log2(ratios)), axis=0)


def canonicalize_bpm(
    values: np.ndarray | float,
    lower: float = 120.0,
    upper: float = 240.0,
) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    while np.any(result < lower):
        result[result < lower] *= 2.0
    while np.any(result >= upper):
        result[result >= upper] /= 2.0
    return result


def evaluate_tempo_track(
    predicted: np.ndarray,
    times_ms: np.ndarray,
    timing_points: list[TimingPoint],
) -> dict[str, float]:
    truth = bpm_at(times_ms, timing_points)
    direct_relative = np.abs(predicted - truth) / truth
    octave_error = octave_relative_error(predicted, truth)
    canonical_predicted = canonicalize_bpm(predicted)
    canonical_truth = canonicalize_bpm(truth)
    canonical_relative = np.abs(canonical_predicted - canonical_truth) / canonical_truth
    return {
        "median_absolute_error_bpm": float(np.median(np.abs(predicted - truth))),
        "median_relative_error": float(np.median(direct_relative)),
        "direct_within_5_percent": float(np.mean(direct_relative <= 0.05)),
        "octave_equivalent_within_5_percent": float(
            np.mean(octave_error <= math.log2(1.05))
        ),
        "canonical_120_240_median_absolute_error_bpm": float(
            np.median(np.abs(canonical_predicted - canonical_truth))
        ),
        "canonical_120_240_within_5_percent": float(
            np.mean(canonical_relative <= 0.05)
        ),
    }


def generate_truth_beats(
    timing_points: list[TimingPoint],
    duration_ms: float,
    canonical: bool = False,
) -> np.ndarray:
    beats = []
    for index, point in enumerate(timing_points):
        end = timing_points[index + 1].time_ms if index + 1 < len(timing_points) else duration_ms
        bpm = float(canonicalize_bpm(point.bpm)) if canonical else point.bpm
        period = 60000.0 / bpm
        current = point.time_ms
        while current < end - 1e-6:
            beats.append(current)
            current += period
    return np.array(beats, dtype=np.float64)


def infer_beats(
    combined_envelope: np.ndarray,
    tempo_times_ms: np.ndarray,
    tempo_track: np.ndarray,
    frame_count: int,
    hop_ms: float,
    sample_rate: int,
    hop_length: int,
) -> np.ndarray:
    frame_times = np.arange(frame_count) * hop_ms
    dynamic_bpm = np.interp(frame_times, tempo_times_ms, tempo_track)
    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=combined_envelope,
        sr=sample_rate,
        hop_length=hop_length,
        bpm=dynamic_bpm,
        sparse=True,
        trim=False,
    )
    return librosa.frames_to_time(
        beat_frames,
        sr=sample_rate,
        hop_length=hop_length,
    ) * 1000.0


def nearest_errors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(target, source)
    left = np.clip(indices - 1, 0, len(target) - 1)
    right = np.clip(indices, 0, len(target) - 1)
    return np.minimum(np.abs(source - target[left]), np.abs(source - target[right]))


def evaluate_beats(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    pred_errors = nearest_errors(predicted, truth)
    truth_errors = nearest_errors(truth, predicted)
    tolerance = 35.0
    precision = float(np.mean(pred_errors <= tolerance)) if len(pred_errors) else 0.0
    recall = float(np.mean(truth_errors <= tolerance)) if len(truth_errors) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "predicted_beats": int(len(predicted)),
        "truth_beats": int(len(truth)),
        "median_nearest_truth_error_ms": float(np.median(pred_errors)),
        "precision_at_35ms": precision,
        "recall_at_35ms": recall,
        "f1_at_35ms": f1,
    }


def evaluate_beats_with_shift_search(
    predicted: np.ndarray,
    truth: np.ndarray,
    maximum_shift_ms: int = 500,
) -> dict[str, float]:
    best_shift = 0
    best_metrics = evaluate_beats(predicted, truth)
    for shift in range(-maximum_shift_ms, maximum_shift_ms + 1):
        metrics = evaluate_beats(predicted, truth + shift)
        candidate_key = (
            metrics["f1_at_35ms"],
            -metrics["median_nearest_truth_error_ms"],
        )
        best_key = (
            best_metrics["f1_at_35ms"],
            -best_metrics["median_nearest_truth_error_ms"],
        )
        if candidate_key > best_key:
            best_shift = shift
            best_metrics = metrics
    return {"additional_reference_shift_ms": best_shift, **best_metrics}


def compress_curve(
    times_ms: np.ndarray,
    bpms: np.ndarray,
    confidence: np.ndarray,
    minimum_change_bpm: float = 4.0,
) -> list[dict[str, float]]:
    result = []
    for time_ms, bpm, conf in zip(times_ms, bpms, confidence):
        canonical_bpm = float(canonicalize_bpm(bpm))
        if (
            not result
            or abs(canonical_bpm - result[-1]["canonical_bpm_120_240"])
            >= minimum_change_bpm
        ):
            result.append(
                {
                    "time_ms": int(round(float(time_ms))),
                    "bpm": float(round(float(bpm), 3)),
                    "canonical_bpm_120_240": float(round(canonical_bpm, 3)),
                    "confidence": float(round(float(conf), 4)),
                }
            )
        elif conf > result[-1]["confidence"]:
            result[-1]["confidence"] = float(round(float(conf), 4))
    return result


def write_plot(
    path: Path,
    times_ms: np.ndarray,
    tracks: dict[str, np.ndarray],
    confidences: dict[str, np.ndarray],
    timing_points: list[TimingPoint],
) -> None:
    seconds = times_ms / 1000.0
    truth = bpm_at(times_ms, timing_points)
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, constrained_layout=True)
    axes[0].step(seconds, truth, where="post", color="black", linewidth=2, label="osu ground truth")
    colors = {"audio_only": "#2878b5", "xml_only": "#d65f5f", "fused": "#2a9d55"}
    for name, track in tracks.items():
        axes[0].plot(seconds, track, color=colors[name], linewidth=1.2, alpha=0.9, label=name)
    axes[0].set_ylabel("BPM")
    axes[0].set_ylim(35, 370)
    axes[0].grid(alpha=0.2)
    axes[0].legend(ncol=4)
    for name, confidence in confidences.items():
        axes[1].plot(seconds, confidence, color=colors[name], linewidth=1, label=name)
    axes[1].set_xlabel("Audio time (seconds)")
    axes[1].set_ylabel("Confidence")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.2)
    axes[1].legend(ncol=3)
    fig.suptitle("steganography: inferred auxiliary tempo curves")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def serializable_timing_points(points: Iterable[TimingPoint]) -> list[dict[str, float]]:
    return [
        {"time_ms": point.time_ms, "bpm": point.bpm, "meter": point.meter}
        for point in points
    ]


def shift_timing_points(points: Iterable[TimingPoint], shift_ms: float) -> list[TimingPoint]:
    return [
        TimingPoint(point.time_ms + shift_ms, point.bpm, point.meter)
        for point in points
    ]


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hop_length = max(1, int(round(args.sample_rate * args.hop_ms / 1000.0)))
    actual_hop_ms = hop_length / args.sample_rate * 1000.0
    onset_times, onset_weights, xml_context = parse_xml_onsets(args.xml)
    original_timing_points = parse_osu_timing_points(args.ground_truth_osu)
    osu_hit_objects = parse_osu_hit_object_times(args.ground_truth_osu)
    audio_envelope, duration_ms = load_audio_onsets(args.audio, args.sample_rate, hop_length)
    reference_shift_ms = estimate_reference_shift_ms(
        onset_times,
        osu_hit_objects,
        duration_ms,
    )
    timing_points = shift_timing_points(original_timing_points, reference_shift_ms)
    chart_envelope = make_chart_envelope(
        onset_times,
        onset_weights,
        len(audio_envelope),
        actual_hop_ms,
    )
    frames_per_second = args.sample_rate / hop_length
    analysis_step_frames = max(1, int(round(args.analysis_step_ms / actual_hop_ms)))
    analysis_frames = np.arange(0, len(audio_envelope), analysis_step_frames, dtype=int)
    analysis_times_ms = analysis_frames * actual_hop_ms
    bpms = np.arange(args.min_bpm, args.max_bpm + 1, dtype=np.float64)

    audio_emissions = autocorrelation_emissions(
        audio_envelope,
        bpms,
        analysis_frames,
        frames_per_second,
        args.window_seconds,
    )
    chart_emissions = autocorrelation_emissions(
        chart_envelope,
        bpms,
        analysis_frames,
        frames_per_second,
        args.window_seconds,
    )
    fused_emissions = combine_emissions(audio_emissions, chart_emissions)
    emissions_by_name = {
        "audio_only": audio_emissions,
        "xml_only": chart_emissions,
        "fused": fused_emissions,
    }
    tracks = {}
    confidences = {}
    tempo_metrics = {}
    for name, emissions in emissions_by_name.items():
        track, confidence = viterbi_tempo_track(
            emissions,
            bpms,
            xml_context["base_bpm"],
        )
        tracks[name] = track
        confidences[name] = confidence
        chart_span = (analysis_times_ms >= onset_times.min()) & (
            analysis_times_ms <= onset_times.max()
        )
        tempo_metrics[name] = evaluate_tempo_track(
            track[chart_span],
            analysis_times_ms[chart_span],
            timing_points,
        )

    fused_indices = np.rint(tracks["fused"] - bpms[0]).astype(int)
    fused_indices = np.clip(fused_indices, 0, len(bpms) - 1)
    agreement = np.sqrt(
        audio_emissions[np.arange(len(analysis_frames)), fused_indices]
        * chart_emissions[np.arange(len(analysis_frames)), fused_indices]
    )
    confidences["fused"] = np.minimum(confidences["fused"], agreement)

    combined_envelope = 0.85 * audio_envelope + 0.15 * chart_envelope
    canonical_fused_tempo = canonicalize_bpm(tracks["fused"])
    fused_beats = infer_beats(
        combined_envelope,
        analysis_times_ms,
        canonical_fused_tempo,
        len(audio_envelope),
        actual_hop_ms,
        args.sample_rate,
        hop_length,
    )
    truth_beats = generate_truth_beats(timing_points, duration_ms, canonical=True)
    evaluation_start = float(onset_times.min())
    evaluation_end = float(onset_times.max())
    fused_beats_eval = fused_beats[
        (fused_beats >= evaluation_start) & (fused_beats <= evaluation_end)
    ]
    truth_beats_eval = truth_beats[
        (truth_beats >= evaluation_start) & (truth_beats <= evaluation_end)
    ]
    beat_metrics = evaluate_beats(fused_beats_eval, truth_beats_eval)
    beat_metrics_shift_aligned = evaluate_beats_with_shift_search(
        fused_beats_eval,
        truth_beats_eval,
    )

    sidecar = {
        "version": "0.1.0-prototype",
        "purpose": "auxiliary_rhythm_sidecar",
        "authoritative_event_time": "integer_millisecond",
        "source": {
            "xml": str(args.xml.resolve()),
            "audio": str(args.audio.resolve()),
            **xml_context,
            "audio_duration_ms": duration_ms,
        },
        "analysis": {
            "sample_rate": args.sample_rate,
            "hop_length": hop_length,
            "hop_ms": actual_hop_ms,
            "analysis_step_ms": analysis_step_frames * actual_hop_ms,
            "window_seconds": args.window_seconds,
            "bpm_range": [args.min_bpm, args.max_bpm],
            "octave_normalization_bpm": [120, 240],
        },
        "training_recommendation": {
            "status": "soft_tempo_auxiliary_only",
            "tempo_field": "tempo_curve[].canonical_bpm_120_240",
            "confidence_field": "tempo_curve[].confidence",
            "beat_phase_status": "experimental_not_approved",
        },
        "tempo_curve": compress_curve(
            analysis_times_ms,
            tracks["fused"],
            confidences["fused"],
        ),
        "experimental_beat_times_ms": [int(round(value)) for value in fused_beats],
    }
    report = {
        "sample": "steganography",
        "ground_truth_timing_points": len(timing_points),
        "ground_truth_audio_alignment_shift_ms": reference_shift_ms,
        "evaluation_range_ms": [evaluation_start, evaluation_end],
        "ground_truth": serializable_timing_points(timing_points),
        "tempo_metrics": tempo_metrics,
        "beat_metrics_fused": beat_metrics,
        "beat_metrics_fused_constant_shift_aligned": beat_metrics_shift_aligned,
        "sidecar_segments": len(sidecar["tempo_curve"]),
        "prototype_decision": (
            "Use canonical 120-240 BPM as a confidence-weighted auxiliary feature only. "
            "Keep integer milliseconds authoritative; do not use inferred beat phase as a hard label."
        ),
        "caveat": "Ground truth is used only for evaluation, never for inference.",
    }
    (args.output / "rhythm_sidecar.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_plot(
        args.output / "tempo_comparison.png",
        analysis_times_ms,
        tracks,
        confidences,
        timing_points,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
