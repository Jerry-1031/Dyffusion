from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any


SIDES = ("front", "left", "right")
TYPES = ("tap", "hold", "chain")


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def style_features(events: list[dict[str, Any]], duration_ms: int) -> dict[str, float]:
    events = sorted(events, key=lambda event: (int(event["time_ms"]), str(event["side"])))
    count = len(events)
    duration_seconds = max(0.001, duration_ms / 1000)
    side_counts = Counter(str(event["side"]) for event in events)
    type_counts = Counter(str(event["type"]) for event in events)
    game_notes = sum(2 if event["type"] == "hold" else 1 for event in events)
    transitions = list(zip(events, events[1:]))
    side_switches = sum(left["side"] != right["side"] for left, right in transitions)
    side_alternations = sum(
        {left["side"], right["side"]} == {"left", "right"} for left, right in transitions
    )

    time_groups = Counter(int(event["time_ms"]) for event in events)
    chord_sizes = [value for value in time_groups.values() if value > 1]
    events_in_chords = sum(chord_sizes)
    second_bins = Counter(min(max(0, duration_ms - 1), int(event["time_ms"])) // 1000 for event in events)
    total_seconds = max(1, math.ceil(duration_ms / 1000))
    densities = [second_bins.get(index, 0) for index in range(total_seconds)]
    density_mean = statistics.fmean(densities)
    density_cv = statistics.pstdev(densities) / max(1e-6, density_mean)
    rests = sum(value == 0 for value in densities) / total_seconds

    distinct_times = sorted(time_groups)
    intervals = [float(right - left) for left, right in zip(distinct_times, distinct_times[1:])]
    widths = [float(event["width"]) for event in events]
    hold_durations = [
        float(event.get("duration_ms", 0)) for event in events if event["type"] == "hold"
    ]
    tokens = [(str(event["side"]), str(event["type"])) for event in events]
    bigrams = Counter(zip(tokens, tokens[1:]))
    bigram_total = sum(bigrams.values())
    bigram_entropy = -sum(
        (value / bigram_total) * math.log2(value / bigram_total)
        for value in bigrams.values()
    ) if bigram_total else 0.0

    output = {
        "event_density": count / duration_seconds,
        "game_note_density": game_notes / duration_seconds,
        **{f"side_{side}_ratio": side_counts[side] / max(1, count) for side in SIDES},
        **{f"type_{note_type}_ratio": type_counts[note_type] / max(1, count) for note_type in TYPES},
        "side_switch_rate": side_switches / max(1, len(transitions)),
        "left_right_alternation_rate": side_alternations / max(1, len(transitions)),
        "events_in_chords_ratio": events_in_chords / max(1, count),
        "mean_chord_size": statistics.fmean(chord_sizes) if chord_sizes else 1.0,
        "rest_second_fraction": rests,
        "density_1s_cv": density_cv,
        "median_ioi_ms": statistics.median(intervals) if intervals else 0.0,
        "p90_ioi_ms": percentile(intervals, 0.9),
        "mean_width": statistics.fmean(widths) if widths else 0.0,
        "width_std": statistics.pstdev(widths) if len(widths) > 1 else 0.0,
        "median_hold_ms": statistics.median(hold_durations) if hold_durations else 0.0,
        "p90_hold_ms": percentile(hold_durations, 0.9),
        "layout_bigram_entropy": bigram_entropy,
    }
    for side in SIDES:
        centers = [
            float(event["position"]) + float(event["width"]) / 2
            for event in events
            if event["side"] == side
        ]
        output[f"{side}_mean_center"] = statistics.fmean(centers) if centers else 0.0
    return output


def robust_scales(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    scales = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        median = statistics.median(values)
        mad = statistics.median(abs(value - median) for value in values)
        scales[key] = max(1e-6, 1.4826 * mad, statistics.pstdev(values) * 0.25)
    return scales


def style_distance(
    generated: dict[str, float], target: dict[str, float], scales: dict[str, float]
) -> float:
    return statistics.fmean(
        abs(generated[key] - target[key]) / scales[key] for key in scales
    )
