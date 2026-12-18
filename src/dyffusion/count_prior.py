from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _number(value: object) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else 0.0
    except (TypeError, ValueError):
        return 0.0


def count_prior_features(row: Mapping[str, object]) -> list[float]:
    difficulty = max(1, min(6, int(row["difficulty_class"])))
    left = {"PAD": 0, "MIXER": 1, "MULTI": 2}[str(row["left_region"])]
    right = {"PAD": 0, "MIXER": 1, "MULTI": 2}[str(row["right_region"])]
    return [
        1.0,
        math.log(max(1e-3, _number(row["audio_duration_seconds"]))),
        _number(row["difficulty_value"]) / 15.0,
        _number(row["r_value_training"]) / 15.0,
        1.0 if str(row["is_ranked"]).lower() == "true" else 0.0,
        *(1.0 if difficulty == index else 0.0 for index in range(1, 7)),
        *(1.0 if left == index else 0.0 for index in range(3)),
        *(1.0 if right == index else 0.0 for index in range(3)),
    ]


def predict_count_prior(
    row: Mapping[str, object], coefficients: Sequence[float], scale: float
) -> int:
    values = count_prior_features(row)
    if len(values) != len(coefficients):
        raise ValueError("count-prior coefficient dimension mismatch")
    log_count = sum(value * coefficient for value, coefficient in zip(values, coefficients))
    return max(0, round(math.expm1(log_count) * scale))
