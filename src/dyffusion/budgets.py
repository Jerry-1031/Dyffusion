from __future__ import annotations

import math
from collections.abc import Sequence


def allocate_counts(total: int, weights: Sequence[float]) -> list[int]:
    """Largest-remainder integer allocation with an exact total."""
    if total < 0 or not weights or any(weight < 0 or not math.isfinite(weight) for weight in weights):
        raise ValueError("total and weights must be finite and non-negative")
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("at least one weight must be positive")
    raw = [total * weight / weight_sum for weight in weights]
    counts = [math.floor(value) for value in raw]
    for index in sorted(range(len(weights)), key=lambda i: (raw[i] - counts[i], -i), reverse=True):
        if sum(counts) == total:
            break
        counts[index] += 1
    return counts


def game_notes_to_event_types(
    game_note_count: int, type_weights: Sequence[float]
) -> tuple[int, int, int]:
    """Convert a game-note budget into Tap/Hold/Chain semantic event counts.

    Type weights describe semantic event starts. A Hold consumes two game notes,
    while Tap and Chain consume one.
    """
    if game_note_count < 0 or len(type_weights) != 3:
        raise ValueError("game_note_count must be non-negative and type_weights must have length 3")
    if any(weight < 0 or not math.isfinite(weight) for weight in type_weights):
        raise ValueError("type weights must be finite and non-negative")
    if sum(type_weights) <= 0:
        raise ValueError("at least one type weight must be positive")
    if game_note_count == 0:
        return (0, 0, 0)

    normalized = [weight / sum(type_weights) for weight in type_weights]
    best: tuple[float, tuple[int, int, int]] | None = None
    for hold_count in range(game_note_count // 2 + 1):
        non_hold_count = game_note_count - 2 * hold_count
        tap_chain_weights = (type_weights[0], type_weights[2])
        if sum(tap_chain_weights) > 0:
            tap_count, chain_count = allocate_counts(non_hold_count, tap_chain_weights)
        else:
            tap_count, chain_count = non_hold_count, 0
        counts = (tap_count, hold_count, chain_count)
        event_count = sum(counts)
        error = sum((counts[i] / event_count - normalized[i]) ** 2 for i in range(3))
        candidate = (error, counts)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best[1]


def distribute_categories(
    group_totals: Sequence[int], category_totals: Sequence[int]
) -> list[list[int]]:
    """Distribute exact category margins across groups with exact row totals."""
    if any(value < 0 for value in (*group_totals, *category_totals)):
        raise ValueError("totals must be non-negative")
    if sum(group_totals) != sum(category_totals):
        raise ValueError("group and category totals must match")
    remaining = list(category_totals)
    output: list[list[int]] = []
    for group_index, group_total in enumerate(group_totals):
        if group_index == len(group_totals) - 1:
            row = remaining.copy()
        elif group_total == 0:
            row = [0] * len(remaining)
        else:
            row = allocate_counts(group_total, remaining)
            overflow = 0
            for index, value in enumerate(row):
                if value > remaining[index]:
                    overflow += value - remaining[index]
                    row[index] = remaining[index]
            while overflow:
                index = max(
                    (i for i in range(len(row)) if row[i] < remaining[i]),
                    key=lambda i: (remaining[i] - row[i], -i),
                )
                amount = min(overflow, remaining[index] - row[index])
                row[index] += amount
                overflow -= amount
        if sum(row) != group_total:
            raise RuntimeError("category distribution failed to preserve a group total")
        remaining = [remaining[i] - row[i] for i in range(len(remaining))]
        output.append(row)
    if any(remaining):
        raise RuntimeError("category distribution failed to exhaust totals")
    return output


def feasible_side_type_pairs(
    side_totals: Sequence[int],
    type_totals: Sequence[int],
    allowed: Sequence[Sequence[bool]],
) -> list[list[int]]:
    """Find an exact 3x3 side/type transportation table under legality masks."""
    if len(side_totals) != 3 or len(type_totals) != 3 or len(allowed) != 3:
        raise ValueError("side/type dimensions must be 3")
    if sum(side_totals) != sum(type_totals):
        raise ValueError("side and type totals must match")
    remaining = list(type_totals)
    result = [[0] * 3 for _ in range(3)]

    def solve(side: int) -> bool:
        if side == 3:
            return not any(remaining)
        total = side_totals[side]
        options = [index for index in range(3) if allowed[side][index]]
        if not options:
            return total == 0 and solve(side + 1)

        def fill(option_index: int, left: int) -> bool:
            if option_index == len(options) - 1:
                note_type = options[option_index]
                if left > remaining[note_type]:
                    return False
                result[side][note_type] = left
                remaining[note_type] -= left
                success = solve(side + 1)
                remaining[note_type] += left
                if not success:
                    result[side][note_type] = 0
                return success
            note_type = options[option_index]
            minimum = max(0, left - sum(remaining[item] for item in options[option_index + 1 :]))
            maximum = min(left, remaining[note_type])
            for amount in range(maximum, minimum - 1, -1):
                result[side][note_type] = amount
                remaining[note_type] -= amount
                if fill(option_index + 1, left - amount):
                    return True
                remaining[note_type] += amount
            result[side][note_type] = 0
            return False

        return fill(0, total)

    if not solve(0):
        raise ValueError("requested side/type budgets are incompatible with Region constraints")
    return result


def balanced_side_type_pairs(
    side_totals: Sequence[int],
    type_totals: Sequence[int],
    allowed: Sequence[Sequence[bool]],
    weights: Sequence[Sequence[float]] | None = None,
) -> list[list[int]]:
    """Build a balanced integer transportation table under exact margins.

    The legacy feasibility solver intentionally returns the first valid table, which can
    concentrate an entire note type on one side. Iterative proportional fitting keeps the
    joint table close to the supplied soft weights, then the feasibility solver assigns the
    small integer remainder exactly.
    """
    feasible_side_type_pairs(side_totals, type_totals, allowed)
    if weights is None:
        weights = [[1.0] * 3 for _ in range(3)]
    if len(weights) != 3 or any(len(row) != 3 for row in weights):
        raise ValueError("side/type weight dimensions must be 3")
    if any(value < 0 or not math.isfinite(value) for row in weights for value in row):
        raise ValueError("side/type weights must be finite and non-negative")

    fractional = [
        [max(1e-9, float(weights[side][note_type])) if allowed[side][note_type] else 0.0 for note_type in range(3)]
        for side in range(3)
    ]
    for _ in range(200):
        for side in range(3):
            current = sum(fractional[side])
            if side_totals[side] and current <= 0:
                raise ValueError("positive side total has no weighted legal type")
            scale = side_totals[side] / current if current else 0.0
            fractional[side] = [value * scale for value in fractional[side]]
        for note_type in range(3):
            current = sum(fractional[side][note_type] for side in range(3))
            if type_totals[note_type] and current <= 0:
                raise ValueError("positive type total has no weighted legal side")
            scale = type_totals[note_type] / current if current else 0.0
            for side in range(3):
                fractional[side][note_type] *= scale

    result = [[math.floor(fractional[side][note_type] + 1e-9) for note_type in range(3)] for side in range(3)]
    remaining_sides = [side_totals[side] - sum(result[side]) for side in range(3)]
    remaining_types = [
        type_totals[note_type] - sum(result[side][note_type] for side in range(3))
        for note_type in range(3)
    ]
    remainder = feasible_side_type_pairs(remaining_sides, remaining_types, allowed)
    return [
        [result[side][note_type] + remainder[side][note_type] for note_type in range(3)]
        for side in range(3)
    ]
