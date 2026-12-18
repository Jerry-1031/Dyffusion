from __future__ import annotations

import unittest

from dyffusion.budgets import (
    balanced_side_type_pairs,
    distribute_categories,
    feasible_side_type_pairs,
    game_notes_to_event_types,
)


class BudgetTest(unittest.TestCase):
    def test_game_note_conversion_counts_hold_twice(self) -> None:
        tap, hold, chain = game_notes_to_event_types(100, (6, 2, 2))
        self.assertEqual(tap + 2 * hold + chain, 100)
        self.assertLess(abs(hold / (tap + hold + chain) - 0.2), 0.02)

    def test_category_distribution_preserves_both_margins(self) -> None:
        rows = distribute_categories((3, 5, 2), (4, 1, 5))
        self.assertEqual([sum(row) for row in rows], [3, 5, 2])
        self.assertEqual([sum(row[i] for row in rows) for i in range(3)], [4, 1, 5])

    def test_side_type_pair_table_respects_region_mask(self) -> None:
        allowed = (
            (True, True, True),
            (True, True, False),
            (False, False, True),
        )
        table = feasible_side_type_pairs((4, 3, 3), (4, 2, 4), allowed)
        self.assertEqual([sum(row) for row in table], [4, 3, 3])
        self.assertEqual([sum(row[i] for row in table) for i in range(3)], [4, 2, 4])
        self.assertTrue(all(not table[s][t] or allowed[s][t] for s in range(3) for t in range(3)))

    def test_balanced_pair_table_does_not_concentrate_holds_on_pad_side(self) -> None:
        allowed = (
            (True, True, True),
            (False, False, True),
            (True, True, False),
        )
        table = balanced_side_type_pairs((774, 367, 203), (690, 182, 472), allowed)
        self.assertEqual([sum(row) for row in table], [774, 367, 203])
        self.assertEqual([sum(row[i] for row in table) for i in range(3)], [690, 182, 472])
        self.assertGreater(table[0][1], 0)
        self.assertGreater(table[2][1], 0)

    def test_incompatible_region_budget_is_rejected(self) -> None:
        allowed = (
            (True, True, True),
            (True, True, False),
            (True, True, False),
        )
        with self.assertRaises(ValueError):
            feasible_side_type_pairs((0, 5, 5), (0, 0, 10), allowed)


if __name__ == "__main__":
    unittest.main()
