"""Cell enumeration and column-strategy tests. Stdlib only."""

from __future__ import annotations

import unittest

from pipeline import layout as layout_mod


class LayoutLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()

    def test_committed_template_validates(self) -> None:
        self.assertEqual([], layout_mod.validate_layout(self.layout))

    def test_reuses_overlay_template_addressing(self) -> None:
        # cell_box must be the same function scripts/overlay_template.py exposes,
        # not a reimplementation that could drift from it (issue #7).
        import overlay_template

        self.assertIs(layout_mod.cell_box, overlay_template.cell_box)
        self.assertIs(layout_mod.find_column, overlay_template.find_column)
        self.assertIs(layout_mod.side_for_line, overlay_template.side_for_line)


class StrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()

    def strategy(self, selector: str) -> str:
        return layout_mod.strategy_for(layout_mod.find_column(self.layout, selector))

    def test_office_use_columns_are_never_transcribed(self) -> None:
        for selector in ("A", "B", "C", "D", "E", "F", "K", "Z"):
            self.assertEqual(layout_mod.OFFICE_USE, self.strategy(selector), selector)

    def test_line_number_margins_are_printed_anchors(self) -> None:
        for column in layout_mod.line_number_columns(self.layout):
            self.assertEqual(layout_mod.PRINTED, layout_mod.strategy_for(column))
        self.assertEqual(2, len(layout_mod.line_number_columns(self.layout)))

    def test_single_mark_columns(self) -> None:
        for selector in ("4", "6", "9", "10", "12", "13", "20", "21", "30", "33"):
            self.assertEqual(layout_mod.SINGLE_MARK, self.strategy(selector), selector)

    def test_numeric_columns(self) -> None:
        for selector in ("3", "5", "11", "26", "31", "32", "34"):
            self.assertEqual(layout_mod.NUMERIC, self.strategy(selector), selector)

    def test_names_and_places_are_free_text(self) -> None:
        for selector in ("7", "8", "15", "17", "18", "19", "28", "29", "35", "36"):
            self.assertEqual(layout_mod.FREE_TEXT, self.strategy(selector), selector)

    def test_only_readable_strategies_are_read(self) -> None:
        self.assertNotIn(layout_mod.OFFICE_USE, layout_mod.READABLE_STRATEGIES)
        self.assertNotIn(layout_mod.PRINTED, layout_mod.READABLE_STRATEGIES)


class EnumerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()

    def test_both_sides_enumerate(self) -> None:
        for side in ("A", "B"):
            cells = layout_mod.enumerate_cells(self.layout, side)
            main = [c for c in cells if not c.supplementary]
            supplementary = [c for c in cells if c.supplementary]
            self.assertEqual(40 * len(self.layout["columns"]), len(main))
            self.assertEqual(2 * len(self.layout["supplementary_columns"]), len(supplementary))

    def test_supplementary_cells_only_on_the_two_sampled_lines(self) -> None:
        """The supplementary block is asked of two lines per side, not all 40."""
        for side, expected in (("A", {14, 29}), ("B", {55, 68})):
            cells = layout_mod.enumerate_cells(self.layout, side)
            lines = {c.line for c in cells if c.supplementary}
            self.assertEqual(expected, lines, side)

    def test_side_line_ranges_do_not_overlap(self) -> None:
        a = {c.line for c in layout_mod.enumerate_cells(self.layout, "A")}
        b = {c.line for c in layout_mod.enumerate_cells(self.layout, "B")}
        self.assertEqual(set(range(1, 41)), a)
        self.assertEqual(set(range(41, 81)), b)
        self.assertEqual(set(), a & b)

    def test_cell_ids_are_unique_and_stable(self) -> None:
        cells = layout_mod.enumerate_cells(self.layout, "B")
        ids = [c.cell_id for c in cells]
        self.assertEqual(len(ids), len(set(ids)))
        again = [c.cell_id for c in layout_mod.enumerate_cells(self.layout, "B")]
        self.assertEqual(ids, again)

    def test_boxes_agree_with_cell_box(self) -> None:
        """Enumeration must not drift from the overlay template's addressing API."""
        for cell in layout_mod.enumerate_cells(self.layout, "B"):
            expected = layout_mod.cell_box(self.layout, cell.line, cell.column_id)
            self.assertEqual(tuple(round(v, 6) for v in expected),
                             tuple(round(v, 6) for v in cell.box), cell.cell_id)

    def test_unknown_side_rejected(self) -> None:
        with self.assertRaises(layout_mod.LayoutError):
            layout_mod.enumerate_cells(self.layout, "C")

    def test_rule_fractions_are_sorted_and_bounded(self) -> None:
        x = layout_mod.main_rule_fractions(self.layout)
        self.assertEqual(sorted(x), x)
        self.assertTrue(all(0.0 < v < 1.0 for v in x))
        self.assertGreaterEqual(len(x), 40)

    def test_row_rule_fractions_include_the_phase_breaking_anchors(self) -> None:
        """A uniform row comb is phase-ambiguous; the outer rules break the tie."""
        rules = layout_mod.row_rule_fractions(self.layout, "B")
        registration = self.layout["registration"]
        self.assertIn(round(registration["y_top"], 6), rules)
        self.assertIn(round(registration["y_bottom"], 6), rules)
        supplementary = self.layout["supplementary_rows"]["B"]
        for row in supplementary:
            self.assertIn(round(row["y0"], 6), rules)

    def test_row_pitch_and_centres(self) -> None:
        centres = layout_mod.row_centres(self.layout, "A")
        self.assertEqual(40, len(centres))
        pitch = layout_mod.row_pitch(self.layout, "A")
        ordered = [centres[line] for line in sorted(centres)]
        deltas = [b - a for a, b in zip(ordered, ordered[1:])]
        for delta in deltas:
            self.assertAlmostEqual(pitch, delta, places=4)


class ColumnSelectionTests(unittest.TestCase):
    """Column-selective escalation (issue #93 / phase0.md §7.4 lever 2)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()
        cls.cells = layout_mod.enumerate_cells(cls.layout, "B")

    def cell(self, column_name: str):
        return next(c for c in self.cells if c.column_name == column_name)

    def test_all_is_the_default_and_means_no_restriction(self) -> None:
        self.assertIsNone(layout_mod.parse_column_selection(None))
        self.assertIsNone(layout_mod.parse_column_selection("all"))
        self.assertIsNone(layout_mod.parse_column_selection(""))

    def test_index_preset_resolves_to_the_named_columns(self) -> None:
        self.assertEqual(layout_mod.INDEX_COLUMNS, layout_mod.parse_column_selection("index"))
        for name in ("name", "relationship_to_head", "sex", "age_at_last_birthday"):
            self.assertIn(name, layout_mod.INDEX_COLUMNS)

    def test_custom_comma_list_is_parsed(self) -> None:
        self.assertEqual(
            ("sex", "age_at_last_birthday"),
            layout_mod.parse_column_selection("sex, age_at_last_birthday"),
        )

    def test_cell_in_selection_with_no_restriction(self) -> None:
        self.assertTrue(layout_mod.cell_in_selection(self.cell("occupation"), None))

    def test_cell_in_selection_honours_the_index_preset(self) -> None:
        columns = layout_mod.INDEX_COLUMNS
        self.assertTrue(layout_mod.cell_in_selection(self.cell("name"), columns))
        self.assertTrue(layout_mod.cell_in_selection(self.cell("sex"), columns))
        self.assertFalse(layout_mod.cell_in_selection(self.cell("occupation"), columns))
        self.assertFalse(layout_mod.cell_in_selection(self.cell("household_visitation_number"), columns))

    def test_index_column_cell_share_is_measured_not_asserted(self) -> None:
        """A real fraction computed from the committed layout, not a hand guess.

        phase0.md §7.4 describes this lever as "~25%"; the real form measures
        close to but not exactly that, which is the point -- a hand-typed
        constant cannot drift from the schema, but a computed one cannot
        silently disagree with it either.
        """
        share = layout_mod.index_column_cell_share(self.layout)
        self.assertGreater(share, 0.0)
        self.assertLess(share, 1.0)
        self.assertAlmostEqual(0.2313, share, places=3)

    def test_index_column_cell_share_agrees_across_sides(self) -> None:
        self.assertEqual(
            layout_mod.index_column_cell_share(self.layout, "A"),
            layout_mod.index_column_cell_share(self.layout, "B"),
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
