"""Person-row and household-assembly tests."""

from __future__ import annotations

import unittest
from typing import Dict, List, Optional

from pipeline import assemble as assemble_mod
from pipeline import layout as layout_mod
from pipeline import tier1 as tier1_mod

LAYOUT = layout_mod.load_layout()

#: Column name -> the CellRef column id, for the columns these tests write to.
COLUMN_IDS = {
    "household_visitation_number": "main_03_household_visitation_number",
    "name": "main_07_name",
    "relationship_to_head": "main_08_relationship_to_head",
    "sex": "main_09_sex",
    "age_at_last_birthday": "main_11_age_at_last_birthday",
}


def page(frame: str = "01077", side: str = "B") -> assemble_mod.PageContext:
    return assemble_mod.PageContext(
        filename=f"m-t0627-00837-{frame}.jpg",
        roll="m-t0627-00837",
        frame=frame,
        side=side,
        sha256="c" * 64,
        ed="53-51",
        state="il",
        county="Livingston County",
    )


def build(
    ctx: assemble_mod.PageContext,
    values: Dict[int, Dict[str, object]],
) -> List[assemble_mod.PersonRow]:
    """Make person rows for one page from ``{line: {column_name: (text, ink)}}``."""
    cells = layout_mod.enumerate_cells(LAYOUT, ctx.side)
    lines = layout_mod.lines_for_side(LAYOUT, ctx.side)
    reads: Dict[str, tier1_mod.CellRead] = {}
    for cell in cells:
        if cell.supplementary or cell.column_name not in COLUMN_IDS:
            continue
        spec = (values.get(cell.line) or {}).get(cell.column_name)
        if spec is None:
            reads[cell.cell_id] = tier1_mod.CellRead(
                cell.cell_id, "", 0.97, 1, "ink-gate:blank", ink_fraction=0.0
            )
            continue
        text, ink, confidence = spec
        reads[cell.cell_id] = tier1_mod.CellRead(
            cell.cell_id, text, confidence, 1,
            "ink-gate:blank" if ink == 0.0 else "tesseract:strip",
            ink_fraction=ink,
        )
    return assemble_mod.person_rows(ctx, cells, reads, lines=lines)


HIGH = 0.95
LOW = 0.2


class DittoTests(unittest.TestCase):
    def test_recognises_the_ditto_forms_enumerators_used(self) -> None:
        for token in ('"', "do", "do.", "-", "|", "  do.  "):
            self.assertTrue(assemble_mod.is_ditto(token), token)

    def test_real_values_are_not_ditto(self) -> None:
        for token in ("Zollinger", "57", "", None, "Head"):
            self.assertFalse(assemble_mod.is_ditto(token), token)


class PersonRowTests(unittest.TestCase):
    def test_every_line_gets_a_row_including_empty_ones(self) -> None:
        """Blank lines are kept: "nobody lived here" must be distinguishable
        from "the pipeline missed this line"."""
        rows = build(page(), {})
        self.assertEqual(40, len(rows))
        self.assertEqual(list(range(41, 81)), [r.line for r in rows])
        self.assertTrue(all(not r.occupied for r in rows))

    def test_occupancy_comes_from_ink_not_from_readable_text(self) -> None:
        """A name that could not be read is still a person on the paper."""
        rows = build(page(), {42: {"name": (None, 0.21, 0.0)}})
        row = next(r for r in rows if r.line == 42)
        self.assertTrue(row.occupied)
        self.assertIsNone(row.fields["name"])

    def test_person_id_is_the_citation_join_key(self) -> None:
        rows = build(page(frame="01077"), {})
        row = next(r for r in rows if r.line == 42)
        self.assertEqual("m-t0627-00837/01077/42", row.person_id)
        self.assertEqual("m-t0627-00837", row.roll)
        self.assertEqual("01077", row.frame)

    def test_household_marker_needs_a_real_stroke(self) -> None:
        below = assemble_mod.HOUSEHOLD_MARKER_INK_MIN / 2
        above = assemble_mod.HOUSEHOLD_MARKER_INK_MIN + 0.05
        rows = build(page(), {
            42: {"household_visitation_number": (None, above, 0.0), "name": ("A", 0.2, LOW)},
            43: {"household_visitation_number": (None, below, 0.0), "name": ("B", 0.2, LOW)},
        })
        by_line = {r.line: r for r in rows}
        self.assertTrue(by_line[42].household_marker)
        self.assertFalse(
            by_line[43].household_marker,
            "residual ink below the marker threshold must not invent a household",
        )

    def test_unsettled_household_number_read_is_discarded(self) -> None:
        """Structure must not be driven by an unsettled read.

        Unfiltered Tier-1 digit reads produced numbers like 0/1/4 at confidence
        0.0-0.3 and merged unrelated people from eight frames into one household.
        """
        rows = build(page(), {
            42: {
                "household_visitation_number": ("4", 0.2, LOW),
                "name": ("Zollinger", 0.2, LOW),
            },
        })
        row = next(r for r in rows if r.line == 42)
        self.assertIsNone(row.household_number)
        self.assertEqual("4", row.fields["household_number_cell"])

    def test_settled_household_number_read_is_kept(self) -> None:
        rows = build(page(), {
            42: {
                "household_visitation_number": ("48", 0.2, HIGH),
                "name": ("Zollinger", 0.2, LOW),
            },
        })
        row = next(r for r in rows if r.line == 42)
        self.assertEqual("48", row.household_number)

    def test_alias_does_not_collide_with_the_base_schema(self) -> None:
        aliases = {alias for _, alias in assemble_mod.PERSON_FIELDS}
        self.assertIn("household_number_cell", aliases)
        self.assertNotIn("household_number", aliases)


class HouseholdKeyTests(unittest.TestCase):
    def test_read_numbers_fill_down_the_household(self) -> None:
        rows = build(page(), {
            42: {"household_visitation_number": ("48", 0.2, HIGH), "name": ("Head", 0.2, LOW)},
            43: {"name": ("Wife", 0.2, LOW)},
            44: {"name": ("Hired", 0.2, LOW)},
            45: {"household_visitation_number": ("49", 0.2, HIGH), "name": ("Next", 0.2, LOW)},
        })
        assemble_mod.assign_household_keys(rows)
        by_line = {r.line: r for r in rows}
        self.assertEqual("48", by_line[42].household_number)
        self.assertEqual(assemble_mod.SOURCE_READ, by_line[42].household_number_source)
        for line in (43, 44):
            self.assertEqual("48", by_line[line].household_number)
            self.assertEqual(assemble_mod.SOURCE_FILLED_DOWN, by_line[line].household_number_source)
        self.assertEqual("49", by_line[45].household_number)

    def test_boundary_inference_when_the_number_is_unreadable(self) -> None:
        above = assemble_mod.HOUSEHOLD_MARKER_INK_MIN + 0.05
        rows = build(page(), {
            42: {"household_visitation_number": (None, above, 0.0), "name": ("Head", 0.2, LOW)},
            43: {"name": ("Wife", 0.2, LOW)},
            44: {"name": ("Hired", 0.2, LOW)},
            45: {"household_visitation_number": (None, above, 0.0), "name": ("Next", 0.2, LOW)},
            46: {"name": ("Spouse", 0.2, LOW)},
        })
        assemble_mod.assign_household_keys(rows)
        by_line = {r.line: r for r in rows}
        first = {by_line[line].household_key for line in (42, 43, 44)}
        second = {by_line[line].household_key for line in (45, 46)}
        self.assertEqual(1, len(first))
        self.assertEqual(1, len(second))
        self.assertNotEqual(first, second)
        self.assertTrue(next(iter(first)).startswith("seq"))
        for line in (42, 43, 44, 45, 46):
            self.assertEqual(
                assemble_mod.SOURCE_BOUNDARY, by_line[line].household_number_source
            )
            self.assertIsNone(by_line[line].household_number)

    def test_empty_lines_get_no_key(self) -> None:
        above = assemble_mod.HOUSEHOLD_MARKER_INK_MIN + 0.05
        rows = build(page(), {
            42: {"household_visitation_number": (None, above, 0.0), "name": ("Head", 0.2, LOW)},
        })
        assemble_mod.assign_household_keys(rows)
        by_line = {r.line: r for r in rows}
        self.assertIsNone(by_line[50].household_key)
        self.assertEqual(assemble_mod.SOURCE_EMPTY, by_line[50].household_number_source)


class HouseholdAssemblyTests(unittest.TestCase):
    def test_ground_truth_household_assembles(self) -> None:
        """ED 53-51, frame 01077, household 48, lines 42-44 (docs/phase0.md §6)."""
        rows = build(page(frame="01077"), {
            42: {
                "household_visitation_number": ("48", 0.2, HIGH),
                "name": ("Zollinger, Lee W", 0.2, LOW),
                "relationship_to_head": ("Head", 0.2, LOW),
                "sex": ("M", 0.2, HIGH),
                "age_at_last_birthday": ("57", 0.2, HIGH),
            },
            43: {
                "name": ("Alice M", 0.2, LOW),
                "relationship_to_head": ("Wife", 0.2, LOW),
                "sex": ("F", 0.2, HIGH),
                "age_at_last_birthday": ("53", 0.2, HIGH),
            },
            44: {
                "name": ("Gates, John", 0.2, LOW),
                "relationship_to_head": ("Hired man", 0.2, LOW),
                "sex": ("M", 0.2, HIGH),
                "age_at_last_birthday": ("24", 0.2, HIGH),
            },
        })
        assemble_mod.assign_household_keys(rows)
        households = assemble_mod.assemble_households("53-51", rows)
        self.assertEqual(1, len(households))
        household = households[0]
        self.assertEqual("48", household.household_number)
        self.assertEqual("53-51/hh48", household.household_id)
        self.assertEqual(3, household.person_count)
        self.assertEqual((42, 43, 44), household.lines)
        self.assertEqual(("01077",), household.frames)
        self.assertEqual("Zollinger, Lee W", household.head_name)
        self.assertFalse(household.spans_pages)
        self.assertEqual(assemble_mod.SOURCE_READ, household.key_source)

    def test_household_joins_across_a_page_break(self) -> None:
        """The assembler must not assume a household is contained on one sheet."""
        first = build(page(frame="01077"), {
            79: {"household_visitation_number": ("60", 0.2, HIGH), "name": ("Head", 0.2, LOW)},
            80: {"name": ("Wife", 0.2, LOW)},
        })
        second = build(page(frame="01078", side="A"), {
            1: {"household_visitation_number": ("60", 0.2, HIGH), "name": ("Son", 0.2, LOW)},
            2: {"household_visitation_number": ("61", 0.2, HIGH), "name": ("Next", 0.2, LOW)},
        })
        rows = list(first) + list(second)
        assemble_mod.assign_household_keys(rows)
        households = {h.household_number: h for h in assemble_mod.assemble_households("53-51", rows)}
        self.assertEqual(3, households["60"].person_count)
        self.assertTrue(households["60"].spans_pages)
        self.assertEqual(("01077", "01078"), households["60"].frames)
        self.assertFalse(households["61"].spans_pages)

    def test_head_is_preferred_as_the_household_name(self) -> None:
        rows = build(page(), {
            42: {
                "household_visitation_number": ("48", 0.2, HIGH),
                "name": ("Lodger", 0.2, LOW), "relationship_to_head": ("Lodger", 0.2, LOW),
            },
            43: {"name": ("The Head", 0.2, LOW), "relationship_to_head": ("Head", 0.2, LOW)},
        })
        assemble_mod.assign_household_keys(rows)
        households = assemble_mod.assemble_households("53-51", rows)
        self.assertEqual("The Head", households[0].head_name)

    def test_no_occupied_rows_gives_no_households(self) -> None:
        rows = build(page(), {})
        assemble_mod.assign_household_keys(rows)
        self.assertEqual([], assemble_mod.assemble_households("53-51", rows))

    def test_household_dict_is_serialisable(self) -> None:
        import json

        rows = build(page(), {
            42: {"household_visitation_number": ("48", 0.2, HIGH), "name": ("A", 0.2, LOW)},
        })
        assemble_mod.assign_household_keys(rows)
        household = assemble_mod.assemble_households("53-51", rows)[0]
        json.dumps(household.as_dict())
        json.dumps(rows[0].as_dict())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
