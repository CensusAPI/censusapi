#!/usr/bin/env python3
"""Offline unit tests for scripts/overlay_template.py and templates/1940/layout.json.

Stdlib ``unittest`` only. No network, and no Pillow required for the schema and
geometry tests -- the handful of tests that actually rasterize an image are
skipped unless both Pillow and the sample imagery are present locally::

    python3 scripts/test_overlay_template.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import overlay_template as mod  # noqa: E402

LAYOUT_PATH = mod.DEFAULT_LAYOUT


def committed_layout() -> dict:
    with open(LAYOUT_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


@contextlib.contextmanager
def quiet():
    """Swallow the tools' progress/error printing so test output stays readable."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


try:  # pragma: no cover - environment dependent
    from PIL import Image  # noqa: F401
    HAVE_PILLOW = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_PILLOW = False

HAVE_SAMPLE = os.path.exists(mod.DEFAULT_IMAGE)
NEEDS_RENDER = unittest.skipUnless(
    HAVE_PILLOW and HAVE_SAMPLE,
    "needs Pillow (scripts/requirements.txt) and the sample page "
    "(python3 scripts/fetch_1940_ed.py)",
)


# --------------------------------------------------------------------------- #
# The committed template must be valid
# --------------------------------------------------------------------------- #


class CommittedLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = committed_layout()

    def test_committed_layout_validates(self):
        self.assertEqual(mod.validate_layout(self.layout), [])

    def test_load_layout_accepts_the_committed_file(self):
        loaded = mod.load_layout(LAYOUT_PATH)
        self.assertEqual(loaded["schema"], mod.SCHEMA)

    def test_layout_version_is_set_and_dotted_numeric(self):
        version = self.layout["layout_version"]
        self.assertIsInstance(version, str)
        self.assertTrue(version)
        self.assertTrue(all(part.isdigit() for part in version.split(".")), version)

    def test_census_year_and_side_structure(self):
        self.assertEqual(self.layout["census_year"], 1940)
        self.assertEqual(sorted(self.layout["sides"]), ["A", "B"])
        self.assertEqual(self.layout["sides"]["A"]["first_line"], 1)
        self.assertEqual(self.layout["sides"]["A"]["last_line"], 40)
        self.assertEqual(self.layout["sides"]["B"]["first_line"], 41)
        self.assertEqual(self.layout["sides"]["B"]["last_line"], 80)

    def test_each_side_has_exactly_40_rows_with_contiguous_line_numbers(self):
        for side, first in (("A", 1), ("B", 41)):
            rows = self.layout["rows"][side]
            self.assertEqual(len(rows), 40, f"side {side}")
            self.assertEqual([r["line"] for r in rows], list(range(first, first + 40)))
            for previous, current in zip(rows, rows[1:]):
                self.assertAlmostEqual(previous["y1"], current["y0"], places=4)

    def test_all_bounds_are_fractions_in_unit_range(self):
        for pool in ("columns", "supplementary_columns"):
            for column in self.layout[pool]:
                for edge in ("x0", "x1"):
                    self.assertGreaterEqual(column[edge], 0.0, column["id"])
                    self.assertLessEqual(column[edge], 1.0, column["id"])
                self.assertLess(column["x0"], column["x1"], column["id"])
        for side in ("A", "B"):
            for row in self.layout["rows"][side] + self.layout["supplementary_rows"][side]:
                self.assertGreaterEqual(row["y0"], 0.0)
                self.assertLessEqual(row["y1"], 1.0)
                self.assertLess(row["y0"], row["y1"])

    def test_columns_are_ordered_and_do_not_overlap(self):
        for pool in ("columns", "supplementary_columns"):
            columns = self.layout[pool]
            for previous, current in zip(columns, columns[1:]):
                self.assertLessEqual(
                    previous["x1"], current["x0"] + 1e-9,
                    f"{pool}: {previous['id']} overlaps {current['id']}",
                )
                self.assertAlmostEqual(
                    previous["x1"], current["x0"], places=5,
                    msg=f"{pool}: gap between {previous['id']} and {current['id']}",
                )

    def test_all_1940_form_columns_are_present(self):
        main = [c["column"] for c in self.layout["columns"] if c["column"] is not None]
        supp = [c["column"] for c in self.layout["supplementary_columns"] if c["column"] is not None]
        self.assertEqual(main, list(range(1, 35)), "main grid must carry columns 1-34")
        self.assertEqual(supp, list(range(35, 51)), "supplementary block must carry columns 35-50")
        self.assertEqual(self.layout["form"]["main_grid_column_count"], 34)
        self.assertEqual(self.layout["form"]["supplementary_column_count"], 16)

    def test_every_column_has_a_label_and_a_declared_type(self):
        for pool in ("columns", "supplementary_columns"):
            for column in self.layout[pool]:
                self.assertTrue(column["label"].strip(), column["id"])
                self.assertIn(column["type"], self.layout["column_types"], column["id"])
                for flag in column["flags"]:
                    self.assertIn(flag, self.layout["column_flags"], column["id"])

    def test_code_letters_are_unique_and_cover_a_to_z(self):
        letters = [
            c["code_letter"]
            for pool in ("columns", "supplementary_columns")
            for c in self.layout[pool]
            if c["code_letter"]
        ]
        self.assertEqual(len(letters), len(set(letters)), "duplicated code letters")
        self.assertEqual(sorted(letters), [chr(o) for o in range(ord("A"), ord("Z") + 1)])

    def test_ditto_prone_and_single_mark_columns_are_flagged(self):
        flags = {
            flag
            for pool in ("columns", "supplementary_columns")
            for c in self.layout[pool]
            for flag in c["flags"]
        }
        self.assertIn("ditto_prone", flags)
        self.assertIn("single_mark", flags)
        self.assertIn("office_use", flags)
        by_name = {c["name"]: c for c in self.layout["columns"]}
        # Place-of-birth and 1935-residence are the columns enumerators dittoed most.
        for name in ("place_of_birth", "residence_1935_county", "residence_1935_state"):
            self.assertIn("ditto_prone", by_name[name]["flags"], name)
        # The yes/no answers are the checkbox equivalent on this form.
        for name in ("lives_on_farm", "at_work_for_pay", "other_income_50_plus"):
            self.assertIn("single_mark", by_name[name]["flags"], name)

    def test_sub_cells_tile_their_parent_column(self):
        found = 0
        for pool in ("columns", "supplementary_columns"):
            for column in self.layout[pool]:
                subs = column.get("sub_cells")
                if not subs:
                    continue
                found += 1
                self.assertAlmostEqual(subs[0]["x0"], column["x0"], places=5, msg=column["id"])
                self.assertAlmostEqual(subs[-1]["x1"], column["x1"], places=5, msg=column["id"])
                for previous, current in zip(subs, subs[1:]):
                    self.assertAlmostEqual(previous["x1"], current["x0"], places=5, msg=column["id"])
        self.assertGreater(found, 0, "the multi-box CODE cells should declare sub_cells")

    def test_zones_are_present_and_ordered_down_the_page(self):
        zones = self.layout["zones"]
        for name in ("page_header", "column_header", "main_grid", "supplementary_block", "footer_notes"):
            self.assertIn(name, zones)
        order = ["page_header", "column_header", "main_grid", "supplementary_block", "footer_notes"]
        tops = [zones[name]["bounds"]["y0"] for name in order]
        self.assertEqual(tops, sorted(tops), "zones must run top-to-bottom down the page")

    def test_supplementary_block_is_modelled_separately_from_the_main_row_grid(self):
        main = self.layout["zones"]["main_grid"]["bounds"]
        supp = self.layout["zones"]["supplementary_block"]["bounds"]
        self.assertGreaterEqual(supp["y0"], main["y1"] - 1e-9)
        # Its columns are its own geometry, not a slice of the main grid.
        main_edges = {c["x0"] for c in self.layout["columns"]}
        supp_edges = {c["x0"] for c in self.layout["supplementary_columns"]}
        self.assertGreater(len(supp_edges - main_edges), 10)
        for side in ("A", "B"):
            rows = self.layout["supplementary_rows"][side]
            self.assertEqual(len(rows), 2, f"side {side}: two sampled lines per side")
            self.assertEqual(
                [r["line"] for r in rows], self.layout["sides"][side]["supplementary_lines"]
            )

    def test_sampled_lines_fall_inside_their_side(self):
        for side, spec in self.layout["sides"].items():
            for line in spec["supplementary_lines"]:
                self.assertGreaterEqual(line, spec["first_line"], side)
                self.assertLessEqual(line, spec["last_line"], side)

    def test_page_header_declares_the_fields_tier1_needs(self):
        fields = {f["id"] for f in self.layout["zones"]["page_header"]["fields"]}
        for required in ("state", "county", "enumeration_district_no", "sheet_no", "enumerator_name"):
            self.assertIn(required, fields)

    def test_calibration_records_which_page_the_bounds_came_from(self):
        reference = self.layout["calibration"]["reference_image"]
        self.assertEqual(reference["roll"], "m-t0627-00837")
        self.assertEqual(reference["frame"], "01077")
        self.assertIn(reference["side"], ("A", "B"))
        self.assertGreater(reference["width_px"], 0)
        self.assertGreater(reference["height_px"], 0)

    def test_ids_and_code_letters_are_filename_safe_selectors(self):
        for pool in ("columns", "supplementary_columns"):
            for column in self.layout[pool]:
                self.assertRegex(column["id"], r"\A[A-Za-z0-9_]+\Z")
                if column["code_letter"]:
                    self.assertRegex(column["code_letter"], r"\A[A-Za-z0-9_]+\Z", column["id"])

    def test_registration_anchors_match_the_table_outline(self):
        registration = self.layout["registration"]
        self.assertAlmostEqual(
            registration["x_left"], self.layout["zones"]["main_grid"]["bounds"]["x0"], places=5
        )
        self.assertAlmostEqual(
            registration["x_right"], self.layout["zones"]["main_grid"]["bounds"]["x1"], places=5
        )
        self.assertLess(registration["x_left"], registration["x_right"])
        self.assertLess(registration["y_top"], registration["y_bottom"])


# --------------------------------------------------------------------------- #
# The validator must actually reject broken templates
# --------------------------------------------------------------------------- #


class ValidatorRejectsTest(unittest.TestCase):
    """Each mutation must produce at least one error.

    Without these, a validator that always returns ``[]`` would pass every test
    above -- so these are the tests that make the schema check load-bearing.
    """

    def setUp(self):
        self.layout = committed_layout()

    def assertRejected(self, mutate, needle: str = ""):
        layout = copy.deepcopy(self.layout)
        mutate(layout)
        errors = mod.validate_layout(layout)
        self.assertTrue(errors, "mutation should have been rejected")
        if needle:
            self.assertTrue(
                any(needle in error for error in errors),
                f"expected an error mentioning {needle!r}, got {errors}",
            )

    def test_rejects_wrong_schema(self):
        self.assertRejected(lambda l: l.__setitem__("schema", "nope"), "schema")

    def test_rejects_missing_layout_version(self):
        self.assertRejected(lambda l: l.pop("layout_version"), "layout_version")

    def test_rejects_non_numeric_layout_version(self):
        self.assertRejected(lambda l: l.__setitem__("layout_version", "v1-beta"), "layout_version")

    def test_rejects_wrong_census_year(self):
        self.assertRejected(lambda l: l.__setitem__("census_year", 1950), "census_year")

    def test_rejects_pixel_units(self):
        self.assertRejected(lambda l: l["coordinates"].__setitem__("units", "px"), "fraction")

    def test_rejects_out_of_range_bound(self):
        self.assertRejected(lambda l: l["columns"][3].__setitem__("x1", 1.4), "[0,1]")

    def test_rejects_negative_bound(self):
        self.assertRejected(lambda l: l["columns"][0].__setitem__("x0", -0.01), "[0,1]")

    def test_rejects_inverted_column(self):
        def mutate(layout):
            column = layout["columns"][5]
            column["x0"], column["x1"] = column["x1"], column["x0"]
        self.assertRejected(mutate, "must be <")

    def test_rejects_overlapping_columns(self):
        self.assertRejected(
            lambda l: l["columns"][7].__setitem__("x0", l["columns"][6]["x0"]), "overlaps"
        )

    def test_rejects_gap_between_columns(self):
        def mutate(layout):
            layout["columns"][9]["x1"] -= 0.01
        self.assertRejected(mutate, "gap")

    def test_rejects_out_of_order_columns(self):
        self.assertRejected(lambda l: l["columns"].reverse(), "overlaps")

    def test_rejects_a_missing_form_column(self):
        self.assertRejected(lambda l: l["columns"].pop(20), "numbered columns")

    def test_rejects_missing_supplementary_column(self):
        self.assertRejected(lambda l: l["supplementary_columns"].pop(2), "numbered columns")

    def test_rejects_39_rows(self):
        self.assertRejected(lambda l: l["rows"]["B"].pop(), "exactly 40")

    def test_rejects_41_rows(self):
        def mutate(layout):
            layout["rows"]["A"].append(copy.deepcopy(layout["rows"]["A"][-1]))
        self.assertRejected(mutate, "exactly 40")

    def test_rejects_non_contiguous_rows(self):
        self.assertRejected(lambda l: l["rows"]["A"][10].__setitem__("y0", 0.9), "continue from")

    def test_rejects_rows_outside_the_grid_zone(self):
        self.assertRejected(lambda l: l["rows"]["A"][0].__setitem__("y0", 0.01), "above its zone")

    def test_rejects_wrong_line_numbering(self):
        self.assertRejected(lambda l: l["rows"]["B"][0].__setitem__("line", 1), "line numbers")

    def test_rejects_a_missing_side(self):
        self.assertRejected(lambda l: l["sides"].pop("A"), "sides must describe")

    def test_rejects_sampled_line_outside_its_side(self):
        self.assertRejected(
            lambda l: l["sides"]["B"].__setitem__("supplementary_lines", [3, 68]), "outside this side"
        )

    def test_rejects_supplementary_block_overlapping_the_main_grid(self):
        self.assertRejected(
            lambda l: l["zones"]["supplementary_block"]["bounds"].__setitem__("y0", 0.5),
            "distinct sub-region",
        )

    def test_rejects_undeclared_column_type(self):
        self.assertRejected(lambda l: l["columns"][7].__setitem__("type", "handwriting"), "column_types")

    def test_rejects_undeclared_flag(self):
        self.assertRejected(lambda l: l["columns"][7]["flags"].append("spicy"), "undeclared flag")

    def test_rejects_duplicate_column_id(self):
        self.assertRejected(
            lambda l: l["columns"][8].__setitem__("id", l["columns"][7]["id"]), "duplicated"
        )

    def test_rejects_a_column_id_containing_a_path_separator(self):
        # ids are interpolated into --cell output filenames, so the schema is
        # the layer that keeps them free of path separators and traversal.
        self.assertRejected(
            lambda l: l["columns"][8].__setitem__("id", "main_07/name"), "[A-Za-z0-9_]+"
        )

    def test_rejects_a_column_id_containing_dot_dot(self):
        self.assertRejected(
            lambda l: l["supplementary_columns"][0].__setitem__("id", "../../etc/passwd"),
            "[A-Za-z0-9_]+",
        )

    def test_rejects_a_code_letter_that_is_not_filename_safe(self):
        def mutate(layout):
            for column in layout["supplementary_columns"]:
                if column["code_letter"]:
                    column["code_letter"] = "../G"
                    return
        self.assertRejected(mutate, "code_letter")

    def test_rejects_a_cell_that_is_both_numbered_and_lettered(self):
        self.assertRejected(lambda l: l["columns"][1].__setitem__("code_letter", "Q"), "not both")

    def test_rejects_sub_cells_that_do_not_tile_the_parent(self):
        def mutate(layout):
            for column in layout["columns"]:
                if column.get("sub_cells"):
                    column["sub_cells"][-1]["x1"] -= 0.01
                    return
        self.assertRejected(mutate, "sub_cells")

    def test_rejects_missing_zone(self):
        self.assertRejected(lambda l: l["zones"].pop("supplementary_block"), "supplementary_block")

    def test_rejects_missing_registration_anchors(self):
        self.assertRejected(lambda l: l.pop("registration"), "registration")

    def test_rejects_inverted_registration_anchors(self):
        self.assertRejected(
            lambda l: l["registration"].__setitem__("x_left", 0.99), "x_left must be <"
        )

    def test_rejects_missing_calibration_reference(self):
        self.assertRejected(lambda l: l["calibration"].pop("reference_image"), "reference_image")

    def test_rejects_a_non_object_layout(self):
        self.assertTrue(mod.validate_layout(["not", "a", "dict"]))


# --------------------------------------------------------------------------- #
# Loading errors are actionable, not stack traces
# --------------------------------------------------------------------------- #


class LoadLayoutErrorTest(unittest.TestCase):
    def test_missing_file_raises_layout_error(self):
        with self.assertRaises(mod.LayoutError) as caught:
            mod.load_layout(os.path.join(tempfile.gettempdir(), "definitely-not-here.json"))
        self.assertIn("not found", str(caught.exception))

    def test_invalid_json_raises_layout_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "layout.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            with self.assertRaises(mod.LayoutError) as caught:
                mod.load_layout(path)
            self.assertIn("not valid JSON", str(caught.exception))

    def test_schema_violations_are_listed_in_the_error(self):
        layout = committed_layout()
        layout["census_year"] = 1930
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "layout.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(layout, handle)
            with self.assertRaises(mod.LayoutError) as caught:
                mod.load_layout(path)
            self.assertIn("census_year", str(caught.exception))

    def test_cli_reports_a_bad_layout_without_crashing(self):
        path = os.path.join(tempfile.gettempdir(), "definitely-not-here.json")
        with quiet():
            self.assertEqual(mod.main(["--layout", path, "--validate-only"]), 2)

    def test_cli_validate_only_succeeds_on_the_committed_template(self):
        with quiet():
            self.assertEqual(mod.main(["--validate-only"]), 0)


# --------------------------------------------------------------------------- #
# Cell addressing
# --------------------------------------------------------------------------- #


class CellGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = mod.load_layout(LAYOUT_PATH)

    def test_side_for_line(self):
        self.assertEqual(mod.side_for_line(self.layout, 1), "A")
        self.assertEqual(mod.side_for_line(self.layout, 40), "A")
        self.assertEqual(mod.side_for_line(self.layout, 41), "B")
        self.assertEqual(mod.side_for_line(self.layout, 80), "B")

    def test_side_for_line_rejects_lines_off_the_sheet(self):
        for line in (0, 81, 1000):
            with self.assertRaises(mod.LayoutError):
                mod.side_for_line(self.layout, line)

    def test_find_column_by_number_letter_and_name(self):
        self.assertEqual(mod.find_column(self.layout, "7")["name"], "name")
        self.assertEqual(mod.find_column(self.layout, 7)["name"], "name")
        self.assertEqual(mod.find_column(self.layout, "name")["column"], 7)
        self.assertEqual(mod.find_column(self.layout, "a")["type"], "code")
        self.assertEqual(mod.find_column(self.layout, "36")["name"], "fathers_birthplace")

    def test_find_column_rejects_unknown_selectors(self):
        for selector in ("99", "nonexistent_column", "&&"):
            with self.assertRaises(mod.LayoutError):
                mod.find_column(self.layout, selector)

    def test_cell_box_combines_the_column_and_the_row(self):
        column = mod.find_column(self.layout, "7")
        row = [r for r in self.layout["rows"]["B"] if r["line"] == 42][0]
        self.assertEqual(
            mod.cell_box(self.layout, 42, "7"), (column["x0"], row["y0"], column["x1"], row["y1"])
        )

    def test_cell_box_uses_the_supplementary_rows_for_columns_35_to_50(self):
        box = mod.cell_box(self.layout, 55, "36")
        supp_bounds = self.layout["zones"]["supplementary_block"]["bounds"]
        self.assertGreaterEqual(box[1], supp_bounds["y0"])
        self.assertLessEqual(box[3], supp_bounds["y1"])

    def test_cell_box_rejects_a_supplementary_column_on_an_unsampled_line(self):
        with self.assertRaises(mod.LayoutError) as caught:
            mod.cell_box(self.layout, 42, "36")
        self.assertIn("only asked on lines", str(caught.exception))

    def test_cell_box_uses_the_supplementary_rows_for_unnumbered_code_columns(self):
        # Column "G" is a supplementary CODE box with "column": null -- classifying
        # by number would pair its x range with a main-grid row's y range.
        box = mod.cell_box(self.layout, 55, "G")
        supp_bounds = self.layout["zones"]["supplementary_block"]["bounds"]
        supp_row = [r for r in self.layout["supplementary_rows"]["B"] if r["line"] == 55][0]
        self.assertGreaterEqual(box[1], supp_bounds["y0"])
        self.assertLessEqual(box[3], supp_bounds["y1"])
        self.assertEqual((box[1], box[3]), (supp_row["y0"], supp_row["y1"]))

    def test_cell_box_rejects_an_unnumbered_code_column_on_an_unsampled_line(self):
        with self.assertRaises(mod.LayoutError) as caught:
            mod.cell_box(self.layout, 42, "G")
        self.assertIn("only asked on lines", str(caught.exception))

    def test_find_column_reports_which_pool_the_match_came_from(self):
        for selector in ("7", "name", "A"):
            column, supplementary = mod.find_column(self.layout, selector, want_pool=True)
            self.assertFalse(supplementary, selector)
            self.assertIn(column, self.layout["columns"])
        for selector in ("36", "G", "Z", "supp_line_line_number_left"):
            column, supplementary = mod.find_column(self.layout, selector, want_pool=True)
            self.assertTrue(supplementary, selector)
            self.assertIn(column, self.layout["supplementary_columns"])

    # --- name-collision precedence (documented in find_column's docstring) --- #
    #
    # Three supplementary entries share a ``name`` with a main-grid column. The
    # lookup searches the main pool first, so those names always resolve to the
    # main grid and the supplementary entries are reachable only by ``id``.
    # That is the intended behaviour; these tests pin it so a future reordering
    # of ``pools`` (or a template edit that changes the collision set) fails
    # loudly instead of silently returning a different strip.
    COLLIDING_NAMES = {
        "name": ("main_07_name", "supp_35_name"),
        "line_number_left": ("main_line_line_number_left", "supp_line_line_number_left"),
        "line_number_right": ("main_line_line_number_right", "supp_line_line_number_right"),
    }

    def test_the_documented_collision_set_is_the_whole_collision_set(self):
        main_names = {c["name"] for c in self.layout["columns"]}
        collisions = {
            c["name"] for c in self.layout["supplementary_columns"] if c["name"] in main_names
        }
        self.assertEqual(
            collisions, set(self.COLLIDING_NAMES),
            "find_column's docstring enumerates the colliding names -- update both together",
        )

    def test_name_lookups_prefer_the_main_grid_on_a_collision(self):
        for selector, (main_id, supp_id) in self.COLLIDING_NAMES.items():
            column, supplementary = mod.find_column(self.layout, selector, want_pool=True)
            self.assertFalse(supplementary, selector)
            self.assertEqual(column["id"], main_id, selector)
            self.assertNotEqual(column["id"], supp_id, selector)
            self.assertIn(column, self.layout["columns"], selector)

    def test_colliding_supplementary_entries_are_reachable_by_id(self):
        for selector, (main_id, supp_id) in self.COLLIDING_NAMES.items():
            column, supplementary = mod.find_column(self.layout, supp_id, want_pool=True)
            self.assertTrue(supplementary, supp_id)
            self.assertEqual(column["id"], supp_id)
            self.assertEqual(column["name"], selector)
            self.assertIn(column, self.layout["supplementary_columns"], supp_id)
            # ...and the main-grid twin stays addressable by its own id.
            self.assertEqual(mod.find_column(self.layout, main_id)["id"], main_id)

    def test_colliding_names_address_main_grid_cells_not_supplementary_ones(self):
        # The geometric consequence: `--cell 55:name` crops the main grid's
        # column 7 on line 55, not the sampled-line block's column 35.
        supp_bounds = self.layout["zones"]["supplementary_block"]["bounds"]
        main_row = [r for r in self.layout["rows"]["B"] if r["line"] == 55][0]
        supp_row = [r for r in self.layout["supplementary_rows"]["B"] if r["line"] == 55][0]
        for selector, (_, supp_id) in self.COLLIDING_NAMES.items():
            x0, y0, x1, y1 = mod.cell_box(self.layout, 55, selector)
            self.assertEqual((y0, y1), (main_row["y0"], main_row["y1"]), selector)
            self.assertLessEqual(y1, supp_bounds["y0"] + 1e-9, selector)
            sx0, sy0, sx1, sy1 = mod.cell_box(self.layout, 55, supp_id)
            self.assertEqual((sy0, sy1), (supp_row["y0"], supp_row["y1"]), supp_id)
            self.assertNotEqual((x0, y0, x1, y1), (sx0, sy0, sx1, sy1), selector)

    def test_numbers_and_code_letters_never_collide_across_pools(self):
        # Only *name* lookups are ambiguous; that is what makes `id` the fix.
        for key in ("column", "code_letter"):
            main = {c[key] for c in self.layout["columns"] if c[key] is not None}
            supp = {c[key] for c in self.layout["supplementary_columns"] if c[key] is not None}
            self.assertEqual(main & supp, set(), key)

    @staticmethod
    def _supplementary_selectors(column):
        """Every way a supplementary entry can be addressed unambiguously.

        22 of the 38 entries have ``"column": null`` -- the 20 code letters G-Z
        (addressable by letter or id) and the two margin line-number strips
        (whose ``name`` collides with the main grid, so only ``id`` is unique).
        """
        selectors = [column["id"]]
        if column["column"] is not None:
            selectors.append(str(column["column"]))
        if column["code_letter"]:
            selectors.append(column["code_letter"])
        return selectors

    def test_every_cell_of_every_line_resolves(self):
        main_bounds = self.layout["zones"]["main_grid"]["bounds"]
        supp_bounds = self.layout["zones"]["supplementary_block"]["bounds"]
        for side, spec in self.layout["sides"].items():
            for line in range(spec["first_line"], spec["last_line"] + 1):
                for column in self.layout["columns"]:
                    x0, y0, x1, y1 = mod.cell_box(self.layout, line, column["name"])
                    self.assertLess(x0, x1)
                    self.assertLess(y0, y1)
                    self.assertGreaterEqual(y0, main_bounds["y0"])
                    self.assertLessEqual(y1, main_bounds["y1"])
            sampled = spec["supplementary_lines"]
            supp_rows = {r["line"]: r for r in self.layout["supplementary_rows"][side]}
            for line in sampled:
                row = supp_rows[line]
                for column in self.layout["supplementary_columns"]:
                    for selector in self._supplementary_selectors(column):
                        where = f"line {line} col {selector}"
                        x0, y0, x1, y1 = mod.cell_box(self.layout, line, selector)
                        self.assertLess(x0, x1, where)
                        self.assertLess(y0, y1, where)
                        # The y range must come from the supplementary row, never
                        # from the 40-line main grid.
                        self.assertEqual((y0, y1), (row["y0"], row["y1"]), where)
                        self.assertGreaterEqual(y0, supp_bounds["y0"], where)
                        self.assertLessEqual(y1, supp_bounds["y1"], where)
                        self.assertEqual((x0, x1), (column["x0"], column["x1"]), where)

    def test_no_supplementary_cell_resolves_on_an_unsampled_line(self):
        for side, spec in self.layout["sides"].items():
            sampled = set(spec["supplementary_lines"])
            for line in range(spec["first_line"], spec["last_line"] + 1):
                if line in sampled:
                    continue
                for column in self.layout["supplementary_columns"]:
                    for selector in self._supplementary_selectors(column):
                        with self.assertRaises(mod.LayoutError, msg=f"line {line} col {selector}"):
                            mod.cell_box(self.layout, line, selector)


class TransformTest(unittest.TestCase):
    def test_unregistered_transform_is_plain_scaling(self):
        transform = mod.Transform(7160, 5372)
        self.assertFalse(transform.registered)
        self.assertEqual(transform.x(0.5), 3580)
        self.assertEqual(transform.y(0.0), 0)
        self.assertIn("no registration", transform.describe())

    def test_registered_transform_maps_anchors_onto_detected_rules(self):
        layout_anchors = {"x_left": 0.05, "x_right": 0.95, "y_top": 0.10, "y_bottom": 0.90}
        # This page's rules sit 100px right of, and 3% wider than, the template.
        anchors = {"x_left": 600.0, "x_right": 6600.0, "y_top": 500.0, "y_bottom": 4900.0}
        transform = mod.Transform(7000, 5000, anchors, layout_anchors)
        self.assertTrue(transform.registered)
        self.assertEqual(transform.x(0.05), 600)
        self.assertEqual(transform.x(0.95), 6600)
        self.assertEqual(transform.y(0.10), 500)
        self.assertEqual(transform.y(0.90), 4900)
        self.assertIn("registered", transform.describe())


# --------------------------------------------------------------------------- #
# Missing-image handling (no Pillow, no imagery needed)
# --------------------------------------------------------------------------- #


class MissingImageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = mod.load_layout(LAYOUT_PATH)

    def test_overlay_on_a_missing_image_exits_with_a_pointer_to_the_fetch_script(self):
        missing = os.path.join(tempfile.gettempdir(), "no-such-frame.jpg")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit) as caught, quiet():
                mod.render_overlay(self.layout, missing, os.path.join(directory, "out.png"))
        message = str(caught.exception)
        self.assertIn("not found", message)
        self.assertIn("fetch_1940_ed.py", message)
        self.assertNotIn("Traceback", message)

    def test_cell_crop_on_a_missing_image_exits_with_the_same_hint(self):
        missing = os.path.join(tempfile.gettempdir(), "no-such-frame.jpg")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit) as caught, quiet():
                mod.render_cell(self.layout, missing, 42, "7", os.path.join(directory, "cell.png"))
        self.assertIn("fetch_1940_ed.py", str(caught.exception))

    def test_cli_reports_a_missing_image_as_a_clean_error(self):
        missing = os.path.join(tempfile.gettempdir(), "no-such-frame.jpg")
        with self.assertRaises(SystemExit) as caught, quiet():
            mod.main(["--image", missing])
        self.assertIn("fetch_1940_ed.py", str(caught.exception))

    def test_region_and_cell_arguments_are_validated(self):
        import argparse

        for bad in ("0.1,0.2", "a,b,c,d", "0.9,0.1,0.2,0.5", "0.1,0.1,2.0,0.5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                mod._parse_region(bad)
        self.assertEqual(mod._parse_region("0.1,0.2,0.3,0.4"), [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(mod._parse_cell("42:7"), (42, "7"))
        for bad in ("42", "x:7"):
            with self.assertRaises(argparse.ArgumentTypeError):
                mod._parse_cell(bad)


# --------------------------------------------------------------------------- #
# Rendering against the real page (skipped without Pillow / imagery)
# --------------------------------------------------------------------------- #


@NEEDS_RENDER
class RenderAgainstRealPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = mod.load_layout(LAYOUT_PATH)

    def test_calibration_image_dimensions_match_the_template(self):
        from PIL import Image

        reference = self.layout["calibration"]["reference_image"]
        with Image.open(mod.DEFAULT_IMAGE) as image:
            self.assertEqual(image.size, (reference["width_px"], reference["height_px"]))

    def test_overlay_renders_to_a_png(self):
        with tempfile.TemporaryDirectory() as directory:
            out = os.path.join(directory, "overlay.png")
            with quiet():
                mod.render_overlay(self.layout, mod.DEFAULT_IMAGE, out, scale=0.12)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)

    def test_cell_crop_matches_the_template_geometry(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            out = os.path.join(directory, "cell.png")
            with quiet():
                mod.render_cell(self.layout, mod.DEFAULT_IMAGE, 42, "7", out, pad=0)
            with Image.open(out) as crop:
                x0, y0, x1, y1 = mod.cell_box(self.layout, 42, "7")
                reference = self.layout["calibration"]["reference_image"]
                self.assertEqual(crop.width, round(x1 * reference["width_px"]) - round(x0 * reference["width_px"]))
                self.assertEqual(crop.height, round(y1 * reference["height_px"]) - round(y0 * reference["height_px"]))

    def test_cell_crop_reports_the_side_the_line_resolved_to(self):
        buffer = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(buffer):
                mod.render_cell(
                    self.layout, mod.DEFAULT_IMAGE, 42, "7",
                    os.path.join(directory, "cell.png"),
                )
        self.assertIn("side B", buffer.getvalue())

    def test_detected_anchors_agree_with_the_template_on_the_calibration_page(self):
        """The measured bounds and the automatic detector must agree -- if they
        drift apart, one of the two is wrong."""
        from PIL import Image

        registration = self.layout["registration"]
        with Image.open(mod.DEFAULT_IMAGE) as image:
            anchors = mod.detect_anchors(image)
            width, height = image.size
        self.assertAlmostEqual(anchors["x_left"] / width, registration["x_left"], delta=0.004)
        self.assertAlmostEqual(anchors["x_right"] / width, registration["x_right"], delta=0.004)
        self.assertAlmostEqual(anchors["y_top"] / height, registration["y_top"], delta=0.006)

    def test_registration_is_a_no_op_on_the_calibration_page(self):
        from PIL import Image

        with Image.open(mod.DEFAULT_IMAGE) as image:
            transform = mod.build_transform(self.layout, image, register=True)
        self.assertTrue(transform.registered)
        self.assertAlmostEqual(transform.x_scale, 1.0, delta=0.01)
        self.assertLess(abs(transform.x_shift), 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
