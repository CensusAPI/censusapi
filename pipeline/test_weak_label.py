"""Weak-labelling tests.

Everything here runs on a **synthetic** ED: a page image we draw ourselves from
the layout template's own rule fractions, plus the committed synthetic fixture
``pipeline/ground_truth/familysearch-fixture-il-53-51.json``. No network, no
FamilySearch data, and no dependency on the gitignored ``data/raw/`` imagery --
the same split ``pipeline/test_registration.py`` already uses, for the same
reason: a fresh checkout (and a Builder's worktree) has no scans in it.

Drawing the page rather than downloading one also means the expected geometry is
*known*: a black block is painted into exactly the cells the fixture addresses,
so a crop that lands on the wrong cell is visibly blank.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

from pipeline import grading as grading_mod
from pipeline import layout as layout_mod
from pipeline import ocr as ocr_mod
from pipeline import tier1 as tier1_mod
from pipeline import weak_label as weak_label_mod

FIXTURE = os.path.join(grading_mod.GROUND_TRUTH_DIR, "familysearch-fixture-il-53-51.json")

ROLL = "m-t0627-00837"
FRAME = "01077"
#: The same frame as :data:`FRAME`, spelled the way the index/filename split
#: happens to spell it. Frame ids are zero-padded inconsistently, so pages are
#: keyed on the canonical form -- an index row saying ``"1077"`` and one saying
#: ``"01077"`` address one scan and must land in one group.
CANONICAL_FRAME = "1077"
SIDE = "B"
SCHEDULE = f"{ROLL}-{FRAME}.jpg"
#: A second schedule frame that carries no printed grid at all, so registration
#: must refuse it. Registration failure has to surface as a reported page, not a
#: crash and not a page cropped from an unregistered image.
UNGRIDDED_FRAME = "01099"
UNGRIDDED = f"{ROLL}-{UNGRIDDED_FRAME}.jpg"
#: In the manifest but not a population schedule -- an expectation can never
#: legitimately address it.
MAP_SHEET = f"{ROLL}-01071.jpg"

#: Big enough that the ~8px registration tolerance is small next to a row pitch
#: (a 1400px-tall page aliases by most of a row), small enough to draw fast.
PAGE_SIZE = (3600, 2700)

SHA_SCHEDULE = "1" * 64
SHA_UNGRIDDED = "2" * 64


def _have(module: str) -> bool:
    try:
        __import__(module)
    except ImportError:
        return False
    return True


HAVE_IMAGING = _have("PIL") and _have("numpy")
IMAGING_REASON = "needs Pillow and numpy"


def fixture_expectations():
    """Load the fixture through the production FamilySearch source.

    Deliberately not ``json.load`` + a test-only parser: an operator following
    ``FamilySearchIndexSource.MANUAL_STEPS`` points ``--index`` at a file and
    this class reads it, so the fixture must exercise that path.
    """
    return grading_mod.FamilySearchIndexSource(path=FIXTURE).expectations()


def synthetic_page(layout: dict, side: str, inked=()):
    """A drawable stand-in for a 1940 frame: every printed rule, plus ink.

    The rules are drawn at the template's own fractional positions, which is
    what lets ``register_page`` fit the grid; the ink blocks stand in for
    enumerator handwriting in the cells the index addresses.
    """
    from PIL import Image, ImageDraw

    width, height = PAGE_SIZE
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    for fraction in layout_mod.main_rule_fractions(layout):
        x = int(round(fraction * width))
        draw.line([(x, 0), (x, height - 1)], fill=0, width=3)
    for fraction in layout_mod.row_rule_fractions(layout, side):
        y = int(round(fraction * height))
        draw.line([(0, y), (width - 1, y)], fill=0, width=3)
    for line, column_name in inked:
        x0, y0, x1, y1 = layout_mod.cell_box(layout, line, column_name)
        px0, px1 = x0 * width, x1 * width
        py0, py1 = y0 * height, y1 * height
        pad_x, pad_y = 0.25 * (px1 - px0), 0.15 * (py1 - py0)
        draw.rectangle([px0 + pad_x, py0 + pad_y, px1 - pad_x, py1 - pad_y], fill=0)
    return image


def dark_fraction(image, box) -> float:
    """Share of a pixel box that is ink. Cheap proxy for "something is written here"."""
    import numpy

    array = numpy.asarray(image.convert("L").crop(box))
    return float((array < 128).mean())


# --------------------------------------------------------------------------- #
# Pure logic -- no imaging, no fixture imagery
# --------------------------------------------------------------------------- #


class FixtureTests(unittest.TestCase):
    """The committed fixture is the shape the production source expects."""

    def test_fixture_is_marked_fabricated(self) -> None:
        with open(FIXTURE, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        self.assertEqual("censusapi/ground-truth/v1", data["schema"])
        self.assertEqual("familysearch-index", data["source"])
        self.assertIn("FABRICATED", data["source_detail"])

    def test_fixture_loads_through_the_production_source(self) -> None:
        source = grading_mod.FamilySearchIndexSource(path=FIXTURE)
        self.assertTrue(source.available())
        expectations = source.expectations()
        self.assertTrue(expectations)
        self.assertEqual({ROLL}, {e.roll for e in expectations})
        self.assertEqual({FRAME}, {e.frame for e in expectations})
        self.assertEqual({45, 46, 47}, {e.line for e in expectations})

    def test_fixture_yields_both_cell_and_name_component_kinds(self) -> None:
        """Both kinds must be present or the exclusion test proves nothing."""
        kinds = {e.kind for e in fixture_expectations()}
        self.assertEqual({"cell", "surname", "given"}, kinds)


class HelperTests(unittest.TestCase):
    def test_tsv_safe_collapses_whitespace(self) -> None:
        # A tab in a label would shift every later column of labels.tsv.
        self.assertEqual("Zollinger, Lee W", weak_label_mod.tsv_safe("Zollinger,\tLee\nW "))
        self.assertEqual("", weak_label_mod.tsv_safe(None))
        self.assertEqual("", weak_label_mod.tsv_safe("   "))

    def test_manifest_index_keys_by_roll_and_frame(self) -> None:
        manifest = {
            "images": [
                {"filename": SCHEDULE, "kind": "schedule", "sha256": SHA_SCHEDULE},
                {"filename": MAP_SHEET, "kind": "map"},
            ]
        }
        index = weak_label_mod.index_manifest_images(manifest)
        self.assertEqual([(ROLL, CANONICAL_FRAME)], list(index))  # zero-padding normalised
        self.assertEqual(SHA_SCHEDULE, index[(ROLL, CANONICAL_FRAME)]["sha256"])

    def test_name_components_are_partitioned_out_before_any_page_work(self) -> None:
        """Skipping happens before grouping, so no page is registered for them."""
        skipped: list = []
        pages = weak_label_mod._group_by_page(fixture_expectations(), skipped)
        self.assertEqual([(ROLL, CANONICAL_FRAME)], list(pages))
        self.assertTrue(skipped)
        self.assertEqual(
            {weak_label_mod.NAME_COMPONENT}, {item.code for item in skipped}
        )
        self.assertEqual({"surname", "given"}, {item.expectation.kind for item in skipped})
        self.assertTrue(all(e.kind == "cell" for e in pages[(ROLL, CANONICAL_FRAME)]))

    def test_frame_spellings_of_one_page_collapse_to_one_group(self) -> None:
        """``"01077"`` and ``"1077"`` are one scan, so they are one page.

        Grouping on the raw spelling gave each its own registration pass and its
        own duplicate-guard dict, so the same cell could be labelled twice --
        two differently-named crops of one picture, carrying two labels.
        """
        skipped: list = []
        pages = weak_label_mod._group_by_page(
            [
                grading_mod.Expectation(
                    roll=ROLL, frame=FRAME, line=45, column_name="name", expected="Fictional, Ada B"
                ),
                grading_mod.Expectation(
                    roll=ROLL, frame=CANONICAL_FRAME, line=45, column_name="name",
                    expected="Fictitious, Ada B",
                ),
            ],
            skipped,
        )
        self.assertEqual([(ROLL, CANONICAL_FRAME)], list(pages))
        self.assertEqual(2, len(pages[(ROLL, CANONICAL_FRAME)]))
        self.assertEqual([], skipped)

    def test_distinct_frames_are_not_merged_by_normalisation(self) -> None:
        """Normalising spelling variants must not fuse two different pages."""
        skipped: list = []
        pages = weak_label_mod._group_by_page(
            [
                grading_mod.Expectation(
                    roll=ROLL, frame=FRAME, line=45, column_name="name", expected="Fictional, Ada B"
                ),
                grading_mod.Expectation(
                    roll=ROLL, frame=UNGRIDDED_FRAME, line=45, column_name="name",
                    expected="Other, Page B",
                ),
            ],
            skipped,
        )
        self.assertEqual([(ROLL, "1077"), (ROLL, "1099")], sorted(pages))
        self.assertEqual([], skipped)


# --------------------------------------------------------------------------- #
# Alignment, on a page we drew
# --------------------------------------------------------------------------- #


@unittest.skipUnless(HAVE_IMAGING, IMAGING_REASON)
class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PIL import Image

        cls.layout = layout_mod.load_layout()
        cls.tmp = tempfile.mkdtemp(prefix="weak-label-")
        cls.image_dir = os.path.join(cls.tmp, "images")
        os.makedirs(cls.image_dir)

        cls.expectations = fixture_expectations()
        cls.cell_expectations = [e for e in cls.expectations if e.kind == "cell"]
        inked = [(e.line, e.column_name) for e in cls.cell_expectations]
        cls.page = synthetic_page(cls.layout, SIDE, inked=inked)
        cls.page.save(os.path.join(cls.image_dir, SCHEDULE), quality=95)
        # No printed grid: register_page must refuse this one.
        Image.new("L", (1200, 900), 255).save(os.path.join(cls.image_dir, UNGRIDDED))

        cls.manifest = {
            "schema": "censusapi/ed-image-manifest/v1",
            "census_year": 1940,
            "state": "il",
            "ed": "53-51",
            "county": "Livingston County",
            "county_slug": "livingston-county",
            "local_root": os.path.relpath(cls.image_dir, weak_label_mod.REPO_ROOT),
            "images": [
                {"filename": MAP_SHEET, "kind": "map", "sha256": "0" * 64},
                {"filename": SCHEDULE, "kind": "schedule", "sha256": SHA_SCHEDULE},
                {"filename": UNGRIDDED, "kind": "schedule", "sha256": SHA_UNGRIDDED},
            ],
        }
        cls.manifest_path = os.path.join(cls.tmp, "manifest.json")
        with open(cls.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(cls.manifest, handle)

        cls.out_dir = os.path.join(cls.tmp, "out")
        cls.result = weak_label_mod.align_expectations_to_crops(
            cls.expectations,
            cls.manifest,
            cls.layout,
            image_dir=cls.image_dir,
            out_dir=cls.out_dir,
            engine=ocr_mod.NullEngine(),
            source_name="familysearch-index",
            run_id="testrun00001",
            generated_at="2026-07-30T00:00:00Z",
            expected_side=SIDE,
        )
        # Keyed on the canonical frame: pages are grouped on the normalised id.
        cls.registration = cls.result.registrations[(ROLL, CANONICAL_FRAME)]

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def align(self, expectations, **kwargs):
        """One more alignment pass into its own output directory."""
        options = dict(
            image_dir=self.image_dir,
            out_dir=tempfile.mkdtemp(dir=self.tmp),
            engine=ocr_mod.NullEngine(),
            source_name="familysearch-index",
            run_id="testrun00001",
            expected_side=SIDE,
        )
        options.update(kwargs)
        return weak_label_mod.align_expectations_to_crops(
            expectations, self.manifest, self.layout, **options
        )

    def expectation(self, **kwargs) -> grading_mod.Expectation:
        defaults = dict(
            roll=ROLL, frame=FRAME, line=45, column_name="name", expected="Fictional, Ada B"
        )
        defaults.update(kwargs)
        return grading_mod.Expectation(**defaults)

    # --- normal alignment --------------------------------------------------

    def test_one_pair_per_cell_expectation(self) -> None:
        self.assertEqual(len(self.cell_expectations), len(self.result.labels))
        self.assertEqual(
            [(e.line, e.column_name, e.expected) for e in self.cell_expectations],
            [(l.line, l.column_name, l.label) for l in self.result.labels],
        )

    def test_page_is_registered_once_not_once_per_expectation(self) -> None:
        self.assertEqual(1, self.result.pages_attempted)
        self.assertEqual(1, self.result.pages_registered)
        self.assertEqual(SIDE, self.registration.side)

    def test_crop_box_is_the_registered_padded_cell_box(self) -> None:
        """The alignment claim, checked against the geometry it must reproduce."""
        for label in self.result.labels:
            frac_box = layout_mod.cell_box(self.layout, label.line, label.column_name)
            expected = self.registration.padded_box(frac_box, tier1_mod.PAD_X, tier1_mod.PAD_Y)
            self.assertEqual(expected, label.crop_box, label.cell_id)

    def test_cell_ids_match_the_layout_enumeration(self) -> None:
        """A weak label must be joinable to the Parquet cell it labels."""
        by_id = {c.cell_id: c for c in layout_mod.enumerate_cells(self.layout, SIDE)}
        for label in self.result.labels:
            self.assertIn(label.cell_id, by_id)
            cell = by_id[label.cell_id]
            self.assertEqual(cell.line, label.line)
            self.assertEqual(cell.column_id, label.column_id)

    def test_consecutive_lines_are_one_row_pitch_apart(self) -> None:
        """Guards the off-by-one row error registration.py calls the worst failure."""
        boxes = {
            label.line: label.crop_box
            for label in self.result.labels
            if label.column_name == "name"
        }
        self.assertEqual({45, 46, 47}, set(boxes))
        pitch = self.registration.row_pitch_px
        self.assertAlmostEqual(pitch, boxes[46][1] - boxes[45][1], delta=2.0)
        self.assertAlmostEqual(pitch, boxes[47][1] - boxes[46][1], delta=2.0)

    def test_crops_land_on_the_cell_that_was_written_in(self) -> None:
        """The crop shows the ink drawn in that cell; a neighbour's does not."""
        name_labels = [l for l in self.result.labels if l.column_name == "name"]
        self.assertEqual(3, len(name_labels))
        for label in name_labels:
            path = os.path.join(self.out_dir, label.crop_path)
            self.assertTrue(os.path.exists(path), path)
            self.assertGreater(dark_fraction(self.page, label.crop_box), 0.30, label.cell_id)
        # Line 50 is on the same page and the same column but was never written
        # in, so its crop is bare paper plus the printed rules that bound it.
        blank_box = self.registration.padded_box(
            layout_mod.cell_box(self.layout, 50, "name"), tier1_mod.PAD_X, tier1_mod.PAD_Y
        )
        self.assertLess(dark_fraction(self.page, blank_box), 0.20)

    # --- provenance --------------------------------------------------------

    def test_every_provenance_field_is_populated(self) -> None:
        label = self.result.labels[0]
        self.assertEqual(SHA_SCHEDULE, label.image_sha256)  # from the manifest, not recomputed
        self.assertEqual(self.layout["layout_version"], label.layout_version)
        self.assertEqual(self.registration.method, label.registration_method)
        self.assertEqual("familysearch-index", label.source_name)
        self.assertEqual("testrun00001", label.run_id)
        self.assertEqual("2026-07-30T00:00:00Z", label.generated_at)
        self.assertEqual(SCHEDULE, label.image_filename)
        self.assertEqual("53-51", label.ed)
        self.assertEqual("il", label.state)
        self.assertEqual(SIDE, label.side)
        self.assertEqual("cell", label.kind)
        json.dumps(label.as_dict())  # must not raise

    # --- exclusions and refusals ------------------------------------------

    def test_surname_and_given_are_skipped_not_cropped(self) -> None:
        """One crop cannot be both "Fictional" and "Ada B"."""
        self.assertEqual({"cell"}, {l.kind for l in self.result.labels})
        skipped = self.result.skipped_with(weak_label_mod.NAME_COMPONENT)
        self.assertEqual(
            {e.kind for e in self.expectations if e.kind != "cell"},
            {"surname", "given"},
        )
        self.assertEqual(
            len([e for e in self.expectations if e.kind != "cell"]), len(skipped)
        )
        # and the name cell itself is still labelled once, with the whole cell text
        name_labels = [l for l in self.result.labels if l.line == 45 and l.column_name == "name"]
        self.assertEqual(["Fictional, Ada B"], [l.label for l in name_labels])

    def test_missing_frame_is_reported_not_dropped(self) -> None:
        result = self.align([self.expectation(frame="09999")])
        self.assertEqual([], result.labels)
        skipped = result.skipped_with(weak_label_mod.MISSING_FRAME)
        self.assertEqual(1, len(skipped))
        self.assertIn("9999", skipped[0].reason)  # reported in canonical spelling
        self.assertIn("fetch_1940_ed.py", skipped[0].reason)
        # ...while the record keeps the spelling the extract actually used, so
        # the offending row can still be found in the operator's file.
        self.assertEqual("09999", skipped[0].as_dict()["frame"])

    def test_missing_column_is_reported_not_dropped(self) -> None:
        result = self.align([self.expectation(column_name="occupation_of_dragons")])
        self.assertEqual([], result.labels)
        skipped = result.skipped_with(weak_label_mod.MISSING_COLUMN)
        self.assertEqual(1, len(skipped))
        self.assertIn("occupation_of_dragons", skipped[0].reason)

    def test_supplementary_column_on_an_unsampled_line_is_reported(self) -> None:
        """Columns 35-50 are only asked of two lines per side."""
        result = self.align([self.expectation(column_name="fathers_birthplace", expected="Ohio")])
        self.assertEqual([], result.labels)
        self.assertEqual(1, len(result.skipped_with(weak_label_mod.MISSING_COLUMN)))

    def test_office_use_and_printed_columns_are_reported_not_cropped(self) -> None:
        result = self.align(
            [
                self.expectation(column_name="code_relationship", expected="03"),
                self.expectation(column_name="line_number_left", expected="45"),
            ]
        )
        self.assertEqual([], result.labels)
        skipped = result.skipped_with(weak_label_mod.NOT_TRANSCRIBED)
        self.assertEqual(2, len(skipped))
        self.assertEqual(
            {layout_mod.OFFICE_USE, layout_mod.PRINTED},
            {item.reason.split("'")[-2] for item in skipped},
        )

    def test_side_mismatch_is_reported_not_cropped_from_the_wrong_half(self) -> None:
        """Line 5 is side A; the page registered as side B."""
        result = self.align([self.expectation(line=5, expected="Somebody Else")])
        self.assertEqual([], result.labels)
        skipped = result.skipped_with(weak_label_mod.SIDE_MISMATCH)
        self.assertEqual(1, len(skipped))
        self.assertIn("side A", skipped[0].reason)
        self.assertIn("side B", skipped[0].reason)

    def test_unknown_line_is_reported(self) -> None:
        result = self.align([self.expectation(line=99)])
        self.assertEqual([], result.labels)
        self.assertEqual(1, len(result.skipped_with(weak_label_mod.UNKNOWN_LINE)))

    def test_empty_label_is_reported(self) -> None:
        result = self.align([self.expectation(expected="   ")])
        self.assertEqual([], result.labels)
        self.assertEqual(1, len(result.skipped_with(weak_label_mod.EMPTY_LABEL)))

    def test_unregisterable_page_is_reported_as_a_failed_page(self) -> None:
        """Never crop from an unregistered page -- report the whole sheet."""
        expectations = [
            self.expectation(frame=UNGRIDDED_FRAME),
            self.expectation(frame=UNGRIDDED_FRAME, column_name="sex", expected="F"),
        ]
        result = self.align(expectations)
        self.assertEqual([], result.labels)
        self.assertEqual(1, result.pages_attempted)
        self.assertEqual(0, result.pages_registered)
        self.assertEqual(1, len(result.failed_pages))
        self.assertEqual(UNGRIDDED, result.failed_pages[0][0])
        skipped = result.skipped_with(weak_label_mod.REGISTRATION_FAILED)
        self.assertEqual(2, len(skipped))
        self.assertIn("registration failed", skipped[0].reason)

    def test_missing_image_file_is_reported(self) -> None:
        manifest = json.loads(json.dumps(self.manifest))
        manifest["images"].append(
            {"filename": f"{ROLL}-01234.jpg", "kind": "schedule", "sha256": "3" * 64}
        )
        result = weak_label_mod.align_expectations_to_crops(
            [self.expectation(frame="01234")],
            manifest,
            self.layout,
            image_dir=self.image_dir,
            out_dir=tempfile.mkdtemp(dir=self.tmp),
            engine=ocr_mod.NullEngine(),
            expected_side=SIDE,
        )
        self.assertEqual([], result.labels)
        self.assertEqual(1, len(result.skipped_with(weak_label_mod.MISSING_IMAGE)))

    def test_a_second_value_for_the_same_cell_is_reported(self) -> None:
        """Two labels on one image is the collision this module exists to avoid."""
        result = self.align(
            [self.expectation(), self.expectation(expected="Fictitious, Ada B")]
        )
        self.assertEqual(1, len(result.labels))
        self.assertEqual("Fictional, Ada B", result.labels[0].label)
        skipped = result.skipped_with(weak_label_mod.DUPLICATE_CELL)
        self.assertEqual(1, len(skipped))
        self.assertIn("Fictitious, Ada B", skipped[0].reason)

    def test_a_second_value_spelled_with_a_different_frame_id_is_reported(self) -> None:
        """The duplicate guard keys on the canonical frame, not the spelling.

        ``"01077"`` and ``"1077"`` are the same scan. Grouped on the raw
        spelling they became two pages, each with its own empty ``labelled``
        dict, so this collision went unreported *and* wrote two differently
        named crops of one picture carrying two different labels -- worse than
        a missed skip, because both looked like valid training pairs.
        """
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        result = self.align(
            [
                self.expectation(frame=FRAME),
                self.expectation(frame=CANONICAL_FRAME, expected="Fictitious, Ada B"),
            ],
            out_dir=out_dir,
        )
        # One page registered, not one per spelling.
        self.assertEqual(1, result.pages_attempted)
        self.assertEqual([(ROLL, CANONICAL_FRAME)], list(result.registrations))
        # One label, one skip -- and one crop file on disk.
        self.assertEqual(1, len(result.labels))
        self.assertEqual("Fictional, Ada B", result.labels[0].label)
        self.assertEqual(CANONICAL_FRAME, result.labels[0].frame)
        skipped = result.skipped_with(weak_label_mod.DUPLICATE_CELL)
        self.assertEqual(1, len(skipped))
        self.assertIn("Fictitious, Ada B", skipped[0].reason)
        crops = os.listdir(os.path.join(out_dir, weak_label_mod.CROPS_DIRNAME))
        self.assertEqual([os.path.basename(result.labels[0].crop_path)], crops)

    def test_no_expectation_is_ever_silently_dropped(self) -> None:
        self.assertEqual(
            len(self.expectations), len(self.result.labels) + len(self.result.skipped)
        )
        self.assertTrue(all(item.code in weak_label_mod.SKIP_CODES for item in self.result.skipped))
        self.assertTrue(all(item.reason for item in self.result.skipped))

    # --- artifacts ---------------------------------------------------------

    def test_written_artifacts_line_up_row_for_row(self) -> None:
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        written = weak_label_mod.write_outputs(self.result, out_dir)
        pairs = weak_label_mod.read_labels_tsv(written["labels"])
        self.assertEqual(len(self.result.labels), len(pairs))
        with open(written["provenance"], "r", encoding="utf-8") as handle:
            provenance = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(len(pairs), len(provenance))
        for (crop_path, text), record, label in zip(pairs, provenance, self.result.labels):
            self.assertEqual(label.crop_path, crop_path)
            self.assertEqual(label.label, text)
            self.assertEqual(crop_path, record["crop_path"])
            self.assertEqual(text, record["text"])
            self.assertEqual(weak_label_mod.SCHEMA, record["schema"])
        with open(written["skipped"], "r", encoding="utf-8") as handle:
            skipped = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(len(self.result.skipped), len(skipped))

    def test_tsv_rows_are_exactly_two_columns(self) -> None:
        """CENSUS-HWR reads ``path\\ttext``; a stray tab would corrupt every row."""
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        written = weak_label_mod.write_outputs(self.result, out_dir)
        with open(written["labels"], "r", encoding="utf-8") as handle:
            for row in handle:
                self.assertEqual(2, len(row.rstrip("\n").split("\t")), row)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


@unittest.skipUnless(HAVE_IMAGING, IMAGING_REASON)
class CliTests(unittest.TestCase):
    """``python -m pipeline.weak_label`` end to end on the committed fixture."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()
        cls.tmp = tempfile.mkdtemp(prefix="weak-label-cli-")
        cls.image_dir = os.path.join(cls.tmp, "images")
        os.makedirs(cls.image_dir)
        expectations = fixture_expectations()
        page = synthetic_page(
            cls.layout, SIDE, inked=[(e.line, e.column_name) for e in expectations if e.kind == "cell"]
        )
        page.save(os.path.join(cls.image_dir, SCHEDULE), quality=95)
        cls.manifest_path = os.path.join(cls.tmp, "manifest.json")
        with open(cls.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema": "censusapi/ed-image-manifest/v1",
                    "state": "il",
                    "ed": "53-51",
                    "county": "Livingston County",
                    "local_root": os.path.relpath(cls.image_dir, weak_label_mod.REPO_ROOT),
                    "images": [
                        {"filename": SCHEDULE, "kind": "schedule", "sha256": SHA_SCHEDULE}
                    ],
                },
                handle,
            )
        cls.out_dir = os.path.join(cls.tmp, "out")
        cls.stdout = io.StringIO()
        with contextlib.redirect_stdout(cls.stdout):
            cls.status = weak_label_mod.main(
                [
                    "--manifest", cls.manifest_path,
                    "--layout", layout_mod.DEFAULT_LAYOUT,
                    "--index", FIXTURE,
                    "--out-dir", cls.out_dir,
                    "--image-dir", cls.image_dir,
                    "--side", SIDE,
                    "--tier1", "null",
                    "--run-id", "clirun000001",
                    "--verbose",
                ]
            )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_exits_clean(self) -> None:
        self.assertEqual(0, self.status, self.stdout.getvalue())

    def test_writes_both_required_artifacts_plus_the_crops(self) -> None:
        pairs = weak_label_mod.read_labels_tsv(
            os.path.join(self.out_dir, weak_label_mod.LABELS_TSV)
        )
        self.assertTrue(pairs)
        for crop_path, text in pairs:
            self.assertTrue(text)
            self.assertTrue(os.path.exists(os.path.join(self.out_dir, crop_path)), crop_path)
        provenance_path = os.path.join(self.out_dir, weak_label_mod.PROVENANCE_JSONL)
        with open(provenance_path, "r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(len(pairs), len(records))
        self.assertEqual({"clirun000001"}, {r["run_id"] for r in records})
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, weak_label_mod.SKIPPED_JSONL)))

    def test_reports_the_skipped_name_components(self) -> None:
        output = self.stdout.getvalue()
        self.assertIn(weak_label_mod.NAME_COMPONENT, output)

    def test_an_empty_extract_is_a_no_op_not_a_failure(self) -> None:
        """Zero rows in, zero labels out, exit 0 -- nothing failed to align.

        Distinct from "rows existed and every one of them failed" (exit 1): an
        ED the operator has no index coverage for is a legitimate no-op, and a
        non-zero exit there makes a batch runner treat a well-formed empty ED
        as a broken run.
        """
        index_path = os.path.join(self.tmp, "empty-extract.json")
        with open(index_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema": "censusapi/ground-truth/v1",
                    "source": "familysearch-index",
                    "source_detail": "FABRICATED TEST DATA -- an extract with no rows.",
                    "state": "il",
                    "ed": "53-51",
                    "households": [],
                },
                handle,
            )
        out_dir = os.path.join(self.tmp, "empty-out")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = weak_label_mod.main(
                [
                    "--manifest", self.manifest_path,
                    "--layout", layout_mod.DEFAULT_LAYOUT,
                    "--index", index_path,
                    "--out-dir", out_dir,
                    "--image-dir", self.image_dir,
                    "--tier1", "null",
                ]
            )
        self.assertEqual(0, status, stdout.getvalue() + stderr.getvalue())
        # An explicit zero-labels report, on stdout, and *not* the failure line.
        output = stdout.getvalue()
        self.assertIn("labelled crops : 0", output)
        self.assertIn("0 expectation(s)", output)
        self.assertNotIn("no (crop, label) pairs were produced", output)
        self.assertNotIn("no (crop, label) pairs were produced", stderr.getvalue())
        # All three artifacts are still written, empty, so a consumer never has
        # to guess whether a missing file means "no labels" or "the run died".
        for name in (
            weak_label_mod.LABELS_TSV,
            weak_label_mod.PROVENANCE_JSONL,
            weak_label_mod.SKIPPED_JSONL,
        ):
            path = os.path.join(out_dir, name)
            self.assertTrue(os.path.exists(path), path)
            with open(path, "r", encoding="utf-8") as handle:
                self.assertEqual("", handle.read())

    def test_a_non_empty_extract_that_aligns_nothing_still_fails(self) -> None:
        """Rows in, no labels out, exit 1 -- that is a real problem.

        The exit-0 branch above keys on the *input* count, not the output
        count, so every shape of "the extract had rows but none of them became
        a training pair" keeps failing loudly: a wrong-ED extract (below), and
        equally an extract of nothing but surname/given components, which is
        far more likely a wrong-schema file than a legitimately empty ED.
        """
        index_path = os.path.join(self.tmp, "wrong-ed.json")
        with open(index_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema": "censusapi/ground-truth/v1",
                    "source": "familysearch-index",
                    "source_detail": "FABRICATED TEST DATA -- rows for a frame we do not hold.",
                    "state": "il",
                    "ed": "53-51",
                    "households": [
                        {
                            "roll": ROLL,
                            "frame": "09999",
                            "side": SIDE,
                            "people": [{"line": 45, "sex": "F", "age": "41"}],
                        }
                    ],
                },
                handle,
            )
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = weak_label_mod.main(
                [
                    "--manifest", self.manifest_path,
                    "--layout", layout_mod.DEFAULT_LAYOUT,
                    "--index", index_path,
                    "--out-dir", os.path.join(self.tmp, "wrong-ed-out"),
                    "--image-dir", self.image_dir,
                    "--tier1", "null",
                ]
            )
        self.assertEqual(1, status, stdout.getvalue() + stderr.getvalue())
        self.assertIn("2 expectation(s) from the index", stdout.getvalue())
        self.assertIn("no (crop, label) pairs were produced", stderr.getvalue())

    def test_missing_index_prints_the_manual_operator_steps(self) -> None:
        """No index, no scraping: the operator gets MANUAL_STEPS, not a fetch."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            status = weak_label_mod.main(
                [
                    "--manifest", self.manifest_path,
                    "--index", os.path.join(self.tmp, "does-not-exist.json"),
                    "--out-dir", os.path.join(self.tmp, "unused"),
                ]
            )
        self.assertEqual(2, status)
        self.assertIn("login-walled", stderr.getvalue())
        self.assertIn("Re-run with --grading-source familysearch", stderr.getvalue())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
