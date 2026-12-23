"""Tier-1 tests: OCR parsing, column-aware plausibility, ink gating, escalation."""

from __future__ import annotations

import importlib.util
import json
import unittest
from typing import List, Optional, Sequence

from pipeline import codes as codes_mod
from pipeline import layout as layout_mod
from pipeline import ocr as ocr_mod
from pipeline import tier1 as tier1_mod


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


HAVE_IMAGING = _have("numpy") and _have("PIL")
IMAGING_REASON = "needs numpy and Pillow"


def cell(selector: str, line: int = 42, side: str = "B") -> layout_mod.CellRef:
    layout = layout_mod.load_layout()
    return next(
        c
        for c in layout_mod.enumerate_cells(layout, side)
        if c.line == line
        and (
            str(c.column_number) == str(selector)
            or c.column_name == selector
            or c.code_letter == selector
        )
    )


class TsvParsingTests(unittest.TestCase):
    HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"

    def row(self, left, top, width, height, conf, text) -> str:
        return f"5\t1\t1\t1\t1\t1\t{left}\t{top}\t{width}\t{height}\t{conf}\t{text}"

    def test_parses_words(self) -> None:
        text = "\n".join([self.HEADER, self.row(10, 20, 30, 40, "95.5", "Zollinger")])
        words = ocr_mod.parse_tsv(text)
        self.assertEqual(1, len(words))
        word = words[0]
        self.assertEqual("Zollinger", word.text)
        self.assertAlmostEqual(0.955, word.confidence, places=3)
        self.assertEqual((10, 20, 40, 60), (word.x0, word.y0, word.x1, word.y1))
        self.assertEqual(40.0, word.y_centre)

    def test_accepts_integer_confidence(self) -> None:
        """Older tesseract builds emit integer confidences."""
        text = "\n".join([self.HEADER, self.row(0, 0, 5, 5, "88", "Gates")])
        self.assertAlmostEqual(0.88, ocr_mod.parse_tsv(text)[0].confidence, places=3)

    def test_drops_structure_rows_and_blanks(self) -> None:
        text = "\n".join([
            self.HEADER,
            self.row(0, 0, 5, 5, "-1", ""),
            self.row(0, 0, 5, 5, "-1", "ignored"),
            self.row(0, 0, 5, 5, "50", "   "),
            self.row(1, 1, 5, 5, "50", "kept"),
        ])
        words = ocr_mod.parse_tsv(text)
        self.assertEqual(["kept"], [w.text for w in words])

    def test_empty_and_garbage_input(self) -> None:
        self.assertEqual([], ocr_mod.parse_tsv(""))
        self.assertEqual([], ocr_mod.parse_tsv("not a tsv at all"))

    def test_null_engine_never_reads(self) -> None:
        engine = ocr_mod.NullEngine()
        self.assertFalse(engine.available)
        self.assertEqual([], engine.words(object()))

    def test_forced_null_engine(self) -> None:
        self.assertIsInstance(ocr_mod.default_engine("null"), ocr_mod.NullEngine)


class MarkCodeTests(unittest.TestCase):
    def test_exact_codes_are_fully_plausible(self) -> None:
        for column, text, expected in (
            ("sex", "M", "M"),
            ("sex", "f", "F"),
            ("marital_status", "Wd", "Wd"),
            ("home_owned_or_rented", "O", "O"),
            ("class_of_worker", "PW", "PW"),
        ):
            got, plaus = codes_mod.normalise_mark(column, text)
            self.assertEqual(expected, got, column)
            self.assertEqual(1.0, plaus, column)

    def test_yes_no_variants_canonicalise(self) -> None:
        for text, expected in (("Y", "Yes"), ("yes", "Yes"), ("N", "No"), ("no", "No")):
            got, plaus = codes_mod.normalise_mark("lives_on_farm", text)
            self.assertEqual(expected, got)
            self.assertEqual(1.0, plaus)

    def test_illegal_answers_are_implausible(self) -> None:
        """The whole point: a confident OCR read of nonsense is still nonsense."""
        for text in ("ly)", "xq", "3."):
            _, plaus = codes_mod.normalise_mark("sex", text)
            self.assertLessEqual(plaus, 0.2, text)

    def test_one_edit_away_is_partially_trusted(self) -> None:
        _, plaus = codes_mod.normalise_mark("marital_status", "Wdd")
        self.assertAlmostEqual(0.55, plaus, places=2)

    def test_grade_column_uses_a_pattern(self) -> None:
        for text in ("None", "8", "H-4", "C-2", "h2"):
            _, plaus = codes_mod.normalise_mark("highest_grade_completed", text)
            self.assertEqual(1.0, plaus, text)
        _, plaus = codes_mod.normalise_mark("highest_grade_completed", "Q9")
        self.assertLess(plaus, 0.5)

    def test_whitelist_covers_every_code_character(self) -> None:
        for column, codes in codes_mod.MARK_CODES.items():
            whitelist = codes_mod.whitelist_for(column)
            self.assertIsNotNone(whitelist, column)
            for code in codes:
                for char in code:
                    self.assertIn(char, whitelist, f"{column}/{code}")

    def test_empty_read(self) -> None:
        self.assertEqual(("", 0.0), codes_mod.normalise_mark("sex", ""))

    def test_edit_distance(self) -> None:
        self.assertEqual(0, codes_mod._distance("abc", "abc"))
        self.assertEqual(1, codes_mod._distance("abc", "abd"))
        self.assertEqual(3, codes_mod._distance("", "abc"))
        self.assertEqual(2, codes_mod._distance("Zollinger", "Zallinges"))


class PlausibilityTests(unittest.TestCase):
    def test_numeric_column_rejects_letters(self) -> None:
        age = cell("11")
        _, plaus = tier1_mod.plausibility(age, "57")
        self.assertEqual(1.0, plaus)
        _, plaus = tier1_mod.plausibility(age, "s°7")
        self.assertLess(plaus, 0.7)
        _, plaus = tier1_mod.plausibility(age, "abc")
        self.assertLessEqual(plaus, 0.1)

    def test_impossible_age_is_implausible(self) -> None:
        _, plaus = tier1_mod.plausibility(cell("11"), "957")
        self.assertLess(plaus, 0.3)

    def test_free_text_alpha_ratio(self) -> None:
        name = cell("7")
        _, plaus = tier1_mod.plausibility(name, "Zollinger, Lee W")
        self.assertEqual(1.0, plaus)
        _, plaus = tier1_mod.plausibility(name, "[?*%$ ##")
        self.assertLessEqual(plaus, 0.2)
        _, plaus = tier1_mod.plausibility(name, "a")
        self.assertLessEqual(plaus, 0.2)

    def test_single_mark_column_uses_the_code_set(self) -> None:
        sex = cell("9")
        self.assertEqual(layout_mod.SINGLE_MARK, sex.strategy)
        text, plaus = tier1_mod.plausibility(sex, "M")
        self.assertEqual(("M", 1.0), (text, plaus))
        _, plaus = tier1_mod.plausibility(sex, "ly)")
        self.assertLessEqual(plaus, 0.2)

    def test_blank_read(self) -> None:
        self.assertEqual(("", 0.0), tier1_mod.plausibility(cell("7"), ""))


class CellReadTests(unittest.TestCase):
    def test_settled_depends_on_threshold_and_tier(self) -> None:
        low = tier1_mod.CellRead("x", "a", 0.4, 1, "m")
        high = tier1_mod.CellRead("x", "a", 0.95, 1, "m")
        tier2 = tier1_mod.CellRead("x", "a", 0.4, 2, "m")
        self.assertFalse(low.settled)
        self.assertTrue(high.settled)
        self.assertTrue(tier2.settled, "a Tier-2 read is final regardless of confidence")

    def test_round_trip(self) -> None:
        read = tier1_mod.CellRead(
            "L42.main_07_name", "Zollinger", 0.9, 2, "tier2:m",
            alternates=("Zollinger, Lee W",), ink_fraction=0.21,
            model_id="m", prompt_version="p", note="n",
        )
        again = tier1_mod.CellRead.from_dict(read.as_dict())
        self.assertEqual(read.as_dict(), again.as_dict())

    def test_from_dict_tolerates_missing_optional_fields(self) -> None:
        read = tier1_mod.CellRead.from_dict({"cell_id": "c"})
        self.assertEqual("c", read.cell_id)
        self.assertEqual(0.0, read.confidence)
        self.assertEqual((), read.alternates)


class SkippedReadTests(unittest.TestCase):
    def test_office_use_columns_are_marked_not_transcribed(self) -> None:
        read = tier1_mod.skipped_read(cell("A"))
        self.assertEqual("not-transcribed:office_use", read.method)
        self.assertIsNone(read.text)
        self.assertIn("Census Bureau coders", read.note)

    def test_printed_line_number_columns(self) -> None:
        target = next(
            c for c in layout_mod.enumerate_cells(layout_mod.load_layout(), "B")
            if c.strategy == layout_mod.PRINTED
        )
        read = tier1_mod.skipped_read(target)
        self.assertEqual("not-transcribed:printed", read.method)


class EscalationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()
        cls.cells = layout_mod.enumerate_cells(cls.layout, "B")

    def test_only_readable_unsettled_cells_escalate(self) -> None:
        reads = {}
        for c in self.cells:
            if not c.readable:
                reads[c.cell_id] = tier1_mod.skipped_read(c)
            elif c.strategy == layout_mod.FREE_TEXT:
                reads[c.cell_id] = tier1_mod.CellRead(c.cell_id, "?", 0.3, 1, "m")
            else:
                reads[c.cell_id] = tier1_mod.CellRead(c.cell_id, "", 0.97, 1, "ink-gate:blank")
        candidates = tier1_mod.escalation_candidates(self.cells, reads)
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertTrue(candidate.readable)
            self.assertEqual(layout_mod.FREE_TEXT, candidate.strategy)

    def test_office_use_never_escalates_even_when_unread(self) -> None:
        """Office-use boxes must never reach a paid API call."""
        candidates = tier1_mod.escalation_candidates(self.cells, {})
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertNotEqual(layout_mod.OFFICE_USE, candidate.strategy)
            self.assertNotEqual(layout_mod.PRINTED, candidate.strategy)

    def test_threshold_is_honoured_at_call_time(self) -> None:
        target = cell("7")
        reads = {target.cell_id: tier1_mod.CellRead(target.cell_id, "x", 0.5, 1, "m")}
        self.assertEqual(
            [target.cell_id],
            [c.cell_id for c in tier1_mod.escalation_candidates([target], reads, 0.8)],
        )
        self.assertEqual(
            [], tier1_mod.escalation_candidates([target], reads, 0.4)
        )

    def test_tier2_read_does_not_re_escalate(self) -> None:
        target = cell("7")
        reads = {target.cell_id: tier1_mod.CellRead(target.cell_id, "x", 0.1, 2, "tier2:m")}
        self.assertEqual([], tier1_mod.escalation_candidates([target], reads))


class ColumnSelectiveEscalationTests(unittest.TestCase):
    """Issue #93 / phase0.md §7.4 lever 2: escalate only a configured column set."""

    def test_no_restriction_attempts_everything(self) -> None:
        cells = [cell("name"), cell("occupation"), cell("sex")]
        attempt, skip = tier1_mod.split_by_column_selection(cells, None)
        self.assertEqual(cells, attempt)
        self.assertEqual([], skip)

    def test_restriction_splits_by_column_name(self) -> None:
        name_cell, occupation_cell, sex_cell = cell("name"), cell("occupation"), cell("sex")
        attempt, skip = tier1_mod.split_by_column_selection(
            [name_cell, occupation_cell, sex_cell], layout_mod.INDEX_COLUMNS
        )
        self.assertEqual([name_cell, sex_cell], attempt)
        self.assertEqual([occupation_cell], skip)

    def test_not_attempted_read_keeps_the_tier1_reading(self) -> None:
        target = cell("occupation")
        current = tier1_mod.CellRead(
            target.cell_id, "Farmer", 0.4, 1, "tesseract:strip", ink_fraction=0.3,
        )
        skipped = tier1_mod.not_attempted_read(target, current)
        self.assertEqual("Farmer", skipped.text)
        self.assertAlmostEqual(0.4, skipped.confidence)
        self.assertEqual(1, skipped.tier)
        self.assertEqual("not-attempted:column-skipped", skipped.method)
        self.assertIn("not attempted", skipped.note)
        self.assertIn("not absent", skipped.note)

    def test_not_attempted_cell_stays_unsettled_for_a_later_pass(self) -> None:
        """A skipped cell must not look settled, so a broader later pass revisits it.

        The cache key already makes a later, differently-configured pass a diff
        rather than a re-run (issue #93's notes); this is what keeps that true --
        a "not attempted" cell must remain eligible for ``escalation_candidates``.
        """
        target = cell("occupation")
        current = tier1_mod.CellRead(target.cell_id, "Farmer", 0.4, 1, "tesseract:strip")
        skipped = tier1_mod.not_attempted_read(target, current)
        self.assertFalse(skipped.settled)
        self.assertEqual(
            [target.cell_id],
            [c.cell_id for c in tier1_mod.escalation_candidates([target], {target.cell_id: skipped})],
        )


@unittest.skipUnless(
    __import__("importlib").util.find_spec("numpy") is not None, "needs numpy"
)
class InkGateTests(unittest.TestCase):
    def test_blank_interior_reads_as_no_ink(self) -> None:
        import numpy as np

        page = np.full((200, 200), 210, dtype=np.uint8)
        self.assertEqual(0.0, tier1_mod.interior_ink_fraction(page, (10, 10, 150, 100)))

    def test_written_interior_reads_as_ink(self) -> None:
        import numpy as np

        page = np.full((200, 200), 210, dtype=np.uint8)
        page[40:70, 40:90] = 30  # a stroke
        fraction = tier1_mod.interior_ink_fraction(page, (10, 10, 150, 100))
        self.assertGreater(fraction, tier1_mod.BLANK_INK_MAX)

    def test_threshold_is_relative_to_the_cell_paper_level(self) -> None:
        """Dark microfilm must not read as ink everywhere.

        A fixed 8-bit threshold reads ~29% of a blank ED 53-51 page as ink, which
        is why the gate is measured against each cell's own paper level.
        """
        import numpy as np

        dark_paper = np.full((200, 200), 120, dtype=np.uint8)
        self.assertEqual(0.0, tier1_mod.interior_ink_fraction(dark_paper, (10, 10, 150, 100)))

    def test_degenerate_box(self) -> None:
        import numpy as np

        page = np.full((200, 200), 210, dtype=np.uint8)
        self.assertEqual(0.0, tier1_mod.interior_ink_fraction(page, (10, 10, 11, 11)))


class _StubRegistration:
    """Maps a cell's fractional box onto a synthetic page, as registration does."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height

    def padded_box(self, box, pad_x: int, pad_y: int):
        x0, y0, x1, y1 = box
        return (
            max(0, int(x0 * self.width) - pad_x),
            max(0, int(y0 * self.height) - pad_y),
            min(self.width, int(x1 * self.width) + pad_x),
            min(self.height, int(y1 * self.height) + pad_y),
        )


def _synthetic_page(cells, inked_ids, size=(1200, 1600)):
    """A blank grey page with a pencil stroke through the named cells."""
    from PIL import Image, ImageDraw

    registration = _StubRegistration(*size)
    image = Image.new("L", size, 210)
    draw = ImageDraw.Draw(image)
    for cell_ref in cells:
        if cell_ref.cell_id not in inked_ids:
            continue
        x0, y0, x1, y1 = registration.padded_box(cell_ref.box, tier1_mod.PAD_X, tier1_mod.PAD_Y)
        centre = (y0 + y1) // 2
        draw.rectangle([x0 + 10, centre - 3, x1 - 10, centre + 3], fill=20)
    return image, registration


class _FakeStripEngine(ocr_mod.OcrEngine):
    """Stands in for tesseract: reads a whole column strip, returns boxed words."""

    name = "fake-strip"
    available = True
    version = "test"

    def __init__(self) -> None:
        self.calls: List[tuple] = []

    def words(self, image, *, psm: int = 6, whitelist: Optional[str] = None):
        self.calls.append((image.width, image.height, whitelist))
        centre = image.height // 2
        return [ocr_mod.Word("Zollinger", 0.9, 0, centre - 5, image.width, centre + 5)]


class _FakePerCellEngine(ocr_mod.OcrEngine):
    """Stands in for an HTR model: no strips, one decoded string per crop."""

    name = "fake-htr"
    available = True
    version = "test"
    batches_columns = False

    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = list(texts)
        self.batches: List[List[tuple]] = []

    def words_many(self, images, *, psm: int = 6, whitelist: Optional[str] = None):
        self.batches.append([(image.width, image.height) for image in images])
        return [
            [ocr_mod.Word(text, 0.9, 0, 0, image.width, image.height)]
            for text, image in zip(self.texts, images)
        ]


@unittest.skipUnless(HAVE_IMAGING, IMAGING_REASON)
class ReadPageEngineContractTests(unittest.TestCase):
    """How ``read_page`` feeds each kind of engine (DESIGN.md §4, tier 1)."""

    def setUp(self) -> None:
        self.cells = [cell("7", line=line) for line in (41, 42, 43, 44)]
        self.inked = {c.cell_id for c in self.cells[:3]}
        self.image, self.registration = _synthetic_page(self.cells, self.inked)

    def read(self, engine):
        return tier1_mod.read_page(
            self.image, self.registration, self.cells, engine=engine
        )

    def test_the_ink_gate_still_settles_the_blank_cell_without_an_engine_call(self) -> None:
        engine = _FakePerCellEngine(["a", "b", "c"])
        result = self.read(engine)
        blank = result.reads[self.cells[3].cell_id]
        self.assertEqual("ink-gate:blank", blank.method)
        self.assertEqual("", blank.text)
        self.assertEqual(1, result.blank_cells)
        self.assertEqual([3], [len(batch) for batch in engine.batches],
                         "a blank cell must never reach the engine")

    def test_strip_capable_engines_still_get_one_tall_strip(self) -> None:
        engine = _FakeStripEngine()
        result = self.read(engine)
        self.assertEqual(1, len(engine.calls), "one call for the column")
        self.assertEqual(1, result.ocr_calls)
        width, height, _ = engine.calls[0]
        self.assertGreater(height, width, "three cells pasted into one tall strip")
        methods = {read.method for read in result.reads.values()}
        self.assertIn("fake-strip:strip", methods)

    def test_an_htr_engine_gets_the_column_as_separate_crops(self) -> None:
        engine = _FakePerCellEngine(["Zollinger", "Rachel", "Lee W"])
        self.read(engine)
        self.assertEqual(1, len(engine.batches), "one batched call for the column")
        self.assertEqual(3, len(engine.batches[0]))
        for width, height in engine.batches[0]:
            self.assertGreater(width, height, "a cell crop is a single line, not a strip")

    def test_each_crop_answer_lands_on_its_own_cell(self) -> None:
        """The attribution the strip path recovers from boxes is here the order."""
        texts = ["Zollinger", "Rachel", "Lee W"]
        result = self.read(_FakePerCellEngine(texts))
        self.assertEqual(
            texts, [result.reads[c.cell_id].text for c in self.cells[:3]]
        )
        for c in self.cells[:3]:
            read = result.reads[c.cell_id]
            self.assertEqual("fake-htr:cell", read.method)
            self.assertAlmostEqual(0.9, read.confidence, places=3)

    def test_per_cell_calls_are_counted_per_cell(self) -> None:
        """The report must show the real inference volume, not the batch count."""
        self.assertEqual(3, self.read(_FakePerCellEngine(["a", "b", "c"])).ocr_calls)

    def test_the_crop_count_is_the_cell_count_on_both_paths(self) -> None:
        """``crops`` counts cropped cells -- an int, on the HTR path too.

        It reaches the JSON run manifest via ``PageCost.tier1_cells``, so the
        per-cell branch must not rebind the name to its list of crop images.
        """
        for engine in (_FakePerCellEngine(["a", "b", "c"]), _FakeStripEngine()):
            with self.subTest(engine=engine.name):
                crops = self.read(engine).crops
                self.assertIsInstance(crops, int)
                self.assertEqual(4, crops, "all four readable cells were cropped")
                json.dumps({"tier1_cells": crops})  # must survive the manifest write

    def test_no_engine_still_ink_gates(self) -> None:
        result = self.read(ocr_mod.NullEngine())
        self.assertEqual(0, result.ocr_calls)
        self.assertEqual(
            ["ink-gate:ink-present"] * 3,
            [result.reads[c.cell_id].method for c in self.cells[:3]],
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
