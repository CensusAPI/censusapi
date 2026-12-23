"""Single-character classifier tests: vocabulary map, contract, baseline, routing.

Every image here is synthetic -- rendered with ``PIL.ImageDraw`` -- so the suite
stays hermetic and needs no scanned imagery. The point of the baseline tests is
not that a printed-glyph matcher is a good handwriting model (it is not; that is
what a trained checkpoint is for). It is that the *contract* holds: an answer is
always a member of the column's vocabulary, an ambiguous mark does not become a
confident answer, and a blank crop does not raise.
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from typing import Optional, Sequence, Tuple

from pipeline import charclass as cc
from pipeline import codes as codes_mod
from pipeline import layout as layout_mod
from pipeline import tier1 as tier1_mod


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


HAVE_IMAGING = _have("numpy") and _have("PIL")
IMAGING_REASON = "needs numpy and Pillow"


def _render(text: str, size=(64, 48), paper: int = 210, ink: int = 25, offset: int = 0):
    """A cell-sized crop with ``text`` drawn into it (plus an optional second glyph).

    ``offset`` draws the *second* character of ``text`` shifted right by that
    many source pixels instead of after the first, which is how the ambiguous
    "two overlapping candidate letters" case is built.
    """
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default()
    glyphs = Image.new("L", (16 * max(1, len(text)) + 8, 24), 255)
    draw = ImageDraw.Draw(glyphs)
    if offset and len(text) == 2:
        draw.text((2, 4), text[0], fill=ink, font=font)
        draw.text((2 + offset, 4), text[1], fill=ink, font=font)
    else:
        draw.text((4, 4), text, fill=ink, font=font)
    page = Image.new("L", size, paper)
    page.paste(glyphs.resize((size[0] - 16, size[1] - 14), Image.LANCZOS), (8, 7))
    return page


def _blank(size=(64, 48), paper: int = 210):
    from PIL import Image

    return Image.new("L", size, paper)


# --------------------------------------------------------------------------- #
# Column vocabulary map
# --------------------------------------------------------------------------- #


class VocabularyTests(unittest.TestCase):
    def test_spot_checks(self) -> None:
        self.assertEqual(("M", "F"), cc.vocabulary_for("sex"))
        self.assertEqual(("O", "R"), cc.vocabulary_for("home_owned_or_rented"))
        self.assertEqual(
            ("PW", "GW", "E", "OA", "NP"), cc.vocabulary_for("class_of_worker")
        )
        self.assertEqual(5, len(cc.vocabulary_for("usual_class_of_worker")))

    def test_the_vocabulary_is_not_a_second_source_of_truth(self) -> None:
        """It is a lookup into ``codes``, not a copy of it."""
        for name, expected in codes_mod.MARK_CODES.items():
            self.assertEqual(expected, cc.vocabulary_for(name), name)

    def test_free_text_and_unknown_columns_have_no_vocabulary(self) -> None:
        self.assertIsNone(cc.vocabulary_for("name"))
        self.assertIsNone(cc.vocabulary_for("age_at_last_birthday"))
        self.assertIsNone(cc.vocabulary_for(""))

    def test_the_grade_column_is_declined_not_mis_routed(self) -> None:
        """Column 14's answers are a regex, not a closed set -- so it stays on OCR."""
        self.assertIn("highest_grade_completed", codes_mod.PATTERNS)
        self.assertIsNone(cc.vocabulary_for("highest_grade_completed"))
        self.assertEqual(("highest_grade_completed",), cc.pattern_columns())

    def test_every_single_mark_column_is_accounted_for(self) -> None:
        """Drift guard: a new single-mark column must gain codes or be declined.

        Silently having neither would route a column to the classifier's
        fallback path forever without anyone noticing.
        """
        layout = layout_mod.load_layout()
        mapped = cc.column_vocabularies(layout)
        expected = {
            column["name"]
            for pool in ("columns", "supplementary_columns")
            for column in layout[pool]
            if layout_mod.strategy_for(column) == layout_mod.SINGLE_MARK
        }
        self.assertEqual(expected, set(mapped))
        self.assertEqual(24, len(mapped))
        declined = {name for name, vocab in mapped.items() if vocab is None}
        self.assertEqual({"highest_grade_completed"}, declined)
        for name, vocab in mapped.items():
            if vocab is not None:
                self.assertGreaterEqual(len(vocab), 2, name)

    def test_no_column_maps_to_an_empty_vocabulary(self) -> None:
        for name in codes_mod.MARK_CODES:
            self.assertTrue(cc.vocabulary_for(name), name)


class RoutingPredicateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = layout_mod.enumerate_cells(layout_mod.load_layout(), "B")
        cls.sex = next(c for c in cls.cells if c.column_name == "sex")
        cls.name = next(c for c in cls.cells if c.strategy == layout_mod.FREE_TEXT)
        cls.grade = next(c for c in cls.cells if c.column_name == "highest_grade_completed")

    def test_no_classifier_means_no_routing(self) -> None:
        self.assertIsNone(cc.routable_vocabulary(None, self.sex))

    def test_an_unavailable_classifier_never_routes(self) -> None:
        self.assertIsNone(cc.routable_vocabulary(cc.NullCharClassifier(), self.sex))

    def test_only_single_mark_cells_route(self) -> None:
        classifier = _FakeClassifier("M")
        self.assertEqual(("M", "F"), cc.routable_vocabulary(classifier, self.sex))
        self.assertIsNone(cc.routable_vocabulary(classifier, self.name))
        self.assertIsNone(cc.routable_vocabulary(classifier, self.grade))


# --------------------------------------------------------------------------- #
# Interface + caller-side discipline
# --------------------------------------------------------------------------- #


class _FakeClassifier(cc.CharClassifier):
    """Answers with a fixed label, and records what it was asked."""

    name = "fake"
    available = True
    version = "test"

    def __init__(self, label: Optional[str], confidence: float = 0.9) -> None:
        self.label, self.confidence = label, confidence
        self.calls: list = []

    def classify(self, image, vocabulary: Sequence[str]) -> Tuple[Optional[str], float]:
        self.calls.append((getattr(image, "size", None), tuple(vocabulary)))
        return self.label, self.confidence


class InterfaceTests(unittest.TestCase):
    def test_the_abstract_interface_is_abstract(self) -> None:
        with self.assertRaises(NotImplementedError):
            cc.CharClassifier().classify(None, ("M", "F"))

    def test_the_interface_matches_the_ocr_engine_shape(self) -> None:
        from pipeline import ocr as ocr_mod

        for attribute in ("name", "available", "version"):
            self.assertTrue(hasattr(cc.CharClassifier, attribute), attribute)
            self.assertTrue(hasattr(ocr_mod.OcrEngine, attribute), attribute)
        self.assertFalse(cc.CharClassifier.available)

    def test_classify_many_defaults_to_a_loop(self) -> None:
        classifier = _FakeClassifier("F")
        got = classifier.classify_many([None, None, None], ("M", "F"))
        self.assertEqual([("F", 0.9)] * 3, got)
        self.assertEqual(3, len(classifier.calls))

    def test_null_classifier_never_has_an_opinion(self) -> None:
        classifier = cc.NullCharClassifier()
        self.assertFalse(classifier.available)
        self.assertEqual((None, 0.0), classifier.classify(object(), ("M", "F")))


class ClassifyCellDisciplineTests(unittest.TestCase):
    """A classifier's answer is checked, not trusted (as OCR text already is)."""

    def call(self, classifier, column="sex", vocabulary=("M", "F")):
        return cc.classify_cell(classifier, None, column, vocabulary)

    def test_an_in_vocabulary_label_passes_through(self) -> None:
        self.assertEqual(("M", 0.9), self.call(_FakeClassifier("M")))

    def test_an_off_vocabulary_label_is_never_surfaced(self) -> None:
        """The failure mode of an overfitted model: predicting an unseen class."""
        for rogue in ("O", "Yes", "lin ) .", "m", ""):
            self.assertEqual((None, 0.0), self.call(_FakeClassifier(rogue)), rogue)

    def test_no_opinion_passes_through_as_no_opinion(self) -> None:
        self.assertEqual((None, 0.0), self.call(_FakeClassifier(None, 0.99)))

    def test_yes_no_labels_are_canonicalised_like_an_ocr_read(self) -> None:
        vocabulary = cc.vocabulary_for("lives_on_farm")
        text, confidence = cc.classify_cell(
            _FakeClassifier("Y"), None, "lives_on_farm", vocabulary
        )
        self.assertEqual("Yes", text)
        self.assertEqual(0.9, confidence)
        self.assertEqual(
            "No", cc.classify_cell(_FakeClassifier("N"), None, "lives_on_farm", vocabulary)[0]
        )

    def test_a_canonicalised_label_is_fully_plausible_by_construction(self) -> None:
        """No plausibility pass is needed because the answer cannot be illegal."""
        for column, vocabulary in codes_mod.MARK_CODES.items():
            for code in vocabulary:
                text, _ = cc.classify_cell(_FakeClassifier(code), None, column, vocabulary)
                self.assertIsNotNone(text, f"{column}/{code}")
                self.assertEqual(1.0, codes_mod.normalise_mark(column, text)[1])

    def test_confidence_is_clamped_and_garbage_is_rejected(self) -> None:
        self.assertEqual(1.0, self.call(_FakeClassifier("M", 4.2))[1])
        self.assertEqual(0.0, self.call(_FakeClassifier("M", -1.0))[1])
        self.assertEqual((None, 0.0), self.call(_FakeClassifier("M", float("nan"))))
        self.assertEqual((None, 0.0), self.call(_FakeClassifier("M", "high")))

    def test_an_unimplemented_classifier_defers_rather_than_raising(self) -> None:
        self.assertEqual((None, 0.0), self.call(cc.CharClassifier()))


# --------------------------------------------------------------------------- #
# The deterministic baseline
# --------------------------------------------------------------------------- #


@unittest.skipUnless(HAVE_IMAGING, IMAGING_REASON)
class InkFeatureTests(unittest.TestCase):
    def test_a_blank_crop_has_no_features(self) -> None:
        self.assertIsNone(cc.ink_features(_blank()))

    def test_features_are_scale_invariant(self) -> None:
        """The same mark written large and small reduces to the same shape."""
        small = cc.ink_features(_render("M", size=(40, 30)))
        large = cc.ink_features(_render("M", size=(160, 120)))
        self.assertIsNotNone(small)
        self.assertIsNotNone(large)
        similarity = cc._similarity(small[0], small[1], large[0], large[1])
        self.assertGreater(similarity, 0.9)

    def test_different_marks_are_less_alike_than_the_same_mark(self) -> None:
        m = cc.ink_features(_render("M"))
        m2 = cc.ink_features(_render("M", size=(80, 60)))
        f = cc.ink_features(_render("F"))
        same = cc._similarity(m[0], m[1], m2[0], m2[1])
        other = cc._similarity(m[0], m[1], f[0], f[1])
        self.assertGreater(same, other)

    def test_a_dark_low_contrast_crop_is_thresholded_against_its_own_paper(self) -> None:
        """Microfilm is dark: a fixed 8-bit threshold would read paper as ink."""
        self.assertIsNone(cc.ink_features(_blank(paper=120)))
        self.assertIsNotNone(cc.ink_features(_render("F", paper=120, ink=15)))


@unittest.skipUnless(HAVE_IMAGING, IMAGING_REASON)
class BaselineClassifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = cc.InkFeatureClassifier()

    def test_it_is_available_without_any_extra_dependency(self) -> None:
        self.assertTrue(self.classifier.available)
        self.assertEqual("charclass/ink-features", self.classifier.model_id)

    def test_a_clean_mark_is_classified_correctly_and_confidently(self) -> None:
        for column, code in (
            ("sex", "M"),
            ("sex", "F"),
            ("home_owned_or_rented", "R"),
            ("marital_status", "Wd"),
        ):
            vocabulary = cc.vocabulary_for(column)
            label, confidence = self.classifier.classify(_render(code), vocabulary)
            self.assertEqual(code, label, column)
            self.assertGreaterEqual(confidence, tier1_mod.TIER2_THRESHOLD, column)

    def test_an_ambiguous_mark_does_not_become_a_confident_answer(self) -> None:
        """Two overlapping candidate letters -- a correction, or an overwrite."""
        label, confidence = self.classifier.classify(
            _render("MF", offset=6), ("M", "F")
        )
        self.assertTrue(
            label is None or confidence < tier1_mod.TIER2_THRESHOLD,
            f"guessed {label!r} at {confidence}",
        )

    def test_a_stray_mark_is_no_opinion(self) -> None:
        from PIL import ImageDraw

        page = _blank()
        ImageDraw.Draw(page).line([(15, 30), (26, 16)], fill=20, width=3)
        label, confidence = self.classifier.classify(page, ("M", "F"))
        self.assertTrue(label is None or confidence < tier1_mod.TIER2_THRESHOLD)

    def test_a_noisy_scribble_is_not_confident(self) -> None:
        import random

        from PIL import ImageDraw

        page = _blank()
        draw = ImageDraw.Draw(page)
        rng = random.Random(3)
        for _ in range(40):
            draw.line(
                [
                    (rng.randint(0, 63), rng.randint(0, 47)),
                    (rng.randint(0, 63), rng.randint(0, 47)),
                ],
                fill=20,
            )
        _, confidence = self.classifier.classify(page, ("M", "F"))
        self.assertLess(confidence, tier1_mod.TIER2_THRESHOLD)

    def test_a_blank_crop_is_handled_gracefully(self) -> None:
        """The ink gate should catch these, but a faint ditto can slip under it."""
        self.assertEqual((None, 0.0), self.classifier.classify(_blank(), ("M", "F")))
        self.assertEqual(
            (None, 0.0), self.classifier.classify(_blank(paper=250), ("M", "F"))
        )

    def test_a_near_blank_crop_is_handled_gracefully(self) -> None:
        from PIL import ImageDraw

        page = _blank()
        ImageDraw.Draw(page).point([(20, 20), (21, 20)], fill=30)
        self.assertEqual((None, 0.0), self.classifier.classify(page, ("M", "F")))

    def test_degenerate_inputs_do_not_raise(self) -> None:
        from PIL import Image

        self.assertEqual((None, 0.0), self.classifier.classify(None, ("M", "F")))
        self.assertEqual((None, 0.0), self.classifier.classify(_render("M"), ()))
        self.assertEqual(
            (None, 0.0), self.classifier.classify(Image.new("L", (1, 1), 210), ("M", "F"))
        )
        self.assertEqual(
            (None, 0.0), self.classifier.classify(Image.new("RGB", (0, 0)), ("M", "F"))
        )

    def test_it_never_answers_outside_the_vocabulary(self) -> None:
        """Fuzzed against every column's codes, on marks it was never shown."""
        for column, vocabulary in codes_mod.MARK_CODES.items():
            for drawn in ("M", "Z", "8", "Wd", "?"):
                label, confidence = self.classifier.classify(_render(drawn), vocabulary)
                if label is not None:
                    self.assertIn(label, vocabulary, f"{column}/{drawn}")
                    self.assertGreaterEqual(confidence, 0.0)
                    self.assertLessEqual(confidence, 1.0)

    def test_a_broken_optional_dependency_degrades_instead_of_failing_a_page(self) -> None:
        """``requirements.txt``'s discipline: the imports are lazy, so they can fail."""
        original = cc.ink_features
        for boom in (ValueError("bad crop"), ImportError("no numpy")):
            classifier = cc.InkFeatureClassifier()
            cc.ink_features = lambda image, error=boom: (_ for _ in ()).throw(error)
            try:
                self.assertEqual(
                    (None, 0.0), classifier.classify(_render("M"), ("M", "F"))
                )
            finally:
                cc.ink_features = original
        self.assertFalse(classifier.available, "an unimportable dependency is remembered")

    def test_a_non_greyscale_crop_is_accepted(self) -> None:
        self.assertEqual(
            "F", self.classifier.classify(_render("F").convert("RGB"), ("M", "F"))[0]
        )


# --------------------------------------------------------------------------- #
# The trained-model slot
# --------------------------------------------------------------------------- #


class TrainedClassifierSlotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = os.environ.pop(cc.CHARCLASS_MODEL_ENV, None)

    def tearDown(self) -> None:
        os.environ.pop(cc.CHARCLASS_MODEL_ENV, None)
        if self._saved is not None:
            os.environ[cc.CHARCLASS_MODEL_ENV] = self._saved

    def test_it_is_unavailable_until_a_checkpoint_format_exists(self) -> None:
        classifier = cc.TrainedCharClassifier()
        self.assertFalse(classifier.available)
        self.assertEqual("", classifier.checkpoint)
        self.assertEqual("charclass/trained", classifier.model_id)

    def test_it_defers_on_every_cell_rather_than_raising(self) -> None:
        classifier = cc.TrainedCharClassifier()
        self.assertEqual((None, 0.0), classifier.classify(object(), ("M", "F")))
        self.assertEqual(
            [(None, 0.0)] * 2, classifier.classify_many([object(), object()], ("M", "F"))
        )

    def test_the_checkpoint_comes_from_the_environment(self) -> None:
        os.environ[cc.CHARCLASS_MODEL_ENV] = "/models/charclass-v1"
        classifier = cc.TrainedCharClassifier()
        self.assertEqual("/models/charclass-v1", classifier.checkpoint)
        self.assertEqual("charclass//models/charclass-v1", classifier.model_id)

    def test_an_explicit_checkpoint_wins(self) -> None:
        os.environ[cc.CHARCLASS_MODEL_ENV] = "/models/env"
        self.assertEqual("/models/x", cc.TrainedCharClassifier("/models/x").checkpoint)

    def test_constructing_it_imports_nothing_heavy(self) -> None:
        """The ``ocr.TrOcrEngine`` discipline: no import at construction time."""
        import sys

        cc.TrainedCharClassifier("/models/x")
        self.assertNotIn("torch", sys.modules)


class ResolutionTests(unittest.TestCase):
    def test_classification_is_opt_in(self) -> None:
        self.assertIsInstance(cc.default_classifier(), cc.NullCharClassifier)
        self.assertIsInstance(cc.default_classifier("null"), cc.NullCharClassifier)

    def test_the_baseline_can_be_asked_for_by_name(self) -> None:
        self.assertIsInstance(cc.default_classifier("ink"), cc.InkFeatureClassifier)

    def test_asking_for_the_trained_model_fails_loudly(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            cc.default_classifier("trained")
        self.assertIn(cc.CHARCLASS_MODEL_ENV, str(raised.exception))

    def test_an_unknown_name_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            cc.default_classifier("magic")


# --------------------------------------------------------------------------- #
# Tier-1 routing
# --------------------------------------------------------------------------- #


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


class _EchoEngine:
    """Stands in for tesseract, so "did this cell reach OCR?" is observable."""

    name = "echo"
    available = True
    version = "test"
    batches_columns = True

    def __init__(self) -> None:
        self.calls: list = []

    def words(self, image, *, psm: int = 6, whitelist: Optional[str] = None):
        from pipeline import ocr as ocr_mod

        self.calls.append(whitelist)
        centre = image.height // 2
        return [ocr_mod.Word("F", 0.9, 0, centre - 5, image.width, centre + 5)]


@unittest.skipUnless(HAVE_IMAGING, IMAGING_REASON)
class ReadPageRoutingTests(unittest.TestCase):
    """``read_page``'s single-mark branch (the whole point of the plumbing)."""

    SIZE = (2400, 3200)

    def setUp(self) -> None:
        cells = layout_mod.enumerate_cells(layout_mod.load_layout(), "B")
        lines = (41, 42, 43)
        self.sex = [c for c in cells if c.column_name == "sex" and c.line in lines]
        self.names = [
            c for c in cells if c.strategy == layout_mod.FREE_TEXT and c.line == 42
        ][:1]
        self.cells = self.sex + self.names
        self.registration = _StubRegistration(*self.SIZE)
        self.image = self._page(self.marks())

    def marks(self, **overrides):
        """One inked cell per column: an ``M`` in each sex cell, a word in the name."""
        marks = {c.cell_id: "M" for c in self.sex}
        marks.update({c.cell_id: "Lee" for c in self.names})
        marks.update(overrides)
        return marks

    def _page(self, marks):
        from PIL import Image

        page = Image.new("L", self.SIZE, 210)
        for ref in self.cells:
            text = marks.get(ref.cell_id)
            if not text:
                continue
            x0, y0, x1, y1 = self.registration.padded_box(
                ref.box, tier1_mod.PAD_X, tier1_mod.PAD_Y
            )
            page.paste(_render(text, size=(x1 - x0, y1 - y0)), (x0, y0))
        return page

    def read(self, **kwargs):
        return tier1_mod.read_page(
            self.image, self.registration, self.cells, **kwargs
        )

    def test_default_behaviour_is_unchanged_without_a_classifier(self) -> None:
        engine = _EchoEngine()
        result = self.read(engine=engine)
        for ref in self.sex:
            self.assertTrue(
                result.reads[ref.cell_id].method.startswith("echo:"),
                result.reads[ref.cell_id].method,
            )
        self.assertEqual(2, result.ocr_calls, "one call per column, sex included")
        self.assertIn("FM", engine.calls, "the single-mark whitelist still applies")

    def test_single_mark_cells_are_routed_to_the_classifier(self) -> None:
        engine = _EchoEngine()
        classifier = _FakeClassifier("M", 0.91)
        result = self.read(engine=engine, classifier=classifier)
        for ref in self.sex:
            read = result.reads[ref.cell_id]
            self.assertTrue(read.method.startswith("charclass:"), read.method)
            self.assertEqual("charclass:fake", read.method)
            self.assertEqual("M", read.text)
            self.assertEqual(0.91, read.confidence)
            self.assertEqual("charclass/fake", read.model_id)
            self.assertIsNotNone(read.ink_fraction)
            self.assertTrue(read.settled)
        self.assertEqual(3, len(classifier.calls))
        self.assertEqual({("M", "F")}, {call[1] for call in classifier.calls})

    def test_classified_cells_never_reach_the_ocr_engine(self) -> None:
        engine = _EchoEngine()
        result = self.read(engine=engine, classifier=_FakeClassifier("M"))
        self.assertEqual([None], engine.calls, "only the free-text column was OCR'd")
        self.assertEqual(1, result.ocr_calls)

    def test_other_columns_are_untouched_by_the_branch(self) -> None:
        result = self.read(engine=_EchoEngine(), classifier=_FakeClassifier("M"))
        for ref in self.names:
            self.assertEqual("echo:strip", result.reads[ref.cell_id].method)
            self.assertEqual("F", result.reads[ref.cell_id].text)

    def test_a_classifier_with_no_opinion_escalates_the_cell(self) -> None:
        result = self.read(engine=_EchoEngine(), classifier=_FakeClassifier(None))
        for ref in self.sex:
            read = result.reads[ref.cell_id]
            self.assertEqual("charclass:fake:no-opinion", read.method)
            self.assertIsNone(read.text)
            self.assertEqual(0.0, read.confidence)
            self.assertFalse(read.settled)
        escalating = tier1_mod.escalation_candidates(self.cells, result.reads)
        self.assertEqual(
            set(c.cell_id for c in self.sex), {c.cell_id for c in escalating} & set(
                c.cell_id for c in self.sex
            ),
        )

    def test_an_off_vocabulary_answer_is_dropped_at_the_call_site(self) -> None:
        result = self.read(engine=_EchoEngine(), classifier=_FakeClassifier("Yes", 0.99))
        for ref in self.sex:
            read = result.reads[ref.cell_id]
            self.assertIsNone(read.text)
            self.assertEqual(0.0, read.confidence)

    def test_an_unavailable_classifier_leaves_everything_on_the_ocr_path(self) -> None:
        result = self.read(engine=_EchoEngine(), classifier=cc.NullCharClassifier())
        for ref in self.cells:
            self.assertTrue(
                result.reads[ref.cell_id].method.startswith("echo:"),
                result.reads[ref.cell_id].method,
            )

    def test_the_ink_gate_still_runs_before_the_classifier(self) -> None:
        """A blank single-mark cell is settled without any classifier call."""
        self.image = self._page({c.cell_id: "Lee" for c in self.names})
        classifier = _FakeClassifier("M")
        result = self.read(engine=_EchoEngine(), classifier=classifier)
        for ref in self.sex:
            self.assertEqual("ink-gate:blank", result.reads[ref.cell_id].method)
        self.assertEqual([], classifier.calls)

    def test_the_baseline_classifier_reads_a_page_end_to_end(self) -> None:
        self.image = self._page(self.marks(**{self.sex[1].cell_id: "F"}))
        result = self.read(engine=_EchoEngine(), classifier=cc.InkFeatureClassifier())
        self.assertEqual(
            ["M", "F", "M"], [result.reads[c.cell_id].text for c in self.sex]
        )
        for ref in self.sex:
            read = result.reads[ref.cell_id]
            self.assertEqual("charclass:ink-features", read.method)
            self.assertGreater(read.confidence, tier1_mod.TIER2_THRESHOLD)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
