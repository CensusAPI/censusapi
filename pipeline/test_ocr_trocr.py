"""Tests for the optional handwriting Tier-1 engine (``--tier1 trocr``).

Nothing here downloads weights, touches the network, or needs a GPU -- or even
needs ``transformers``/``torch`` installed. Two seams make that possible and are
themselves part of what is under test:

* availability is answered from the filesystem (``_module_present``), so it can
  be patched in either direction regardless of what the host has installed;
* the heavy work sits behind ``TrOcrEngine._load()``, which returns
  ``(torch, processor, model)`` and is the *only* place the dependencies are
  imported -- replacing it with fakes exercises every line of the decode path
  without a model existing.

This mirrors ``test_tier2.py``'s network isolation: the real path is tested by
driving the parsing/scoring code directly rather than by talking to anything.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from pipeline import ocr as ocr_mod


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class _FakeImage:
    """Stands in for a PIL crop; only ``convert``/``width``/``height`` are used."""

    def __init__(self, width: int = 240, height: int = 48) -> None:
        self.width, self.height = width, height
        self.converted = None

    def convert(self, mode):
        self.converted = mode
        return self


class _FakeTensor:
    """Enough of a torch tensor for the engine: ``.to()`` and ``.tolist()``."""

    def __init__(self, rows=()) -> None:
        self.rows = [list(row) for row in rows]
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self

    def tolist(self):
        return [list(row) for row in self.rows]


class _FakeProcessor:
    def __init__(self, texts) -> None:
        self.texts = list(texts)
        self.batch_sizes = []

    def __call__(self, images=None, return_tensors=None):
        self.batch_sizes.append(len(images))
        self.return_tensors = return_tensors
        return SimpleNamespace(pixel_values=_FakeTensor())

    def batch_decode(self, sequences, skip_special_tokens=False):
        self.skip_special_tokens = skip_special_tokens
        return list(self.texts)


class _FakeModel:
    """A stubbed VisionEncoderDecoderModel.

    ``sequences`` are token ids (post-generation, including any padding) and
    ``transitions`` the per-step log-probabilities ``compute_transition_scores``
    would return for them.
    """

    def __init__(self, sequences, transitions, pad_token_id=0, explode=False) -> None:
        self.sequences = sequences
        self.transitions = transitions
        self.config = SimpleNamespace(pad_token_id=pad_token_id)
        self.explode = explode
        self.generate_kwargs = None

    def generate(self, pixel_values, **kwargs):
        self.generate_kwargs = kwargs
        self.pixel_values = pixel_values
        return SimpleNamespace(sequences=_FakeTensor(self.sequences), scores=object())

    def compute_transition_scores(self, sequences, scores, normalize_logits=True):
        if self.explode:
            raise ValueError("beam search: needs beam_indices")
        self.normalize_logits = normalize_logits
        return _FakeTensor(self.transitions)


class _FakeTorch:
    no_grad = staticmethod(contextlib.nullcontext)


def make_engine(
    texts=("Zollinger",),
    transitions=((-0.1, -0.2),),
    sequences=((5, 7, 9),),
    pad_token_id=0,
    explode=False,
    **kwargs,
):
    """A TrOcrEngine that believes its dependencies exist and never imports them."""
    with mock.patch.object(ocr_mod, "_module_present", return_value=True):
        engine = ocr_mod.TrOcrEngine(**kwargs)
    processor = _FakeProcessor(texts)
    model = _FakeModel(sequences, transitions, pad_token_id, explode)
    # Replace the one method that would import transformers/torch and pull a
    # checkpoint off the network.
    engine._load = lambda: (_FakeTorch(), processor, model)
    return engine, processor, model


# --------------------------------------------------------------------------- #
# Laziness -- the property that keeps the base install and test suite cheap
# --------------------------------------------------------------------------- #


class LazyImportTests(unittest.TestCase):
    def test_importing_ocr_does_not_import_transformers_or_torch(self) -> None:
        """`import pipeline.ocr` must not drag in a multi-hundred-MB dependency.

        ``pipeline.ocr`` is already imported by the time this runs (top of this
        file), so the absence of the modules from ``sys.modules`` is exactly the
        assertion that importing it did not pull them in. On this repo's dev
        machines ``torch`` *is* installed, so this is a real test, not a
        tautology about a missing package.
        """
        for name in ("transformers", "torch"):
            if name in sys.modules:
                self.skipTest(f"{name} was already imported by something else")
        ocr_mod.TrOcrEngine()
        ocr_mod.NullEngine()
        ocr_mod.TesseractEngine()
        for name in ("transformers", "torch"):
            self.assertNotIn(name, sys.modules, f"constructing an engine imported {name}")

    def test_module_present_does_not_import_the_module(self) -> None:
        present = ocr_mod._module_present("json")
        self.assertTrue(present)
        self.assertFalse(ocr_mod._module_present("censusapi_definitely_not_a_module"))


# --------------------------------------------------------------------------- #
# Availability and selection
# --------------------------------------------------------------------------- #


class AvailabilityTests(unittest.TestCase):
    def test_missing_dependencies_are_not_an_exception(self) -> None:
        with mock.patch.object(ocr_mod, "_module_present", return_value=False):
            engine = ocr_mod.TrOcrEngine()
        self.assertFalse(engine.available)
        self.assertEqual("n/a", engine.version)
        self.assertEqual([], engine.words(_FakeImage()))
        self.assertEqual([[], []], engine.words_many([_FakeImage(), _FakeImage()]))

    def test_only_torch_installed_is_still_unavailable(self) -> None:
        with mock.patch.object(
            ocr_mod, "_module_present", side_effect=lambda name: name == "torch"
        ):
            self.assertFalse(ocr_mod.TrOcrEngine().available)

    def test_forced_trocr_without_dependencies_raises_an_actionable_error(self) -> None:
        with mock.patch.object(ocr_mod, "_module_present", return_value=False):
            with self.assertRaises(RuntimeError) as caught:
                ocr_mod.default_engine("trocr")
        message = str(caught.exception)
        self.assertIn("requirements-trocr.txt", message)
        self.assertIn("transformers", message)
        self.assertIn("torch", message)

    def test_forced_trocr_with_dependencies_returns_the_engine(self) -> None:
        with mock.patch.object(ocr_mod, "_module_present", return_value=True):
            engine = ocr_mod.default_engine("trocr")
        self.assertIsInstance(engine, ocr_mod.TrOcrEngine)
        self.assertTrue(engine.available)

    def test_auto_never_selects_trocr(self) -> None:
        """Auto must not pick an engine whose first read downloads gigabytes."""
        ocr_mod._DEFAULT = None
        try:
            with mock.patch.object(ocr_mod, "_module_present", return_value=True):
                with mock.patch.object(ocr_mod.TesseractEngine, "_version", return_value="x"):
                    engine = ocr_mod.default_engine()
        finally:
            ocr_mod._DEFAULT = None
        self.assertNotIsInstance(engine, ocr_mod.TrOcrEngine)

    def test_model_id_and_env_override(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(ocr_mod, "_module_present", return_value=True):
                default = ocr_mod.TrOcrEngine()
        self.assertEqual(ocr_mod.DEFAULT_TROCR_MODEL, default.model_name)
        self.assertEqual(f"trocr/{ocr_mod.DEFAULT_TROCR_MODEL}", default.model_id)

        with mock.patch.dict(
            os.environ, {ocr_mod.TROCR_MODEL_ENV: "/models/census-hwr"}, clear=True
        ):
            with mock.patch.object(ocr_mod, "_module_present", return_value=True):
                tuned = ocr_mod.TrOcrEngine()
        self.assertEqual("/models/census-hwr", tuned.model_name)
        self.assertEqual("trocr//models/census-hwr", tuned.model_id)

    def test_explicit_argument_beats_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {ocr_mod.TROCR_MODEL_ENV: "from-env"}, clear=True):
            with mock.patch.object(ocr_mod, "_module_present", return_value=True):
                engine = ocr_mod.TrOcrEngine("explicit", device="cpu")
        self.assertEqual("explicit", engine.model_name)
        self.assertEqual("cpu", engine.device)


# --------------------------------------------------------------------------- #
# Reading, with a stubbed model
# --------------------------------------------------------------------------- #


class ReadTests(unittest.TestCase):
    def test_words_returns_one_word_spanning_the_whole_crop(self) -> None:
        engine, _, _ = make_engine(texts=("Zollinger",))
        image = _FakeImage(width=240, height=48)
        words = engine.words(image)
        self.assertEqual(1, len(words))
        word = words[0]
        self.assertEqual("Zollinger", word.text)
        self.assertEqual((0, 0, 240, 48), (word.x0, word.y0, word.x1, word.y1))
        self.assertGreaterEqual(word.confidence, 0.0)
        self.assertLessEqual(word.confidence, 1.0)
        self.assertEqual("RGB", image.converted, "TrOCR wants a 3-channel image")

    def test_a_column_of_crops_is_one_batched_call(self) -> None:
        engine, processor, model = make_engine(
            texts=("Zollinger", "Rachel", "Lee W"),
            transitions=((-0.1,), (-0.2,), (-0.3,)),
            sequences=((5,), (6,), (7,)),
        )
        crops = [_FakeImage(200, 40), _FakeImage(200, 44), _FakeImage(200, 41)]
        result = engine.words_many(crops)
        self.assertEqual([1, 1, 1], [len(words) for words in result])
        self.assertEqual(
            ["Zollinger", "Rachel", "Lee W"], [words[0].text for words in result]
        )
        self.assertEqual([3], processor.batch_sizes, "one processor call for the column")
        self.assertEqual(
            ocr_mod.TROCR_MAX_NEW_TOKENS, model.generate_kwargs["max_new_tokens"]
        )
        self.assertTrue(model.generate_kwargs["output_scores"])
        self.assertTrue(model.generate_kwargs["return_dict_in_generate"])

    def test_an_empty_decode_is_no_words(self) -> None:
        """'The model saw nothing' must read as unsettled, not as an empty cell."""
        engine, _, _ = make_engine(
            texts=("", "   ", "Ann"),
            transitions=((-0.1,), (-0.1,), (-0.1,)),
            sequences=((5,), (5,), (5,)),
        )
        result = engine.words_many([_FakeImage(), _FakeImage(), _FakeImage()])
        self.assertEqual([], result[0])
        self.assertEqual([], result[1])
        self.assertEqual(["Ann"], [word.text for word in result[2]])

    def test_whitespace_is_normalised(self) -> None:
        engine, _, _ = make_engine(texts=("  Lee   W\n",))
        self.assertEqual("Lee W", engine.words(_FakeImage())[0].text)

    def test_psm_and_whitelist_are_accepted_and_ignored(self) -> None:
        """A seq2seq decoder has no page-segmentation mode or character set."""
        engine, _, _ = make_engine(texts=("M",))
        words = engine.words(_FakeImage(), psm=6, whitelist="MF")
        self.assertEqual("M", words[0].text)

    def test_no_images_is_no_calls(self) -> None:
        engine, processor, _ = make_engine()
        self.assertEqual([], engine.words_many([]))
        self.assertEqual([], processor.batch_sizes)

    def test_device_is_applied_to_the_batch(self) -> None:
        engine, _, model = make_engine(device="mps")
        engine.words(_FakeImage())
        self.assertEqual("mps", model.pixel_values.moved_to)


# --------------------------------------------------------------------------- #
# Confidence
# --------------------------------------------------------------------------- #


class ConfidenceTests(unittest.TestCase):
    def test_confidence_is_the_geometric_mean_token_probability(self) -> None:
        engine, _, _ = make_engine(
            texts=("Ann",),
            transitions=((-0.1, -0.3),),
            sequences=((1, 4, 9),),
            pad_token_id=0,
        )
        expected = math.exp((-0.1 + -0.3) / 2)
        self.assertAlmostEqual(expected, engine.words(_FakeImage())[0].confidence, places=6)

    def test_padding_after_the_end_of_a_short_answer_is_ignored(self) -> None:
        """Otherwise a short read is punished for the padding it did not choose."""
        engine, _, _ = make_engine(
            texts=("M",),
            transitions=((-0.05, -9.0, -9.0),),
            sequences=((1, 4, 0, 0),),
            pad_token_id=0,
        )
        self.assertAlmostEqual(math.exp(-0.05), engine.words(_FakeImage())[0].confidence, places=6)

    def test_non_finite_scores_are_dropped(self) -> None:
        engine, _, _ = make_engine(
            texts=("Ann",),
            transitions=((-0.2, float("-inf")),),
            sequences=((1, 7, 8),),
            pad_token_id=None,
        )
        self.assertAlmostEqual(math.exp(-0.2), engine.words(_FakeImage())[0].confidence, places=6)

    def test_confidence_falls_back_when_scores_are_unavailable(self) -> None:
        engine, _, _ = make_engine(texts=("Ann",), explode=True)
        word = engine.words(_FakeImage())[0]
        self.assertEqual(ocr_mod.TROCR_FALLBACK_CONFIDENCE, word.confidence)

    def test_confidence_falls_back_when_every_score_is_dropped(self) -> None:
        engine, _, _ = make_engine(
            texts=("Ann",),
            transitions=(((-1.0),),),
            sequences=((0,),),
            pad_token_id=0,
        )
        self.assertEqual(
            ocr_mod.TROCR_FALLBACK_CONFIDENCE, engine.words(_FakeImage())[0].confidence
        )

    def test_confidence_stays_in_range(self) -> None:
        """A positive log-prob from a quirky backend must not exceed 1.0."""
        engine, _, _ = make_engine(
            texts=("Ann",), transitions=((0.5, 0.5),), sequences=((1, 2, 3),)
        )
        self.assertEqual(1.0, engine.words(_FakeImage())[0].confidence)


# --------------------------------------------------------------------------- #
# The capability flag other engines rely on
# --------------------------------------------------------------------------- #


class CapabilityFlagTests(unittest.TestCase):
    def test_strip_capable_engines_are_unchanged(self) -> None:
        self.assertTrue(ocr_mod.OcrEngine.batches_columns)
        self.assertTrue(ocr_mod.TesseractEngine.batches_columns)
        self.assertTrue(ocr_mod.NullEngine.batches_columns)

    def test_the_htr_engine_opts_out_of_strips(self) -> None:
        self.assertFalse(ocr_mod.TrOcrEngine.batches_columns)

    def test_default_words_many_loops_over_words(self) -> None:
        class _Counting(ocr_mod.OcrEngine):
            available = True

            def __init__(self) -> None:
                self.seen = []

            def words(self, image, *, psm=6, whitelist=None):
                self.seen.append((image, psm, whitelist))
                return [ocr_mod.Word(str(image), 1.0, 0, 0, 1, 1)]

        engine = _Counting()
        result = engine.words_many(["a", "b"], psm=4, whitelist="XY")
        self.assertEqual(["a", "b"], [words[0].text for words in result])
        self.assertEqual([("a", 4, "XY"), ("b", 4, "XY")], engine.seen)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
