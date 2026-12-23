"""A dedicated classifier for the schedule's single-character columns.

Every engine in the 13-model matrix (``docs/tier2-model-matrix.md``) failed the
one-character cells: tesseract returns punctuation salad for a hand-written
``M``, and even frontier VLMs misread sex/checkbox columns at high rates. The
matrix's own conclusion is that these columns "are candidates for a dedicated
classifier rather than any OCR/VLM path".

That is what this module is the plumbing for. A ``single_mark`` cell is not a
transcription problem -- it is a **classification** problem over a closed set of
two to nine known answers (``pipeline.codes.MARK_CODES``). Routing those cells
here instead of to an OCR engine has two payoffs:

* it removes ~24 columns' worth of cells from every OCR tier's workload; and
* it makes a confidently-wrong answer structurally harder, because the
  classifier can only ever return a member of the column's own code set. An OCR
  engine that hallucinates ``O`` in the Sex column sails through the plausibility
  check by accident; a classifier that was only ever offered ``M``/``F`` cannot
  make that mistake.

Layering
--------

``vocabulary_for()`` is a *lookup*, not a second source of truth: which columns
are single-mark comes from :func:`pipeline.layout.strategy_for`, and what their
answers are comes from :mod:`pipeline.codes`. This module adds routing only.

:class:`CharClassifier` mirrors :class:`pipeline.ocr.OcrEngine` closely enough
that Tier-1's availability/fallback idiom carries over unchanged: a classifier
that is unavailable, or that has no opinion, yields ``(None, 0.0)`` and the cell
escalates to Tier-2 exactly as an unreadable OCR cell does today.

What is *not* here
------------------

A trained model. Training one on weakly-labelled 1940 index data is tracked
separately; this module deliberately carries no torch/scikit-learn dependency
(``pipeline/requirements.txt`` is Pillow + numpy + pyarrow, and stays that way).
Two implementations ship instead:

* :class:`InkFeatureClassifier` -- a deterministic, dependency-free baseline
  that compares the cell's ink to rendered prototypes of the column's codes and
  is built to **abstain** rather than guess; and
* :class:`TrainedCharClassifier` -- the drop-in slot for the future model, an
  env-var-pointed checkpoint loaded lazily (the ``CENSUSAPI_TROCR_MODEL`` /
  ``_module_present()`` pattern from :mod:`pipeline.ocr`). Until a checkpoint
  format exists it reports ``available = False`` and defers on every cell, which
  is the honest behaviour and needs no call-site change to replace.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import codes as codes_mod
from .layout import SINGLE_MARK

#: Env override pointing at a trained single-character checkpoint (a directory
#: or file). Mirrors :data:`pipeline.ocr.TROCR_MODEL_ENV`: pointing this at a
#: model is the whole configuration surface, no code change needed.
CHARCLASS_MODEL_ENV = "CENSUSAPI_CHARCLASS_MODEL"

#: Env override for the compute device of a future trained checkpoint.
CHARCLASS_DEVICE_ENV = "CENSUSAPI_CHARCLASS_DEVICE"

# --- baseline tuning -------------------------------------------------------- #

#: Side of the square ink-density grid the baseline compares. Coarse on purpose:
#: it is describing the gross shape of a pencil mark on microfilm, not a glyph.
GRID = 12

#: Ink threshold, as a fraction of the crop's own paper level. Same adaptive
#: measure (and same numbers) as :func:`pipeline.tier1.interior_ink_fraction`,
#: repeated here rather than imported to keep this module free of a circular
#: dependency on the Tier-1 pass that calls it.
PAPER_PERCENTILE = 85
INK_LEVEL = 0.62

#: Below this fraction of inked pixels the crop is treated as blank. The Tier-1
#: ink gate should already have caught those, but a faint pencil ditto can slip
#: under it (``BLANK_CONFIDENCE`` is 0.97, not 1.0, for exactly this reason), so
#: the classifier must degrade rather than divide by zero.
MIN_INK_FRACTION = 0.004

#: A best match below this similarity is not a match at all -- the mark does not
#: look like anything in the column's vocabulary.
MIN_SIMILARITY = 0.55

#: Two candidates this close are indistinguishable; abstain instead of guessing.
MIN_MARGIN = 0.03

#: Margin at which the baseline is willing to report full confidence.
FULL_MARGIN = 0.18

#: Weight of the ink-bbox aspect ratio against the shape grid. The grid is
#: stretched to a square, which is what lets a large and a small ``M`` match --
#: and is also what would let a lone ``Y`` match ``Yes``. Aspect puts that back.
ASPECT_WEIGHT = 0.15


# --------------------------------------------------------------------------- #
# Column vocabulary lookup
# --------------------------------------------------------------------------- #


def vocabulary_for(column_name: str) -> Optional[Tuple[str, ...]]:
    """The closed set of answers for a single-mark column, or ``None``.

    ``None`` means "not classifiable by this module" and the caller must leave
    the cell on its existing OCR path. Two cases produce it:

    * the column is not single-mark at all (no entry in
      :data:`pipeline.codes.MARK_CODES`); and
    * the column's answers are a *pattern* rather than a set. Column 14,
      highest grade completed, is the only one: ``GRADE_PATTERN`` admits
      ``None``, grades 1-8, ``H-1``..``H-4`` and ``C-1``..``C-5``. Those 18
      alternatives could be enumerated, but they are one- and two-glyph strings
      spanning digits and letters -- the hardest discrimination on the page and
      the one where a wrong answer is least visible -- so the first cut of this
      module declines the column rather than mis-routing it. It keeps the
      existing OCR + ``GRADE_PATTERN`` plausibility path.
    """
    if column_name in codes_mod.PATTERNS:
        return None
    return codes_mod.codes_for(column_name)


def pattern_columns() -> Tuple[str, ...]:
    """Single-mark columns deliberately excluded from classification (see above)."""
    return tuple(sorted(codes_mod.PATTERNS))


def column_vocabularies(layout: dict) -> Dict[str, Optional[Tuple[str, ...]]]:
    """Every ``single_mark`` column of a layout mapped to its vocabulary.

    The *column classification map*: keys come from the layout (via
    :func:`pipeline.layout.strategy_for`), values from :mod:`pipeline.codes`. A
    ``None`` value is a column that is single-mark on the paper but has no
    closed vocabulary here -- see :func:`vocabulary_for`.
    """
    from . import layout as layout_mod  # noqa: PLC0415 - avoids an import cycle

    out: Dict[str, Optional[Tuple[str, ...]]] = {}
    for pool in ("columns", "supplementary_columns"):
        for column in layout.get(pool) or ():
            if layout_mod.strategy_for(column) == SINGLE_MARK:
                out[column["name"]] = vocabulary_for(column["name"])
    return out


def routable_vocabulary(classifier: Optional["CharClassifier"], cell) -> Optional[Tuple[str, ...]]:
    """Vocabulary to classify ``cell`` with, or ``None`` to leave it on OCR.

    One predicate, so the Tier-1 routing branch is a single ``if``: a cell is
    routed here only when a usable classifier was supplied, the cell really is
    single-mark, and the column has a closed vocabulary.
    """
    if classifier is None or not getattr(classifier, "available", False):
        return None
    if getattr(cell, "strategy", None) != SINGLE_MARK:
        return None
    return vocabulary_for(getattr(cell, "column_name", ""))


# --------------------------------------------------------------------------- #
# The interface
# --------------------------------------------------------------------------- #


class CharClassifier:
    """Interface every single-character classifier implements.

    Deliberately shaped like :class:`pipeline.ocr.OcrEngine`: ``available`` /
    ``name`` / ``version``, one method that answers for one image, and a
    ``*_many`` batch form that defaults to a loop.
    """

    name = "abstract"
    available = False
    version = "n/a"

    @property
    def model_id(self) -> str:
        return f"charclass/{self.name}"

    def classify(self, image, vocabulary: Sequence[str]) -> Tuple[Optional[str], float]:
        """Classify one cell crop against a column's closed vocabulary.

        Returns ``(label, confidence)`` where ``label`` is a member of
        ``vocabulary`` or ``None``. ``None`` is "no opinion" -- the analogue of
        an OCR engine returning no words -- and forces Tier-2 escalation. An
        implementation must prefer it to a guess: a low-confidence right answer
        and a confident wrong one cost the same at Tier 2, but only one of them
        can corrupt the output.

        Must not raise on a blank, degenerate or unreadable crop.
        """
        raise NotImplementedError

    def classify_many(
        self, images: Sequence[Any], vocabulary: Sequence[str]
    ) -> List[Tuple[Optional[str], float]]:
        """Classify several crops of the *same* column, in order."""
        return [self.classify(image, vocabulary) for image in images]


class NullCharClassifier(CharClassifier):
    """No classification at all -- every cell defers to the OCR/Tier-2 path."""

    name = "null"
    available = False
    version = "n/a"

    def classify(self, image, vocabulary: Sequence[str]) -> Tuple[Optional[str], float]:
        return None, 0.0


# --------------------------------------------------------------------------- #
# Caller-side discipline
# --------------------------------------------------------------------------- #


def classify_cell(
    classifier: CharClassifier, image, column_name: str, vocabulary: Sequence[str]
) -> Tuple[Optional[str], float]:
    """Call a classifier and enforce the contract on what comes back.

    The classifier's answer is not trusted on its own account:

    * a label outside ``vocabulary`` is discarded as no-opinion. This is the
      same discipline :func:`pipeline.tier1.plausibility` already applies to OCR
      text, and it has to hold here too -- a trained model that overfits, or
      that predicts a class it saw in another column, must not be able to write
      an illegal answer into the output;
    * confidence is clamped to 0-1; and
    * the label is canonicalised through :func:`pipeline.codes.normalise_mark`,
      so a ``Y`` from a yes/no column lands in the Parquet as ``Yes`` exactly as
      an OCR read of the same cell would.
    """
    try:
        label, confidence = classifier.classify(image, tuple(vocabulary))
    except NotImplementedError:  # an interface subclass that never implemented it
        return None, 0.0
    if label is None or label not in tuple(vocabulary):
        return None, 0.0
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return None, 0.0
    if confidence != confidence:  # NaN
        return None, 0.0
    text, _ = codes_mod.normalise_mark(column_name, label)
    return text, max(0.0, min(1.0, confidence))


# --------------------------------------------------------------------------- #
# Deterministic baseline
# --------------------------------------------------------------------------- #


def _module_present(name: str) -> bool:
    """Is ``name`` importable, *without* importing it? (as in :mod:`pipeline.ocr`)"""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - malformed install
        return False


def ink_features(image) -> Optional[Tuple[List[float], float, float]]:
    """Reduce a cell crop to ``(shape_grid, aspect, ink_fraction)``.

    The crop is binarised against *its own* paper level (microfilm frames are
    dark and low-contrast, so a fixed 8-bit threshold reads blank paper as ink),
    cropped to the ink bounding box, and resampled to a
    :data:`GRID` x :data:`GRID` density map normalised to unit length. Cropping
    to the ink and stretching to a square is what makes the measure invariant to
    where in the cell the enumerator wrote and how big -- both of which vary far
    more than the shape of the mark does.

    ``None`` when there is no usable ink (a blank or degenerate crop).
    """
    import numpy as np  # noqa: PLC0415 - optional dependency
    from PIL import Image  # noqa: PLC0415 - optional dependency

    grey = image if getattr(image, "mode", None) == "L" else image.convert("L")
    array = np.asarray(grey, dtype=np.float32)
    if array.size == 0 or array.ndim != 2:
        return None
    paper = float(np.percentile(array, PAPER_PERCENTILE))
    mask = array < paper * INK_LEVEL
    fraction = float(mask.mean())
    if fraction < MIN_INK_FRACTION:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:  # pragma: no cover - implied by fraction
        return None
    window = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    height, width = window.shape
    patch = Image.fromarray((window * 255).astype(np.uint8)).resize(
        (GRID, GRID), Image.BILINEAR
    )
    vector = np.asarray(patch, dtype=np.float32).reshape(-1) / 255.0
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:  # pragma: no cover - implied by fraction
        return None
    return (vector / norm).tolist(), float(width) / float(height), fraction


_PROTOTYPES: Dict[Tuple[str, ...], List[Tuple[str, List[float], float]]] = {}


def _render(code: str):
    """Render one code as a clean glyph image, for use as a shape prototype."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415 - optional dependency

    # Pillow's bundled bitmap font: always present, identical on every install,
    # and no system font lookup. It is tiny, so the render is upscaled before
    # the (coarse) feature grid is taken from it.
    font = ImageFont.load_default()
    canvas = Image.new("L", (16 * len(code) + 8, 24), 255)
    ImageDraw.Draw(canvas).text((4, 4), code, fill=0, font=font)
    return canvas.resize((canvas.width * 8, canvas.height * 8), Image.LANCZOS)


def _prototypes(vocabulary: Tuple[str, ...]) -> List[Tuple[str, List[float], float]]:
    """``(code, shape_grid, aspect)`` for each code, rendered once per vocabulary."""
    cached = _PROTOTYPES.get(vocabulary)
    if cached is None:
        cached = []
        for code in vocabulary:
            features = ink_features(_render(code))
            if features is None:  # pragma: no cover - a code that renders blank
                continue
            vector, aspect, _ = features
            cached.append((code, vector, aspect))
        _PROTOTYPES[vocabulary] = cached
    return cached


def _similarity(
    vector: Sequence[float], aspect: float, other: Sequence[float], other_aspect: float
) -> float:
    """Shape agreement in 0-1: cosine of the density grids, tempered by aspect."""
    dot = sum(a * b for a, b in zip(vector, other))
    shape = max(0.0, min(1.0, dot))
    ratio = min(aspect, other_aspect) / max(aspect, other_aspect, 1e-6)
    return (1.0 - ASPECT_WEIGHT) * shape + ASPECT_WEIGHT * max(0.0, min(1.0, ratio))


class InkFeatureClassifier(CharClassifier):
    """Deterministic baseline: ink shape vs. rendered prototypes of the codes.

    No model, no training, no new dependency -- numpy and Pillow, both already
    required. The cell's ink is reduced by :func:`ink_features` to a coarse
    density grid plus an aspect ratio, and scored against the same reduction of
    a rendered glyph for every code the column allows.

    **This baseline is built to abstain.** Printed prototypes are a weak model of
    pencil handwriting, so it answers only when the best candidate both looks
    like the mark (:data:`MIN_SIMILARITY`) and beats the runner-up by a real
    margin (:data:`MIN_MARGIN`); otherwise it returns ``(None, 0.0)`` and the
    cell escalates. Confidence scales with that margin, so a two-way tie between
    ``M`` and ``F`` cannot come back at 0.9 the way tesseract's does. Its value
    is (a) settling the cells that are genuinely unambiguous at zero marginal
    cost and (b) being the reference the trained model has to beat.
    """

    name = "ink-features"

    def __init__(self) -> None:
        self.available = _module_present("numpy") and _module_present("PIL")
        self.version = f"grid{GRID}" if self.available else "n/a"

    def classify(self, image, vocabulary: Sequence[str]) -> Tuple[Optional[str], float]:
        vocabulary = tuple(vocabulary or ())
        if not self.available or not vocabulary or image is None:
            return None, 0.0
        try:
            features = ink_features(image)
        except (ValueError, TypeError, OSError):  # a degenerate or unreadable crop
            return None, 0.0
        except ImportError:  # numpy/Pillow found on disk but not importable
            self.available = False
            return None, 0.0
        if features is None:
            return None, 0.0  # blank or near-blank: no opinion, not a guess
        vector, aspect, _ = features
        scored = sorted(
            (
                (_similarity(vector, aspect, proto, proto_aspect), code)
                for code, proto, proto_aspect in _prototypes(vocabulary)
            ),
            reverse=True,
        )
        if not scored:  # pragma: no cover - every code failed to render
            return None, 0.0
        best_score, best_code = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_score - runner_up
        if best_score < MIN_SIMILARITY or margin < MIN_MARGIN:
            return None, 0.0
        confidence = best_score * min(1.0, margin / FULL_MARGIN)
        return best_code, round(max(0.0, min(1.0, confidence)), 4)


# --------------------------------------------------------------------------- #
# The slot a trained model drops into
# --------------------------------------------------------------------------- #


class TrainedCharClassifier(CharClassifier):
    """A trained single-character model, loaded from a checkpoint path.

    The point of this class existing before the model does is that adopting the
    model is then a *configuration* change, not a code change: point
    :data:`CHARCLASS_MODEL_ENV` at a checkpoint and Tier-1 routes single-mark
    cells through it. Everything the future model needs is already fixed here --
    where the checkpoint comes from, that its dependencies are imported lazily
    (never at module import or construction, following
    :class:`pipeline.ocr.TrOcrEngine`), and that its output is a member of the
    column's vocabulary or nothing.

    Until :meth:`_load` is implemented against a real checkpoint format, the
    classifier reports ``available = False`` and defers on every cell, so a run
    configured with it behaves exactly like a run with no classifier: the cells
    escalate to Tier-2 and the report says honestly what produced the numbers.
    """

    name = "trained"

    def __init__(self, checkpoint: Optional[str] = None, *, device: Optional[str] = None) -> None:
        self.checkpoint = checkpoint or os.environ.get(CHARCLASS_MODEL_ENV) or ""
        self.device = device or os.environ.get(CHARCLASS_DEVICE_ENV) or None
        self.available = False  # see _load(): no checkpoint format exists yet
        self.version = "n/a"
        self._model = None

    @property
    def model_id(self) -> str:
        return f"charclass/{self.checkpoint}" if self.checkpoint else "charclass/trained"

    def _load(self):
        """Build the model, once. **The single method a trained model implements.**

        It must import its dependencies here (lazily, as
        :meth:`pipeline.ocr.TrOcrEngine._load` does) and set ``available`` and
        ``version``. Returning ``None`` means "no model", which is today's
        answer and the reason :meth:`classify` defers.
        """
        return None

    def classify(self, image, vocabulary: Sequence[str]) -> Tuple[Optional[str], float]:
        if not self.available or self._load() is None:
            return None, 0.0
        raise NotImplementedError(  # pragma: no cover - unreachable until _load lands
            "TrainedCharClassifier._load() returned a model but classify() was "
            "not implemented for it"
        )


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #


def default_classifier(force: Optional[str] = None) -> CharClassifier:
    """Resolve a classifier by name, mirroring :func:`pipeline.ocr.default_engine`.

    ``force`` accepts ``"ink"``, ``"trained"`` or ``"null"``. With no argument
    the answer is :class:`NullCharClassifier` -- classification is opt-in, and
    the pipeline's default single-mark path stays the OCR + plausibility one it
    has always been.
    """
    if force in (None, "null", "none", ""):
        return NullCharClassifier()
    if force == "ink":
        return InkFeatureClassifier()
    if force == "trained":
        classifier = TrainedCharClassifier()
        if not classifier.available:
            raise RuntimeError(
                "the trained single-character classifier was requested but no "
                "usable checkpoint was loaded. Point "
                f"{CHARCLASS_MODEL_ENV} at one, or use the dependency-free "
                "baseline instead (--charclass ink)."
            )
        return classifier
    raise ValueError(f"unknown character classifier {force!r}")
