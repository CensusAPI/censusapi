"""Tier-1 OCR engines: a ``tesseract`` wrapper and an optional HTR model.

The default engine deliberately shells out to ``tesseract`` and parses its TSV
output rather than depending on ``pytesseract``. The TSV gives per-word bounding
boxes *and* per-word confidences, which is exactly what the pipeline needs to
(a) attribute words back to the cell they came from when several cells are OCR'd
in one batch and (b) report an honest per-cell confidence. Adding ``pytesseract``
would buy nothing but a dependency -- the system ``tesseract`` binary is the real
requirement either way, and it is declared in ``pipeline/requirements.txt``.

Every engine is *optional*: :class:`NullEngine` stands in when nothing is
installed, so the rest of the pipeline (registration fallback, ink gating,
Tier-2 escalation, Parquet, grading) still runs end to end and the report says
honestly which backend produced the numbers.

:class:`TrOcrEngine` is the handwriting-recognition backend (``--tier1 trocr``).
Its dependencies (``transformers``, ``torch``) are heavy and optional, declared
in ``pipeline/requirements-trocr.txt``, and imported *lazily* -- importing this
module, or constructing any engine, never imports them.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import math
import os
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

#: Env override for a tesseract in a non-standard location.
TESSERACT_ENV = "CENSUSAPI_TESSERACT"

#: Env override for the HTR checkpoint: a Hugging Face model id or a local
#: directory. Pointing this at a fine-tuned checkpoint needs no code change.
TROCR_MODEL_ENV = "CENSUSAPI_TROCR_MODEL"
#: Env override for the torch device ("mps", "cuda", "cpu"); auto-detected
#: when unset.
TROCR_DEVICE_ENV = "CENSUSAPI_TROCR_DEVICE"

#: Zero-shot handwriting checkpoint. Single-line input, which is exactly the
#: shape of a registered cell crop.
DEFAULT_TROCR_MODEL = "microsoft/trocr-large-handwritten"

#: A census cell holds a name, a place or a short code -- not a paragraph.
#: Bounding the decode keeps a hallucinating model from running to the length
#: limit on every crop.
TROCR_MAX_NEW_TOKENS = 32

#: Fallback when a sequence probability cannot be derived from the generation
#: scores (older/newer transformers, beam search, a stubbed model...). It is a
#: deliberate "no opinion" value rather than a confident one.
TROCR_FALLBACK_CONFIDENCE = 0.5

_TSV_TEXT = "text"
_TSV_CONF = "conf"


@dataclass(frozen=True)
class Word:
    """One OCR word, in the coordinate space of the image handed to the engine."""

    text: str
    confidence: float  # 0.0 - 1.0
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def y_centre(self) -> float:
        return (self.y0 + self.y1) / 2.0


class OcrEngine:
    """Interface every Tier-1 OCR backend implements."""

    name = "abstract"
    available = False
    version = "n/a"

    #: Can this engine read a whole *column strip* -- many cells of one column
    #: pasted into one tall image -- and return words with bounding boxes
    #: accurate enough to attribute each word back to its cell?
    #:
    #: True for tesseract, whose TSV output *is* per-word boxes measured from
    #: the image it was handed. False for a seq2seq HTR model, which decodes one
    #: line image to one string with no word-level geometry at all (see
    #: :class:`TrOcrEngine`). :func:`pipeline.tier1.read_page` reads this flag to
    #: choose between strip batching and per-cell crops.
    batches_columns = True

    def words(self, image, *, psm: int = 6, whitelist: Optional[str] = None) -> List[Word]:
        raise NotImplementedError

    def words_many(
        self,
        images: Sequence[Any],
        *,
        psm: int = 6,
        whitelist: Optional[str] = None,
    ) -> List[List[Word]]:
        """Read several images, returning one word list per image, in order.

        The default is a plain loop; an engine whose backend supports real
        batching (a batched ``pixel_values`` tensor, say) overrides this so a
        column's worth of cells costs one model call rather than N.
        """
        return [self.words(image, psm=psm, whitelist=whitelist) for image in images]


class NullEngine(OcrEngine):
    """No OCR at all -- used when ``tesseract`` is absent.

    Returns no words for every request, which makes every non-blank cell read as
    "ink present, nothing recognised" at zero confidence. Those cells then escalate
    to Tier-2 exactly as a genuinely unreadable cell would, so the pipeline's
    behaviour degrades honestly instead of failing.
    """

    name = "null"
    available = False
    version = "n/a"

    def words(self, image, *, psm: int = 6, whitelist: Optional[str] = None) -> List[Word]:
        return []


class TesseractEngine(OcrEngine):
    """Conventional OCR via the ``tesseract`` CLI (DESIGN.md §4 Tier 1)."""

    name = "tesseract"

    def __init__(self, binary: Optional[str] = None, timeout: float = 120.0) -> None:
        self.binary = binary or os.environ.get(TESSERACT_ENV) or shutil.which("tesseract")
        self.timeout = timeout
        self.available = bool(self.binary)
        self.version = self._version() if self.available else "n/a"

    def _version(self) -> str:
        try:
            out = subprocess.run(
                [self.binary, "--version"], capture_output=True, text=True, timeout=20
            )
        except (OSError, subprocess.SubprocessError):  # pragma: no cover
            return "unknown"
        first = (out.stdout or out.stderr or "").strip().splitlines()
        return first[0].strip() if first else "unknown"

    @property
    def model_id(self) -> str:
        return f"tesseract/{self.version.split()[-1] if self.version != 'n/a' else 'n/a'}"

    def words(self, image, *, psm: int = 6, whitelist: Optional[str] = None) -> List[Word]:
        if not self.available:
            return []
        with tempfile.TemporaryDirectory(prefix="censusapi-ocr-") as tmp:
            path = os.path.join(tmp, "cell.png")
            image.save(path)
            argv = [self.binary, path, "stdout", "--psm", str(psm)]
            if whitelist:
                argv += ["-c", f"tessedit_char_whitelist={whitelist}"]
            argv.append("tsv")
            try:
                proc = subprocess.run(
                    argv, capture_output=True, text=True, timeout=self.timeout
                )
            except subprocess.SubprocessError:  # pragma: no cover - timeout/OS level
                return []
        if proc.returncode != 0:
            return []
        return parse_tsv(proc.stdout)


def parse_tsv(text: str) -> List[Word]:
    """Parse tesseract's ``tsv`` output into words.

    Tolerates both the integer confidences of older tesseract builds and the
    float confidences of 5.x, and drops the ``-1`` rows tesseract emits for
    block/paragraph/line structure.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    header = lines[0].split("\t")
    try:
        idx = {name: header.index(name) for name in ("left", "top", "width", "height", _TSV_CONF)}
    except ValueError:
        return []
    text_idx = len(header) - 1 if header[-1] == _TSV_TEXT else header.index(_TSV_TEXT)
    words: List[Word] = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) < len(header):
            continue
        raw = fields[text_idx].strip()
        if not raw:
            continue
        try:
            conf = float(fields[idx[_TSV_CONF]])
            left = int(float(fields[idx["left"]]))
            top = int(float(fields[idx["top"]]))
            w = int(float(fields[idx["width"]]))
            h = int(float(fields[idx["height"]]))
        except ValueError:
            continue
        if conf < 0:
            continue
        words.append(
            Word(
                text=raw,
                confidence=max(0.0, min(1.0, conf / 100.0)),
                x0=left,
                y0=top,
                x1=left + w,
                y1=top + h,
            )
        )
    return words


# --------------------------------------------------------------------------- #
# Handwriting recognition (TrOCR and compatible seq2seq checkpoints)
# --------------------------------------------------------------------------- #


def _module_present(name: str) -> bool:
    """Is ``name`` importable, *without* importing it?

    ``find_spec`` locates the module on disk and stops there. That matters: a
    bare ``import torch`` costs seconds and hundreds of MB, and this question is
    asked on every run, including runs that will never touch the model.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - malformed install
        return False


def _dist_version(name: str) -> str:
    """Installed version of a distribution, read from metadata (no import)."""
    try:
        return importlib.metadata.version(name)
    except Exception:  # pragma: no cover - metadata-less install
        return "unknown"


class TrOcrEngine(OcrEngine):
    """Handwriting recognition via a Hugging Face TrOCR checkpoint.

    Phase 0 measured tesseract at 0/18 exact on handwritten cells: it settles
    blanks and nothing else, so every inked cell escalates to the paid tier.
    This engine exists to attack that -- a transformer HTR model whose native
    input, a single line image, is exactly the shape of a registered cell crop.

    **Why this engine opts out of column-strip batching.** Tier-1's default
    batching pastes many cells of one column into one tall strip and attributes
    each returned word back to a cell by its vertical position
    (:func:`pipeline.tier1._assign`). A seq2seq HTR model cannot participate in
    that contract in either direction: it emits one string per image with no
    word geometry, so there is nothing to attribute; and a multi-cell strip is
    out of distribution for a model trained on single lines. So
    ``batches_columns`` is ``False`` and :meth:`words_many` takes the whole
    column's crops instead -- still *one model call per column*, because the
    crops go through ``generate()`` as a single batched ``pixel_values`` tensor,
    but with one decoded string per cell. Each returned :class:`Word` spans its
    whole crop (``0, 0, width, height``), so a caller that does route these
    through ``_assign`` still gets the right answer.

    Both ``transformers`` and ``torch`` are imported lazily, on the first read,
    never at module import or engine construction: ``available`` is answered
    from the filesystem, and a run that only wants ``--tier1 tesseract`` never
    pays for them.
    """

    name = "trocr"
    batches_columns = False

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        device: Optional[str] = None,
        max_new_tokens: int = TROCR_MAX_NEW_TOKENS,
    ) -> None:
        self.model_name = model or os.environ.get(TROCR_MODEL_ENV) or DEFAULT_TROCR_MODEL
        self.device = device or os.environ.get(TROCR_DEVICE_ENV) or None
        self.max_new_tokens = max_new_tokens
        self.available = _module_present("transformers") and _module_present("torch")
        self.version = (
            f"transformers {_dist_version('transformers')} / torch {_dist_version('torch')}"
            if self.available
            else "n/a"
        )
        self._torch = None
        self._processor = None
        self._model = None

    @property
    def model_id(self) -> str:
        return f"trocr/{self.model_name}"

    # -- lazy loading ------------------------------------------------------- #

    def _load(self):
        """Import the dependencies and build the processor+model, once.

        Returns ``(torch, processor, model)``. The first call downloads the
        checkpoint if it is not already in the Hugging Face cache -- which is
        why no test ever reaches this method.
        """
        if self._model is None:
            import torch  # noqa: PLC0415 - optional, heavy, deliberately lazy
            from transformers import (  # noqa: PLC0415 - ditto
                TrOCRProcessor,
                VisionEncoderDecoderModel,
            )

            major = _dist_version("transformers").split(".")[0]
            if major.isdigit() and int(major) >= 5:
                warnings.warn(
                    "transformers>=5 has a TrOCR tokenizer regression; "
                    "pipeline/requirements-trocr.txt pins 'transformers<5'.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            device = self.device or _pick_device(torch)
            processor = TrOCRProcessor.from_pretrained(self.model_name)
            model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
            model.to(device)
            model.eval()

            self._torch, self._processor, self._model = torch, processor, model
            self.device = device
        return self._torch, self._processor, self._model

    # -- reading ------------------------------------------------------------ #

    def words(self, image, *, psm: int = 6, whitelist: Optional[str] = None) -> List[Word]:
        return self.words_many([image], psm=psm, whitelist=whitelist)[0]

    def words_many(
        self,
        images: Sequence[Any],
        *,
        psm: int = 6,
        whitelist: Optional[str] = None,
    ) -> List[List[Word]]:
        """Decode a batch of single-line crops in one ``generate()`` call.

        ``psm`` and ``whitelist`` are tesseract's dials and have no analogue
        here -- a seq2seq decoder has no page-segmentation mode, and constraining
        its vocabulary per column would need a logits processor rather than a
        character set. They are accepted (the interface is shared) and ignored;
        Tier-1's column-aware plausibility still rejects an answer that cannot
        be legal for the column, which is where the whitelist earned its keep.
        """
        if not self.available or not images:
            return [[] for _ in images]
        out: List[List[Word]] = []
        for image, (text, confidence) in zip(images, self._decode(images)):
            text = " ".join((text or "").split())
            if not text:
                out.append([])
                continue
            out.append([
                Word(
                    text=text,
                    confidence=confidence,
                    x0=0,
                    y0=0,
                    x1=int(getattr(image, "width", 0) or 0),
                    y1=int(getattr(image, "height", 0) or 0),
                )
            ])
        return out

    def _decode(self, images: Sequence[Any]) -> List[Tuple[str, float]]:
        torch, processor, model = self._load()
        rgb = [image.convert("RGB") for image in images]
        pixel_values = processor(images=rgb, return_tensors="pt").pixel_values
        if self.device:
            pixel_values = pixel_values.to(self.device)
        with torch.no_grad():
            generated = model.generate(
                pixel_values,
                max_new_tokens=self.max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True,
            )
        texts = processor.batch_decode(generated.sequences, skip_special_tokens=True)
        confidences = _sequence_confidences(model, generated, len(rgb))
        return list(zip(texts, confidences))


def _pick_device(torch) -> str:
    """Best available torch device. The Studio has MPS; CI and laptops have CPU."""
    try:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - exotic/partial torch builds
        pass
    return "cpu"


def _sequence_confidences(model, generated, count: int) -> List[float]:
    """Turn a generation's per-step scores into one 0-1 number per sequence.

    ``compute_transition_scores`` gives the log-probability the model assigned
    to each token it actually emitted. The geometric mean of those (``exp`` of
    their mean) is the per-token probability of the answer -- length-independent,
    unlike the raw sequence probability, so a two-token "Ann" and a nine-token
    surname are comparable. That lands in the same 0-1 space as tesseract's
    ``conf/100``, so :mod:`pipeline.tier1` can multiply it by plausibility and
    compare it against the escalation threshold without special-casing engines.

    Everything here is best-effort: any shape or API surprise falls back to
    :data:`TROCR_FALLBACK_CONFIDENCE` rather than failing a page.
    """
    fallback = [TROCR_FALLBACK_CONFIDENCE] * count
    try:
        transitions = model.compute_transition_scores(
            generated.sequences, generated.scores, normalize_logits=True
        ).tolist()
        sequences = generated.sequences.tolist()
    except Exception:
        return fallback
    pad_id = getattr(getattr(model, "config", None), "pad_token_id", None)
    out: List[float] = []
    for index in range(count):
        try:
            row = list(transitions[index])
            tokens = list(sequences[index])[-len(row):] if row else []
        except (IndexError, TypeError):
            out.append(TROCR_FALLBACK_CONFIDENCE)
            continue
        kept = [
            float(score)
            for token, score in zip(tokens, row)
            if math.isfinite(float(score)) and (pad_id is None or token != pad_id)
        ]
        if not kept:
            out.append(TROCR_FALLBACK_CONFIDENCE)
            continue
        out.append(max(0.0, min(1.0, math.exp(sum(kept) / len(kept)))))
    return out


_DEFAULT: Optional[OcrEngine] = None


def default_engine(force: Optional[str] = None) -> OcrEngine:
    """Resolve the Tier-1 engine once per process.

    ``force`` accepts ``"tesseract"``, ``"trocr"`` or ``"null"`` so a caller (or
    a test) can pin the backend instead of depending on what happens to be
    installed.

    ``"trocr"`` is never chosen automatically, even with its dependencies
    present: the first read downloads a multi-GB checkpoint and wants a GPU. It
    has to be asked for.
    """
    global _DEFAULT
    if force == "null":
        return NullEngine()
    if force == "trocr":
        engine = TrOcrEngine()
        if not engine.available:
            raise RuntimeError(
                "the trocr Tier-1 engine was requested but 'transformers' and/or "
                "'torch' are not importable. They are optional and not part of "
                "the base install: "
                "./.venv/bin/pip install -r pipeline/requirements-trocr.txt "
                "(or run with --tier1 tesseract / --tier1 null instead). Point "
                f"{TROCR_MODEL_ENV} at a local checkpoint to avoid downloading "
                f"{DEFAULT_TROCR_MODEL}."
            )
        return engine
    if force == "tesseract":
        engine = TesseractEngine()
        if not engine.available:
            raise RuntimeError(
                "tesseract was requested but no binary was found. Install it "
                "(macOS: brew install tesseract, Debian: apt install tesseract-ocr) "
                f"or point {TESSERACT_ENV} at it."
            )
        return engine
    if _DEFAULT is None:
        engine = TesseractEngine()
        _DEFAULT = engine if engine.available else NullEngine()
    return _DEFAULT
