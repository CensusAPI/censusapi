"""Tier-1: the near-free pass that reads *every* cell (DESIGN.md §4, tier 1).

Column-aware by construction -- ``templates/1940/layout.json`` already records
what kind of thing each column holds, and Tier-1 uses that instead of treating
50 very different columns identically:

======================  ==================================================
Strategy                What Tier-1 does
======================  ==================================================
``office_use``          Nothing. These are ``CODE (Leave blank)`` boxes filled
                        by Census Bureau coders after collection. They stay in
                        the Parquet schema for provenance but reading them is
                        pointless, so they never reach an OCR engine or an API.
``printed``             Nothing. The line-number margins are pre-printed; their
                        value is known from the row grid and *measured* by
                        registration.
``single_mark``         Tight crop, digit/letter whitelist from the column's
                        known code set, snap the read onto that set
                        (:mod:`pipeline.codes`).
``numeric``             Digits-only whitelist plus a range check.
``free_text``           Full OCR. Names, places, occupations -- the cells
                        DESIGN.md predicts will dominate Tier-2 volume.
======================  ==================================================

Two things make this cheap enough to run on every cell of every page:

**Ink gating.** A rural-township schedule is mostly empty: whole columns
(street, house number, most supplementary questions) are blank, and the trailing
pages of an ED are blank outright. A cell whose interior carries no ink is
resolved as an empty cell at high confidence without any OCR call at all. The
ink measure is *adaptive per cell* (thresholded against that cell's own paper
level) because these microfilm frames are dark and low-contrast -- a fixed 8-bit
threshold reads 29% of a blank page as "ink".

**Column-strip batching.** Rather than one OCR process per cell (~24k cells per
ED, which would dominate the runtime), the non-blank cells of one column on one
page are pasted into a single tall strip and OCR'd in one call; words are
attributed back to the cell whose band contains their vertical centre. That is
~30 OCR calls per page instead of ~1,300. An engine that cannot honour that
contract -- a seq2seq handwriting model returns one string per image with no
word geometry -- declares ``batches_columns = False`` and is handed the column's
cells as separate crops in one batched call instead
(:class:`pipeline.ocr.TrOcrEngine`).

Confidence is deliberately conservative and explainable:
``confidence = engine_confidence * plausibility``, where plausibility asks
"could this string even be a legal answer for this column?". A high-confidence
OCR read of ``ly)`` in the Sex column is not a high-confidence cell.

**Single-mark cells can leave the OCR path entirely.** A one-character column is
a classification problem over a known code set, not a transcription problem, and
every OCR/VLM engine measured has been bad at it. Pass a
:class:`pipeline.charclass.CharClassifier` to :func:`read_page` and those cells
are routed to it instead of the engine (``method="charclass:..."``). Without one
-- the default -- nothing changes and they take the OCR + plausibility path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import charclass as charclass_mod
from . import codes as codes_mod
from . import layout as layout_mod
from . import ocr as ocr_mod
from .layout import FREE_TEXT, NUMERIC, OFFICE_USE, PRINTED, SINGLE_MARK, CellRef

# --- tuning ---------------------------------------------------------------- #

#: Crop margin in pixels added around the registered cell box.
#: ``layout.json``'s calibration note measures a ~12px horizontal / ~16px
#: vertical residual between a single rectilinear grid and the printed rules even
#: on the calibration frame, so cells are cropped with slack in addition to
#: registration.
PAD_X = 5
PAD_Y = 8

#: Fraction of the cell inset on each axis before measuring ink, to exclude the
#: printed rules that bound the cell (they are the darkest thing in the crop).
INK_INSET_X = 0.18
INK_INSET_Y = 0.14

#: A cell's ink threshold is this multiple of its own paper level.
INK_PAPER_PERCENTILE = 85
INK_RELATIVE_LEVEL = 0.62

#: Interior ink fraction at or below which a cell is an empty cell.
#: Measured on ED 53-51: genuinely blank cells read 0.000-0.002, written cells
#: 0.02-0.55, so the gap is wide and this threshold is not delicate.
BLANK_INK_MAX = 0.015

#: Confidence assigned to an ink-gated empty cell. High, but not 1.0 -- a very
#: faint pencil ditto stroke can fall under the gate.
BLANK_CONFIDENCE = 0.97

#: Vertical gap between cells in a batched column strip, in pixels.
STRIP_GAP = 16
#: Strips narrower than this are upscaled so glyph x-height suits the engine.
STRIP_MIN_WIDTH = 220

#: Cells at or above this confidence are settled at Tier-1; below it they
#: escalate to Tier-2 (DESIGN.md §4: "capable VLM reads only cells flagged
#: low-confidence -- mostly names and places").
TIER2_THRESHOLD = 0.80

_ALPHA = re.compile(r"[A-Za-z]")
_NUMERIC_OK = re.compile(r"^\d{1,5}$")


@dataclass
class CellRead:
    """One cell's current best transcription, whatever tier produced it."""

    cell_id: str
    text: Optional[str]
    confidence: float
    tier: int
    method: str
    alternates: Tuple[str, ...] = ()
    ink_fraction: Optional[float] = None
    model_id: str = ""
    prompt_version: str = ""
    note: str = ""

    @property
    def settled(self) -> bool:
        return self.tier >= 2 or self.confidence >= TIER2_THRESHOLD

    def as_dict(self) -> Dict[str, object]:
        return {
            "cell_id": self.cell_id,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "tier": self.tier,
            "method": self.method,
            "alternates": list(self.alternates),
            "ink_fraction": None if self.ink_fraction is None else round(self.ink_fraction, 5),
            "model_id": self.model_id,
            "prompt_version": self.prompt_version,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "CellRead":
        return cls(
            cell_id=str(data["cell_id"]),
            text=data.get("text"),  # type: ignore[arg-type]
            confidence=float(data.get("confidence") or 0.0),
            tier=int(data.get("tier") or 0),
            method=str(data.get("method") or ""),
            alternates=tuple(data.get("alternates") or ()),
            ink_fraction=data.get("ink_fraction"),  # type: ignore[arg-type]
            model_id=str(data.get("model_id") or ""),
            prompt_version=str(data.get("prompt_version") or ""),
            note=str(data.get("note") or ""),
        )


def skipped_read(cell: CellRef) -> CellRead:
    """The record for a cell Tier-1 deliberately never reads."""
    reason = (
        "office-use coding box (filled by Census Bureau coders, not the enumerator)"
        if cell.strategy == OFFICE_USE
        else "pre-printed line number (an anchor, not a transcription target)"
    )
    return CellRead(
        cell_id=cell.cell_id,
        text=None,
        confidence=1.0,
        tier=0,
        method=f"not-transcribed:{cell.strategy}",
        note=reason,
    )


# --------------------------------------------------------------------------- #
# Ink measurement
# --------------------------------------------------------------------------- #


def interior_ink_fraction(array, box: Tuple[int, int, int, int]) -> float:
    """Fraction of the cell interior that is ink, thresholded against its own paper.

    ``array`` is the whole page as a 2-D numpy array of 8-bit grey.
    """
    import numpy as np  # noqa: PLC0415 - optional dependency

    x0, y0, x1, y1 = box
    dx = int((x1 - x0) * INK_INSET_X)
    dy = int((y1 - y0) * INK_INSET_Y)
    inner = array[y0 + dy : y1 - dy, x0 + dx : x1 - dx]
    if inner.size == 0:
        return 0.0
    paper = float(np.percentile(inner, INK_PAPER_PERCENTILE))
    threshold = paper * INK_RELATIVE_LEVEL
    return float((inner < threshold).mean())


# --------------------------------------------------------------------------- #
# Plausibility
# --------------------------------------------------------------------------- #


def plausibility(cell: CellRef, text: str) -> Tuple[str, float]:
    """Could ``text`` be a legal answer for this column? Returns (normalised, 0-1).

    This is what stops an engine's self-reported confidence from being taken at
    face value. Tesseract will happily return ``conf=0.95`` for ``ly)`` in a
    one-letter Sex column; the code set says otherwise.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "", 0.0

    if cell.strategy == SINGLE_MARK:
        return codes_mod.normalise_mark(cell.column_name, cleaned)

    if cell.strategy == NUMERIC:
        digits = re.sub(r"[^0-9]", "", cleaned)
        if not digits:
            return cleaned, 0.05
        if not _NUMERIC_OK.match(digits):
            return digits, 0.2
        if cell.column_name == "age_at_last_birthday" and int(digits) > 120:
            return digits, 0.15
        # Penalise a read that had to throw characters away to become a number.
        ratio = len(digits) / max(1, len(re.sub(r"\s", "", cleaned)))
        return digits, 1.0 if ratio >= 0.9 else 0.5

    # Free text: how much of it is actually letters? Cursive misreads come back
    # as punctuation and stray marks.
    compact = re.sub(r"\s", "", cleaned)
    letters = len(_ALPHA.findall(compact))
    ratio = letters / len(compact) if compact else 0.0
    if len(compact) < 2:
        return cleaned, 0.15
    if ratio >= 0.85:
        return cleaned, 1.0
    if ratio >= 0.6:
        return cleaned, 0.6
    return cleaned, 0.15


# --------------------------------------------------------------------------- #
# Column-strip batching
# --------------------------------------------------------------------------- #


@dataclass
class _StripItem:
    cell: CellRef
    box: Tuple[int, int, int, int]
    ink: float
    top: int = 0
    bottom: int = 0


def _build_strip(image, items: Sequence[_StripItem]):
    from PIL import Image, ImageOps  # noqa: PLC0415 - optional dependency

    crops = [image.crop(item.box) for item in items]
    width = max(crop.width for crop in crops)
    height = sum(crop.height for crop in crops) + STRIP_GAP * (len(crops) + 1)
    strip = Image.new("L", (width, height), 255)
    y = STRIP_GAP
    for item, crop in zip(items, crops):
        strip.paste(crop, (0, y))
        item.top, item.bottom = y, y + crop.height
        y += crop.height + STRIP_GAP
    strip = ImageOps.autocontrast(strip)
    if strip.width < STRIP_MIN_WIDTH:
        factor = max(2, STRIP_MIN_WIDTH // max(1, strip.width))
        strip = strip.resize((strip.width * factor, strip.height * factor))
        for item in items:
            item.top *= factor
            item.bottom *= factor
    return strip


def _build_cell_crops(image, items: Sequence[_StripItem]):
    """One prepared crop per cell, for an engine that cannot read a strip.

    Same preparation as :func:`_build_strip` (autocontrast, upscale a narrow
    column so glyph x-height suits the engine) minus the concatenation. Each
    item's band is set to its own crop, so :func:`_assign` remains usable on the
    full-crop boxes an HTR engine returns.
    """
    from PIL import ImageOps  # noqa: PLC0415 - optional dependency

    crops = []
    for item in items:
        crop = ImageOps.autocontrast(image.crop(item.box))
        if crop.width < STRIP_MIN_WIDTH:
            factor = max(2, STRIP_MIN_WIDTH // max(1, crop.width))
            crop = crop.resize((crop.width * factor, crop.height * factor))
        item.top, item.bottom = 0, crop.height
        crops.append(crop)
    return crops


def _assign(words: Sequence[ocr_mod.Word], items: Sequence[_StripItem]) -> Dict[str, List[ocr_mod.Word]]:
    grouped: Dict[str, List[ocr_mod.Word]] = {item.cell.cell_id: [] for item in items}
    for word in words:
        centre = word.y_centre
        for item in items:
            if item.top <= centre <= item.bottom:
                grouped[item.cell.cell_id].append(word)
                break
    return grouped


def _psm_for(strategy: str) -> int:
    # 6 = uniform block of text (a strip of short lines); 4 keeps variable-size
    # columns from being merged. 6 measured best on these strips.
    return 6


# --------------------------------------------------------------------------- #
# The Tier-1 pass
# --------------------------------------------------------------------------- #


@dataclass
class Tier1PageResult:
    reads: Dict[str, CellRead]
    ocr_calls: int
    crops: int
    blank_cells: int


def read_page(
    image,
    registration,
    cells: Sequence[CellRef],
    *,
    engine: Optional[ocr_mod.OcrEngine] = None,
    classifier: Optional[charclass_mod.CharClassifier] = None,
) -> Tier1PageResult:
    """Read every supplied cell of one registered page.

    ``cells`` is normally every readable cell of the page, but the caller may
    pass a subset -- that is how the idempotent re-run path avoids re-reading
    cells that already settled (see :mod:`pipeline.cache`).

    ``classifier`` is optional and opt-in: when supplied and available, columns
    whose answers are a small closed code set are classified rather than OCR'd
    (see :mod:`pipeline.charclass`). Leaving it ``None`` leaves every cell on the
    OCR path exactly as before.
    """
    import numpy as np  # noqa: PLC0415 - optional dependency

    engine = engine or ocr_mod.default_engine()
    grey = image.convert("L")
    array = np.asarray(grey, dtype=np.uint8)
    model_id = getattr(engine, "model_id", engine.name)

    reads: Dict[str, CellRead] = {}
    by_column: Dict[str, List[_StripItem]] = {}
    blank = 0
    crops = 0

    for cell in cells:
        if not cell.readable:
            reads[cell.cell_id] = skipped_read(cell)
            continue
        box = registration.padded_box(cell.box, PAD_X, PAD_Y)
        crops += 1
        ink = interior_ink_fraction(array, box)
        if ink <= BLANK_INK_MAX:
            blank += 1
            reads[cell.cell_id] = CellRead(
                cell_id=cell.cell_id,
                text="",
                confidence=BLANK_CONFIDENCE,
                tier=1,
                method="ink-gate:blank",
                ink_fraction=ink,
                model_id=f"censusapi/ink-gate;{model_id}",
                note="no ink in the cell interior; resolved without an OCR call",
            )
            continue
        by_column.setdefault(cell.column_id, []).append(_StripItem(cell=cell, box=box, ink=ink))

    ocr_calls = 0
    for column_id, items in by_column.items():
        cell0 = items[0].cell
        vocabulary = charclass_mod.routable_vocabulary(classifier, cell0)
        if vocabulary is not None:
            for item in items:
                reads[item.cell.cell_id] = _classify(item, grey, classifier, vocabulary)
            continue
        whitelist = (
            codes_mod.whitelist_for(cell0.column_name)
            if cell0.strategy == SINGLE_MARK
            else ("0123456789" if cell0.strategy == NUMERIC else None)
        )
        psm = _psm_for(cell0.strategy)
        grouped: Dict[str, List[ocr_mod.Word]] = {item.cell.cell_id: [] for item in items}
        mode = "strip"
        if not engine.available:
            pass
        elif getattr(engine, "batches_columns", True):
            strip = _build_strip(grey, items)
            words = engine.words(strip, psm=psm, whitelist=whitelist)
            ocr_calls += 1
            grouped = _assign(words, items)
        else:
            # A seq2seq HTR engine returns one string per image with no word
            # geometry, so the strip cannot be taken apart again (see
            # ocr.TrOcrEngine). Hand it the column's cells as separate crops --
            # one engine call, internally batched, one answer per cell. The
            # per-cell attribution the strip path recovers from bounding boxes
            # is here simply the order of the batch.
            mode = "cell"
            # Deliberately *not* named `crops`: that name is the page-level int
            # counter returned as Tier1PageResult.crops, which flows into the
            # JSON run manifest. Rebinding it to a list of images here would
            # make the manifest unserialisable.
            cell_crops = _build_cell_crops(grey, items)
            per_cell = engine.words_many(cell_crops, psm=psm, whitelist=whitelist)
            # Counted per crop, not per call: this engine really does run one
            # inference per inked cell (~1,300/page vs ~30), and the run report
            # should say so even though they are dispatched in column batches.
            ocr_calls += len(cell_crops)
            for item, words in zip(items, per_cell):
                grouped[item.cell.cell_id] = list(words)
        for item in items:
            reads[item.cell.cell_id] = _finalise(
                item, grouped.get(item.cell.cell_id, []), engine, model_id, mode=mode
            )

    return Tier1PageResult(reads=reads, ocr_calls=ocr_calls, crops=crops, blank_cells=blank)


def _classify(
    item: _StripItem,
    grey,
    classifier: charclass_mod.CharClassifier,
    vocabulary: Sequence[str],
) -> CellRead:
    """Read one single-mark cell with the classifier instead of an OCR engine.

    No :func:`plausibility` pass: the classifier is only ever offered the
    column's own code set and :func:`pipeline.charclass.classify_cell` discards
    anything outside it, so the answer is legal by construction rather than by
    being snapped onto legality after the fact. A "no opinion" answer produces
    the same zero-confidence record an unrecognised OCR cell does, and escalates
    the same way.
    """
    cell = item.cell
    crop = _build_cell_crops(grey, [item])[0]
    text, confidence = charclass_mod.classify_cell(
        classifier, crop, cell.column_name, vocabulary
    )
    model_id = getattr(classifier, "model_id", classifier.name)
    if text is None:
        return CellRead(
            cell_id=cell.cell_id,
            text=None,
            confidence=0.0,
            tier=1,
            method=f"charclass:{classifier.name}:no-opinion",
            ink_fraction=item.ink,
            model_id=model_id,
            note="ink present but the classifier had no opinion; escalates",
        )
    return CellRead(
        cell_id=cell.cell_id,
        text=text,
        confidence=round(confidence, 4),
        tier=1,
        method=f"charclass:{classifier.name}",
        ink_fraction=item.ink,
        model_id=model_id,
        note=f"classified against {len(tuple(vocabulary))} codes for this column",
    )


def _finalise(
    item: _StripItem,
    words: Sequence[ocr_mod.Word],
    engine: ocr_mod.OcrEngine,
    model_id: str,
    *,
    mode: str = "strip",
) -> CellRead:
    cell = item.cell
    if not engine.available:
        return CellRead(
            cell_id=cell.cell_id,
            text=None,
            confidence=0.0,
            tier=1,
            method="ink-gate:ink-present",
            ink_fraction=item.ink,
            model_id=f"censusapi/ink-gate;{model_id}",
            note="ink present but no Tier-1 OCR engine available; escalates",
        )
    if not words:
        return CellRead(
            cell_id=cell.cell_id,
            text=None,
            confidence=0.0,
            tier=1,
            method=f"{engine.name}:no-words",
            ink_fraction=item.ink,
            model_id=model_id,
            note="ink present but the engine recognised nothing; escalates",
        )
    raw = " ".join(word.text for word in words)
    engine_confidence = sum(word.confidence for word in words) / len(words)
    text, plaus = plausibility(cell, raw)
    alternates: Tuple[str, ...] = ()
    if text != raw.strip():
        alternates = (raw.strip(),)
    return CellRead(
        cell_id=cell.cell_id,
        text=text,
        confidence=round(engine_confidence * plaus, 4),
        tier=1,
        method=f"{engine.name}:{mode}",
        alternates=alternates,
        ink_fraction=item.ink,
        model_id=model_id,
        note=f"engine {engine_confidence:.2f} x plausibility {plaus:.2f}",
    )


def escalation_candidates(
    cells: Sequence[CellRef],
    reads: Dict[str, CellRead],
    threshold: Optional[float] = None,
) -> List[CellRef]:
    """Readable cells whose Tier-1 read did not settle -- the Tier-2 work list.

    ``threshold`` defaults to the module-level :data:`TIER2_THRESHOLD` *at call
    time*, not at definition time, so a ``--threshold`` override on the CLI is
    honoured here rather than being silently baked into a default argument.
    """
    limit = TIER2_THRESHOLD if threshold is None else threshold
    out = []
    for cell in cells:
        if not cell.readable:
            continue
        read = reads.get(cell.cell_id)
        if read is None or (read.tier < 2 and read.confidence < limit):
            out.append(cell)
    return out


def split_by_column_selection(
    cells: Sequence[CellRef], columns: Optional[Sequence[str]]
) -> Tuple[List[CellRef], List[CellRef]]:
    """Partition escalation candidates into ``(attempt, skip)`` by column.

    ``columns is None`` (the "all" default) attempts everything, matching the
    pipeline's behaviour before this lever existed. Otherwise a cell whose
    ``column_name`` is not in ``columns`` is skipped -- see :func:`not_attempted_read`
    for how that is recorded so it stays distinguishable from "absent" or
    "read but low confidence".
    """
    if columns is None:
        return list(cells), []
    attempt: List[CellRef] = []
    skip: List[CellRef] = []
    for cell in cells:
        (attempt if layout_mod.cell_in_selection(cell, columns) else skip).append(cell)
    return attempt, skip


def not_attempted_read(cell: CellRef, current: CellRead) -> CellRead:
    """The record for a cell Tier-2 deliberately skipped by column selection.

    Distinct from both a settled read and an ordinary "still below threshold"
    escalation candidate: this cell was *never offered* to Tier-2 this pass, not
    because it settled, but because the run's ``--tier2-columns`` configuration
    does not include its column. Recorded as *not attempted* (never *absent*) so
    a later pass with a broader column selection can still fill it in without
    ambiguity about whether it was tried and failed (DESIGN.md's CC0
    bulk-release promise: a skipped column must not look like a data gap).

    The cell's confidence is left exactly as Tier-1 last measured it, so it
    remains unsettled in the idempotency cache and a later, differently
    configured pass revisits it via the ordinary escalation path rather than
    needing special-cased cache logic.
    """
    return CellRead(
        cell_id=cell.cell_id,
        text=current.text,
        confidence=current.confidence,
        tier=current.tier,
        method="not-attempted:column-skipped",
        alternates=current.alternates,
        ink_fraction=current.ink_fraction,
        model_id=current.model_id,
        prompt_version=current.prompt_version,
        note=(
            f"Tier-2 not attempted: column {cell.column_name!r} is not in the "
            "configured --tier2-columns selection. Not attempted, not absent -- "
            "a later pass with a broader column selection can still read it. "
            f"Tier-1 reading stands: {current.text!r} @ {current.confidence:.2f}."
        ),
    )
