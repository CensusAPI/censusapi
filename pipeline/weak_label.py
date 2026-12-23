#!/usr/bin/env python3
"""Weak labels: row-align index values to registered cell crops.

The 1940 FamilySearch index records a value for most columns of most people.
Our layout template plus per-page registration already map
``(roll, frame, line, column)`` onto a pixel box on a specific scan, so an index
row can *weak-label* the crop it addresses -- which is how BYU built
CENSUS-HWR's training set, generalised here to every column rather than four
field types.

This module is the row-alignment tooling only
--------------------------------------------
Acquiring a real index extract is **operator work**: FamilySearch search is
login-walled and robots-disallowed, so
:class:`pipeline.grading.FamilySearchIndexSource` deliberately refuses to fetch
and instead prints ``MANUAL_STEPS``. Nothing here fetches, scrapes or logs in.
What this module does is take an extract an operator has already saved (or the
committed synthetic fixture
``pipeline/ground_truth/familysearch-fixture-il-53-51.json``) and turn it into
``(crop, label)`` pairs with full provenance.

Reused, not reinvented
----------------------
====================================  =====================================
:mod:`pipeline.grading`               parses the index into
                                      :class:`~pipeline.grading.Expectation`
                                      -- ``(roll, frame, line, column_name,
                                      expected, kind)`` is exactly the
                                      row-alignment key.
:mod:`pipeline.layout`                ``side_for_line`` / ``find_column`` /
                                      ``cell_box`` / ``strategy_for``
                                      resolve that key to a fractional box.
:mod:`pipeline.registration`          ``register_page`` fits the fraction ->
                                      pixel map for the *specific* scan;
                                      ``padded_box`` produces the crop.
:mod:`pipeline.tier1`                 ``PAD_X`` / ``PAD_Y`` -- the same crop
                                      padding Tier-1 uses, so a weak-labelled
                                      crop and a transcribed crop are the
                                      same picture.
====================================  =====================================

Outputs
-------
``labels.tsv``
    ``path<TAB>text`` -- the CENSUS-HWR training format. It cannot carry
    provenance without breaking that contract, so it does not try to.
``labels.provenance.jsonl``
    One JSON object per row of ``labels.tsv``, in the same order, carrying
    every :class:`WeakLabel` field (image sha256 taken *from the manifest*,
    never recomputed -- the same convention as :mod:`pipeline.run`).
``labels.skipped.jsonl``
    Every expectation that could **not** be aligned, with a machine-readable
    code and a human-readable reason. Silent drops are the failure mode that
    makes a weak-labelled corpus untrustworthy, so there are none.

Exit codes
----------
====  =======================================================================
0     Labels were produced, **or** the extract carried no expectations at all
      -- an empty ED is a legitimate no-op, not a failure, and still writes
      the three (empty) artifacts.
1     The extract carried expectations but not one of them aligned. Something
      is wrong; ``labels.skipped.jsonl`` says what.
2     No index extract to read -- acquiring one is operator work, so the
      manual steps are printed instead.
====  =======================================================================

Refusals, not guesses
---------------------
A page whose printed grid cannot be located raises
:class:`~pipeline.registration.RegistrationError`; a one-row phase error would
mislabel every crop on the sheet, so that page is reported as skipped rather
than cropped from an unregistered image. Likewise an expectation whose line
implies the other side of the sheet from the one the paper registered as, a
column that is not in the template, and an ``office_use`` / ``printed`` column
(Census-Bureau coder boxes and the registration anchor itself -- never
enumerator handwriting) are all reported, never cropped.

Usage
-----
::

    python -m pipeline.weak_label \\
        --manifest data/manifests/il-53-51.json \\
        --index pipeline/ground_truth/familysearch-fixture-il-53-51.json \\
        --out-dir data/derived/weak-labels/il-53-51
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import PIPELINE_VERSION
from . import grading as grading_mod
from . import layout as layout_mod
from . import ocr as ocr_mod
from . import registration as registration_mod
from . import run as run_mod
from . import tier1 as tier1_mod

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Written into every provenance record so a consumer can version-check the file.
SCHEMA = "censusapi/weak-labels/v1"

LABELS_TSV = "labels.tsv"
PROVENANCE_JSONL = "labels.provenance.jsonl"
SKIPPED_JSONL = "labels.skipped.jsonl"
CROPS_DIRNAME = "crops"

# ``(roll, frame)`` parsing is the manifest's convention, so it lives with the
# manifest reader rather than being re-derived (and re-diverged) here.
roll_of = run_mod._roll_of
frame_of = run_mod._frame_of

# Cell ids must match the ones :mod:`pipeline.layout` mints for the same
# ``(line, column)``, otherwise a weak label cannot be joined to a Parquet cell.
_cell_id = layout_mod._cell_id


# --------------------------------------------------------------------------- #
# Why an expectation did not become a training pair
# --------------------------------------------------------------------------- #

#: ``kind="surname"`` / ``kind="given"`` -- two expectations pointing at the
#: *same* name cell. A crop cannot be labelled both "Zollinger" and "Lee W", so
#: emitting both would be a label collision, not two training pairs. These
#: exist for grading's separate surname/given metrics, not for training.
NAME_COMPONENT = "name_component"
#: The expectation's ``(roll, frame)`` is not a schedule image of this manifest.
MISSING_FRAME = "missing_frame"
#: In the manifest, but the file is not on disk (or will not open).
MISSING_IMAGE = "missing_image"
#: ``register_page`` refused this page. Reported, never cropped anyway.
REGISTRATION_FAILED = "registration_failed"
#: A line number that is not on a 1940 sheet at all.
UNKNOWN_LINE = "unknown_line"
#: The line implies one side of the sheet, the paper registered as the other.
SIDE_MISMATCH = "side_mismatch"
#: No such column in the layout template (or not asked on that line).
MISSING_COLUMN = "missing_column"
#: ``office_use`` / ``printed`` -- never enumerator handwriting.
NOT_TRANSCRIBED = "not_transcribed"
#: The index carried no usable text for this cell.
EMPTY_LABEL = "empty_label"
#: The registered box collapsed to nothing (clipped off the edge of the scan).
EMPTY_CROP = "empty_crop"
#: A second expectation addressing a cell already labelled on this page. One
#: image cannot carry two labels, and the crop file would be overwritten, so the
#: later one is reported rather than quietly winning.
DUPLICATE_CELL = "duplicate_cell"

SKIP_CODES = (
    NAME_COMPONENT,
    MISSING_FRAME,
    MISSING_IMAGE,
    REGISTRATION_FAILED,
    UNKNOWN_LINE,
    SIDE_MISMATCH,
    MISSING_COLUMN,
    NOT_TRANSCRIBED,
    EMPTY_LABEL,
    EMPTY_CROP,
    DUPLICATE_CELL,
)


@dataclass(frozen=True)
class SkippedExpectation:
    """One expectation that produced no ``(crop, label)`` pair, and why.

    The message follows :class:`~pipeline.registration.RegistrationError`'s
    house style: name the address, say what was measured, say what to do.
    """

    expectation: grading_mod.Expectation
    code: str
    reason: str

    def as_dict(self) -> Dict[str, object]:
        expectation = self.expectation
        return {
            "schema": SCHEMA,
            "roll": expectation.roll,
            "frame": expectation.frame,
            "line": expectation.line,
            "column_name": expectation.column_name,
            "kind": expectation.kind,
            "expected": expectation.expected,
            "code": self.code,
            "reason": self.reason,
        }


# --------------------------------------------------------------------------- #
# One (crop, label) training pair
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class WeakLabel:
    """One ``(crop, label)`` pair with everything needed to audit or redo it.

    ``crop_path`` is relative to the output directory so the pair set can be
    moved or shipped without rewriting ``labels.tsv``.
    """

    roll: str
    frame: str
    side: str
    line: int
    column_id: str
    column_name: str
    kind: str
    label: str
    crop_path: str
    crop_box: Tuple[int, int, int, int]
    image_filename: str
    image_sha256: str
    layout_version: str
    registration_method: str
    cell_id: str
    source_name: str
    run_id: str
    generated_at: str
    ed: str = ""
    state: str = ""
    pipeline_version: str = PIPELINE_VERSION

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "crop_path": self.crop_path,
            "text": self.label,
            "roll": self.roll,
            "frame": self.frame,
            "side": self.side,
            "line": self.line,
            "column_id": self.column_id,
            "column_name": self.column_name,
            "kind": self.kind,
            "cell_id": self.cell_id,
            "crop_box": list(self.crop_box),
            "image_filename": self.image_filename,
            "image_sha256": self.image_sha256,
            "layout_version": self.layout_version,
            "registration_method": self.registration_method,
            "source_name": self.source_name,
            "run_id": self.run_id,
            "generated_at": self.generated_at,
            "ed": self.ed,
            "state": self.state,
            "pipeline_version": self.pipeline_version,
        }


@dataclass
class AlignmentResult:
    """Everything one alignment pass produced -- pairs *and* refusals."""

    run_id: str
    generated_at: str
    source_name: str
    labels: List[WeakLabel] = field(default_factory=list)
    skipped: List[SkippedExpectation] = field(default_factory=list)
    registrations: Dict[Tuple[str, str], registration_mod.PageRegistration] = field(
        default_factory=dict
    )
    failed_pages: List[Tuple[str, str]] = field(default_factory=list)
    pages_attempted: int = 0

    @property
    def pages_registered(self) -> int:
        return len(self.registrations)

    def skipped_by_code(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in self.skipped:
            counts[item.code] = counts.get(item.code, 0) + 1
        return counts

    def skipped_with(self, code: str) -> List[SkippedExpectation]:
        return [item for item in self.skipped if item.code == code]

    def summary(self) -> Dict[str, object]:
        return {
            "run_id": self.run_id,
            "generated_at": self.generated_at,
            "source": self.source_name,
            "labels": len(self.labels),
            "skipped": len(self.skipped),
            "skipped_by_code": self.skipped_by_code(),
            "pages_attempted": self.pages_attempted,
            "pages_registered": self.pages_registered,
            "pages_failed": [{"page": page, "error": error} for page, error in self.failed_pages],
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

_WHITESPACE = re.compile(r"\s+")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tsv_safe(text: Optional[str]) -> str:
    """Collapse whitespace so a label can never break the ``path\\ttext`` contract.

    A tab or newline inside a label would silently shift every later column of
    the training file, so the collapse happens once, here, and the collapsed
    form is what goes into the provenance record too -- the two artifacts must
    agree on the exact string that was trained against.
    """
    if text is None:
        return ""
    return _WHITESPACE.sub(" ", str(text)).strip()


def _normalise_frame(frame: Optional[str]) -> str:
    """Frame ids are zero-padded inconsistently between index and filename."""
    if frame is None:
        return ""
    stripped = str(frame).strip().lstrip("0")
    return stripped or "0"


def index_manifest_images(manifest: dict) -> Dict[Tuple[str, str], dict]:
    """``(roll, normalised frame) -> manifest image entry``, schedules only.

    Non-schedule frames (ED description sheets, map sheets) carry no population
    lines, so an expectation can never legitimately address one.
    """
    out: Dict[Tuple[str, str], dict] = {}
    for entry in manifest.get("images") or ():
        if entry.get("kind") != "schedule":
            continue
        filename = entry.get("filename") or ""
        out[(roll_of(filename), _normalise_frame(frame_of(filename)))] = entry
    return out


def default_image_dir(manifest: dict) -> str:
    """Where ``scripts/fetch_1940_ed.py`` put this manifest's imagery."""
    local_root = manifest.get("local_root") or ""
    if os.path.isabs(local_root):
        return local_root
    return os.path.join(REPO_ROOT, local_root)


def _group_by_page(
    expectations: Sequence[grading_mod.Expectation],
    skipped: List[SkippedExpectation],
) -> "Dict[Tuple[str, str], List[grading_mod.Expectation]]":
    """Bucket expectations per page, dropping the name-component ones first.

    Registering a page is by far the most expensive step, so this happens once
    per ``(roll, frame)`` rather than once per expectation -- the difference
    between an ED and a corpus.

    **This is the single normalisation point for frame ids.** Index extracts
    zero-pad frames inconsistently (``"01077"`` and ``"1077"`` address the same
    scan), so the key is canonicalised with :func:`_normalise_frame` here --
    the same convention :func:`index_manifest_images` uses on the manifest
    side. Grouping on the raw spelling would put two spellings of one frame
    into two groups, each with its own registration pass and its own
    ``labelled`` dict, so a genuine same-cell collision would slip past the
    ``DUPLICATE_CELL`` guard and emit *two* differently-named crops of the
    identical picture carrying two different labels. Everything downstream --
    the manifest lookup, ``crop_name`` and :attr:`WeakLabel.frame` -- consumes
    the key produced here, so normalising once fixes the guard, the crop
    naming and the provenance record together. The raw spelling the extract
    used is still preserved on the ``Expectation`` itself, so a skip record
    reports the row as the operator wrote it.
    """
    pages: Dict[Tuple[str, str], List[grading_mod.Expectation]] = {}
    for expectation in expectations:
        if expectation.kind != "cell":
            skipped.append(
                SkippedExpectation(
                    expectation=expectation,
                    code=NAME_COMPONENT,
                    reason=(
                        f"kind={expectation.kind!r} addresses the same "
                        f"{expectation.column_name!r} cell as the whole-cell expectation on "
                        f"line {expectation.line}; labelling one crop with both the surname "
                        "and the given name would be a collision, so only kind='cell' "
                        "expectations become training pairs (surname/given exist for "
                        "grading's separate metrics)"
                    ),
                )
            )
            continue
        key = (expectation.roll, _normalise_frame(expectation.frame))
        pages.setdefault(key, []).append(expectation)
    return pages


# --------------------------------------------------------------------------- #
# The alignment pass
# --------------------------------------------------------------------------- #


def align_expectations_to_crops(
    expectations: Sequence[grading_mod.Expectation],
    manifest: dict,
    layout: dict,
    *,
    image_dir: str,
    out_dir: str,
    engine: Optional[ocr_mod.OcrEngine] = None,
    source_name: str = "",
    run_id: Optional[str] = None,
    generated_at: Optional[str] = None,
    expected_side: Optional[str] = None,
) -> AlignmentResult:
    """Turn index expectations into ``(crop, label)`` pairs for one ED.

    Groups by ``(roll, frame)``, registers each page **once**, crops every
    aligned expectation's cell with the same padding Tier-1 uses, saves the
    crop under ``<out_dir>/crops/`` and returns one :class:`WeakLabel` per
    pair.

    Every expectation that cannot be aligned -- an unknown frame, a page that
    refuses to register, a line whose side contradicts the paper, a column the
    template does not have, an ``office_use``/``printed`` column -- is recorded
    in :attr:`AlignmentResult.skipped` with a code and an actionable reason.
    Nothing is dropped silently.
    """
    from PIL import Image  # noqa: PLC0415 - optional dependency, imported lazily

    run_id = run_id or uuid.uuid4().hex[:12]
    generated_at = generated_at or _now()
    layout_version = str(layout.get("layout_version", ""))
    ed = str(manifest.get("ed", ""))
    state = str(manifest.get("state", ""))

    result = AlignmentResult(run_id=run_id, generated_at=generated_at, source_name=source_name)
    pages = _group_by_page(expectations, result.skipped)
    if not pages:
        return result

    crops_dir = os.path.join(out_dir, CROPS_DIRNAME)
    os.makedirs(crops_dir, exist_ok=True)
    by_frame = index_manifest_images(manifest)

    for (roll, frame), page_expectations in pages.items():
        result.pages_attempted += 1
        # ``frame`` is already canonical -- _group_by_page normalises the key it
        # mints, with the same _normalise_frame() index_manifest_images() applied
        # to the filenames, so the two sides of this lookup cannot diverge.
        entry = by_frame.get((roll, frame))
        if entry is None:
            _skip_page(
                result,
                page_expectations,
                MISSING_FRAME,
                f"roll {roll!r} frame {frame!r} (zero-padding normalised) is not a "
                f"schedule image of manifest "
                f"{manifest.get('ed', '?')!r} ({len(by_frame)} schedule frame(s) available). "
                "Either the index row belongs to another ED, or the manifest needs "
                "regenerating with scripts/fetch_1940_ed.py.",
            )
            continue

        filename = entry["filename"]
        image_path = os.path.join(image_dir, filename)
        try:
            image = Image.open(image_path)
            image.load()
        except OSError as exc:
            _skip_page(
                result,
                page_expectations,
                MISSING_IMAGE,
                f"{filename}: cannot open {image_path}: {exc}. Run "
                f"scripts/fetch_1940_ed.py --ed {manifest.get('ed', '?')} to populate it.",
            )
            continue

        try:
            registration = registration_mod.register_page(
                image, layout, label=filename, expected_side=expected_side, engine=engine
            )
        except registration_mod.RegistrationError as exc:
            # Deliberately reported as a skipped page rather than cropped from an
            # unregistered image: a one-row phase error would mislabel every crop
            # on the sheet, which is worse than emitting nothing for it.
            result.failed_pages.append((filename, str(exc)))
            _skip_page(result, page_expectations, REGISTRATION_FAILED, str(exc))
            continue

        result.registrations[(roll, frame)] = registration
        grey = image.convert("L")
        labelled: Dict[str, str] = {}  # cell_id -> label, one per page
        for expectation in page_expectations:
            label = _align_one(
                expectation,
                layout=layout,
                registration=registration,
                grey=grey,
                crops_dir=crops_dir,
                entry=entry,
                labelled=labelled,
                roll=roll,
                frame=frame,
                layout_version=layout_version,
                source_name=source_name,
                run_id=run_id,
                generated_at=generated_at,
                ed=ed,
                state=state,
                skipped=result.skipped,
            )
            if label is not None:
                result.labels.append(label)
    return result


def _skip_page(
    result: AlignmentResult,
    expectations: Sequence[grading_mod.Expectation],
    code: str,
    reason: str,
) -> None:
    for expectation in expectations:
        result.skipped.append(SkippedExpectation(expectation=expectation, code=code, reason=reason))


def _align_one(
    expectation: grading_mod.Expectation,
    *,
    layout: dict,
    registration: registration_mod.PageRegistration,
    grey,
    crops_dir: str,
    entry: dict,
    labelled: Dict[str, str],
    roll: str,
    frame: str,
    layout_version: str,
    source_name: str,
    run_id: str,
    generated_at: str,
    ed: str,
    state: str,
    skipped: List[SkippedExpectation],
) -> Optional[WeakLabel]:
    """Crop and label one expectation, or record why it could not be."""

    def skip(code: str, reason: str) -> None:
        skipped.append(SkippedExpectation(expectation=expectation, code=code, reason=reason))

    text = tsv_safe(expectation.expected)
    if not text:
        skip(
            EMPTY_LABEL,
            f"line {expectation.line} column {expectation.column_name!r}: the index carried "
            "no text for this cell, so there is nothing to train against",
        )
        return None

    try:
        side = layout_mod.side_for_line(layout, expectation.line)
    except layout_mod.LayoutError as exc:
        skip(UNKNOWN_LINE, f"line {expectation.line}: {exc}")
        return None

    if side != registration.side:
        # side_for_line() derives the side from the printed line number; the
        # registration derives it from the page's own line-number margins. When
        # they disagree, one of them is addressing the wrong half of the sheet
        # and cropping anyway would silently label the wrong picture.
        skip(
            SIDE_MISMATCH,
            f"{entry['filename']}: line {expectation.line} is on side {side}, but the page "
            f"registered as side {registration.side} ({registration.method}). Refusing to crop "
            "from the wrong half of the sheet -- check the index row's frame, or re-register "
            "this page with the printed margins readable.",
        )
        return None

    try:
        column, _supplementary = layout_mod.find_column(
            layout, expectation.column_name, want_pool=True
        )
    except layout_mod.LayoutError as exc:
        skip(
            MISSING_COLUMN,
            f"line {expectation.line} column {expectation.column_name!r}: {exc}",
        )
        return None

    strategy = layout_mod.strategy_for(column)
    if strategy not in layout_mod.READABLE_STRATEGIES:
        skip(
            NOT_TRANSCRIBED,
            f"line {expectation.line} column {expectation.column_name!r} is a {strategy!r} "
            "column -- a Census-Bureau coder box or the pre-printed line-number margin, not "
            "enumerator handwriting, so it is never a training pair",
        )
        return None

    try:
        frac_box = layout_mod.cell_box(layout, expectation.line, expectation.column_name)
    except layout_mod.LayoutError as exc:
        skip(
            MISSING_COLUMN,
            f"line {expectation.line} column {expectation.column_name!r}: {exc}",
        )
        return None

    box = registration.padded_box(frac_box, tier1_mod.PAD_X, tier1_mod.PAD_Y)
    if box[2] <= box[0] or box[3] <= box[1]:
        skip(
            EMPTY_CROP,
            f"{entry['filename']}: the registered box for line {expectation.line} column "
            f"{expectation.column_name!r} collapsed to {box} -- the cell falls outside the "
            "scan, so this page is probably cropped or mis-registered",
        )
        return None

    cell_id = _cell_id(expectation.line, column["id"])
    if cell_id in labelled:
        skip(
            DUPLICATE_CELL,
            f"{entry['filename']}: cell {cell_id} was already labelled "
            f"{labelled[cell_id]!r} on this page; a second value ({text!r}) would overwrite "
            "the crop and put two labels on one image. Deduplicate the index extract.",
        )
        return None

    crop_name = f"{roll}-{frame}-{cell_id}.png"
    grey.crop(box).save(os.path.join(crops_dir, crop_name))
    labelled[cell_id] = text

    return WeakLabel(
        roll=roll,
        frame=frame,
        side=side,
        line=expectation.line,
        column_id=column["id"],
        column_name=column["name"],
        kind=expectation.kind,
        label=text,
        crop_path=f"{CROPS_DIRNAME}/{crop_name}",
        crop_box=box,
        image_filename=entry["filename"],
        # From the manifest, never recomputed -- pipeline/run.py's convention, so
        # a label is bound to the exact bytes the manifest promises.
        image_sha256=str(entry.get("sha256", "")),
        layout_version=layout_version,
        registration_method=registration.method,
        cell_id=cell_id,
        source_name=source_name,
        run_id=run_id,
        generated_at=generated_at,
        ed=ed,
        state=state,
    )


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #


def write_outputs(result: AlignmentResult, out_dir: str) -> Dict[str, str]:
    """Write ``labels.tsv``, ``labels.provenance.jsonl`` and ``labels.skipped.jsonl``.

    All three are written even when empty, so a consumer never has to guess
    whether a missing file means "no skips" or "the run died".
    """
    os.makedirs(out_dir, exist_ok=True)
    tsv_path = os.path.join(out_dir, LABELS_TSV)
    provenance_path = os.path.join(out_dir, PROVENANCE_JSONL)
    skipped_path = os.path.join(out_dir, SKIPPED_JSONL)

    with open(tsv_path, "w", encoding="utf-8") as handle:
        for label in result.labels:
            handle.write(f"{label.crop_path}\t{label.label}\n")
    with open(provenance_path, "w", encoding="utf-8") as handle:
        for label in result.labels:
            handle.write(json.dumps(label.as_dict(), sort_keys=True) + "\n")
    with open(skipped_path, "w", encoding="utf-8") as handle:
        for item in result.skipped:
            handle.write(json.dumps(item.as_dict(), sort_keys=True) + "\n")

    return {"labels": tsv_path, "provenance": provenance_path, "skipped": skipped_path}


def read_labels_tsv(path: str) -> List[Tuple[str, str]]:
    """Read back a ``labels.tsv`` as ``(crop_path, text)`` pairs."""
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            crop_path, _, text = line.partition("\t")
            pairs.append((crop_path, text))
    return pairs


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.weak_label",
        description=(
            "Row-align a FamilySearch-index-shaped extract to registered cell crops, "
            "producing CENSUS-HWR-compatible (crop, label) training pairs."
        ),
        epilog=(
            "This tool never contacts FamilySearch. Acquiring an index extract is "
            "operator work -- see FamilySearchIndexSource.MANUAL_STEPS in pipeline/grading.py. "
            "pipeline/ground_truth/familysearch-fixture-il-53-51.json is a small synthetic "
            "fixture in the same shape, for exercising this tool end to end."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--manifest", default=run_mod.DEFAULT_MANIFEST,
        help="ED image manifest (default: %(default)s)",
    )
    parser.add_argument("--layout", default=layout_mod.DEFAULT_LAYOUT, help="layout template")
    parser.add_argument(
        "--index", required=True,
        help="FamilySearch-index-shaped extract (censusapi/ground-truth/v1 schema)",
    )
    parser.add_argument("--out-dir", required=True, help="directory to write labels + crops into")
    parser.add_argument(
        "--image-dir",
        help="directory holding the manifest's images (default: the manifest's local_root)",
    )
    parser.add_argument(
        "--side", choices=("A", "B"),
        help="assume this sheet side instead of reading it off the printed line-number "
             "margins. An escape hatch for frames whose margins cannot be OCR'd; the "
             "printed margins still win when they can be read.",
    )
    parser.add_argument(
        "--tier1", choices=("auto", "tesseract", "trocr", "null"), default="auto",
        help="OCR engine used to read the printed line-number margins during registration",
    )
    parser.add_argument("--run-id", help="override the generated run id (for reproducible runs)")
    parser.add_argument("-v", "--verbose", action="store_true", help="list every skipped expectation")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    layout = layout_mod.load_layout(args.layout)
    manifest = run_mod.load_manifest(args.manifest)

    source = grading_mod.FamilySearchIndexSource(path=args.index)
    try:
        expectations = source.expectations()
    except grading_mod.GradingSourceUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not expectations:
        # An extract with no rows is a legitimate no-op, not a failure: there
        # was nothing to align, so nothing failed to align. That is a different
        # outcome from "rows existed and every one of them failed", which is a
        # real problem and still exits 1 at the bottom of this function --
        # including the all-surname/given case, where an index with no
        # whole-cell rows at all is far more likely a wrong-schema extract than
        # a legitimately empty ED. Reported on stdout because it is not an
        # error, and decided here so no OCR engine is loaded for a run with no
        # page to register. The three artifacts are still written (empty), so a
        # consumer never has to guess whether a missing labels.tsv means "no
        # labels" or "the run died".
        empty = AlignmentResult(
            run_id=args.run_id or uuid.uuid4().hex[:12],
            generated_at=_now(),
            source_name=source.name,
        )
        written = write_outputs(empty, args.out_dir)
        print(
            f"ED {manifest.get('ed')} ({manifest.get('county')}, "
            f"{str(manifest.get('state')).upper()})"
        )
        print(f"  index      {source.describe()}")
        print(f"  output     {args.out_dir}")
        # Same section layout as a normal run, so a consumer parsing the report
        # does not need a special case for the empty one.
        print("\n--- pages ---")
        print("  attempted  : 0")
        print("  registered : 0")
        print("\n--- pairs ---")
        print("  labelled crops : 0")
        print("  skipped        : 0")
        print("\n--- written ---")
        for name, path in sorted(written.items()):
            print(f"  {name:11s} {path}")
        print(
            "\nthe index carried 0 expectation(s) for this ED, so 0 label(s) were "
            "produced -- an empty extract is a no-op, not a failure"
        )
        return 0

    image_dir = args.image_dir or default_image_dir(manifest)
    engine = ocr_mod.default_engine(None if args.tier1 == "auto" else args.tier1)

    print(f"ED {manifest.get('ed')} ({manifest.get('county')}, {str(manifest.get('state')).upper()})")
    print(f"  index      {source.describe()}")
    print(f"  layout     {layout['layout_version']}  pipeline {PIPELINE_VERSION}")
    print(f"  engine     {engine.name} ({engine.version})")
    print(f"  images     {image_dir}")
    print(f"  output     {args.out_dir}")
    print(f"  {len(expectations)} expectation(s) from the index")

    result = align_expectations_to_crops(
        expectations,
        manifest,
        layout,
        image_dir=image_dir,
        out_dir=args.out_dir,
        engine=engine,
        source_name=source.name,
        run_id=args.run_id,
        expected_side=args.side,
    )
    written = write_outputs(result, args.out_dir)

    print("\n--- pages ---")
    print(f"  attempted  : {result.pages_attempted}")
    print(f"  registered : {result.pages_registered}")
    for page, error in result.failed_pages:
        print(f"  FAILED {page}: {error}")
    print("\n--- pairs ---")
    print(f"  labelled crops : {len(result.labels)}")
    print(f"  skipped        : {len(result.skipped)}")
    for code, count in sorted(result.skipped_by_code().items()):
        print(f"    {code:20s} {count}")
    if args.verbose:
        for item in result.skipped:
            address = (
                f"{item.expectation.roll}/{item.expectation.frame} "
                f"line {item.expectation.line} {item.expectation.column_name}"
            )
            print(f"    [{item.code}] {address}: {item.reason}")
    print("\n--- written ---")
    for name, path in sorted(written.items()):
        print(f"  {name:11s} {path}")

    if not result.labels:
        # Reached only with a non-empty extract: every row that existed failed to
        # align, which is a real problem worth a non-zero exit. The legitimately
        # empty extract returned 0 above, before any of this ran.
        print(
            "\nno (crop, label) pairs were produced -- see labels.skipped.jsonl for why",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
