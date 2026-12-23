"""Grading: the number that decides everything (DESIGN.md §5).

Metrics, per DESIGN.md §5:

* surname / given-name exact-match %, and edit-distance <= 1 %
* per-column accuracy
* per-cell calibration -- does a 0.9-confidence cell read correctly ~90% of the
  time?

Ground truth comes from a pluggable :class:`GradingSource`:

:class:`HandVerifiedSource`
    ``pipeline/ground_truth/<state>-<ed>.json`` -- a documented
    household, confirmed cell-by-cell against the frame. Small, but
    it is *real* ground truth and ``docs/phase0.md`` §6 names it the Phase-0
    grading anchor. Always available, no credentials, no network.

:class:`FamilySearchIndexSource`
    The full volunteer index -- complete coverage of every person, which is what
    makes 1940 an answer key rather than a spot check. It is free but
    **login-walled** for search and blocks bots (DESIGN.md §2), so this class
    does not pretend to fetch it: it raises :class:`GradingSourceUnavailable`
    listing the manual operator steps needed to make it available, and the
    grader falls back to the hand-verified source.

Both are graded through exactly the same code path, so swapping in the
FamilySearch index later changes the coverage of the report, not its shape.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .codes import _distance as edit_distance

GROUND_TRUTH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_truth")

#: ``layout.json`` column name for each ground-truth field.
FIELD_TO_COLUMN: Dict[str, str] = {
    "name": "name",
    "relationship": "relationship_to_head",
    "sex": "sex",
    "age": "age_at_last_birthday",
    "household_visitation_number": "household_visitation_number",
}


class GradingSourceUnavailable(RuntimeError):
    """Raised when a ground-truth source needs operator action to become usable."""


@dataclass(frozen=True)
class Expectation:
    """One known-correct cell value, addressed the way the Parquet rows are."""

    roll: str
    frame: str
    line: int
    column_name: str
    expected: str
    kind: str = "cell"  # "cell" | "surname" | "given"

    @property
    def address(self) -> Tuple[str, str, int, str]:
        return (self.roll, self.frame, self.line, self.column_name)


class GradingSource:
    name = "abstract"

    def available(self) -> bool:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    def expectations(self) -> List[Expectation]:
        raise NotImplementedError


class HandVerifiedSource(GradingSource):
    """The operator's hand-checked household -- required Phase-0 fallback."""

    name = "hand-verified"

    def __init__(self, path: Optional[str] = None, state: str = "il", ed: str = "53-51") -> None:
        self.path = path or os.path.join(GROUND_TRUTH_DIR, f"{state}-{ed}.json")
        self._data: Optional[dict] = None

    def available(self) -> bool:
        return os.path.exists(self.path)

    def load(self) -> dict:
        if self._data is None:
            if not self.available():
                raise GradingSourceUnavailable(f"no hand-verified ground truth at {self.path}")
            with open(self.path, "r", encoding="utf-8") as handle:
                self._data = json.load(handle)
        return self._data

    def describe(self) -> str:
        data = self.load()
        people = sum(len(h["people"]) for h in data["households"])
        households = len(data["households"])
        return (
            f"hand-verified: {people} people in {households} household(s) of ED "
            f"{data['ed']}, confirmed cell-by-cell against the NARA frame "
            f"({os.path.relpath(self.path, os.path.dirname(GROUND_TRUTH_DIR))})"
        )

    def expectations(self) -> List[Expectation]:
        data = self.load()
        out: List[Expectation] = []
        for household in data["households"]:
            roll, frame = household["roll"], household["frame"]
            for person in household["people"]:
                line = int(person["line"])
                for field_name, column in FIELD_TO_COLUMN.items():
                    value = person.get(field_name)
                    if value is None:
                        continue
                    out.append(
                        Expectation(
                            roll=roll, frame=frame, line=line, column_name=column,
                            expected=str(value),
                        )
                    )
                # DESIGN.md §5 grades surname and given name separately. The 1940
                # name cell is written "Surname, Given" on the first member of a
                # household and given-name-only on the rest, so a surname is only
                # gradeable where it is actually written -- i.e. where the expected
                # cell text carries the comma. The `surname` field is still recorded
                # for every person (it is the genealogically correct surname), but
                # expecting a transcription to produce a surname that is not on the
                # paper would score a correct reading as an error.
                written_surname, written_given = split_name(person.get("name"))
                if person.get("surname") and written_surname:
                    out.append(
                        Expectation(
                            roll=roll, frame=frame, line=line, column_name="name",
                            expected=str(person["surname"]), kind="surname",
                        )
                    )
                if person.get("given") and written_given:
                    out.append(
                        Expectation(
                            roll=roll, frame=frame, line=line, column_name="name",
                            expected=str(person["given"]), kind="given",
                        )
                    )
        return out


class FamilySearchIndexSource(GradingSource):
    """The complete 1940 volunteer index -- login-walled, so operator-gated.

    Deliberately *not* implemented as a scraper. FamilySearch's search is behind a
    login and it blocks bots (DESIGN.md §2, verified 2026-07-29); a screen-scraper
    here would be both fragile and a terms violation. The interface exists so the
    grader is source-agnostic and this can be filled in from a legitimate bulk
    extract without touching the grading code.
    """

    name = "familysearch-index"

    #: What an operator has to do before this source can work.
    MANUAL_STEPS: Tuple[str, ...] = (
        "Create/sign in to a free FamilySearch account (search requires a login).",
        "Request API/partner access, or export the 1940 index for ED 53-51 via a "
        "permitted bulk route, rather than scraping the search UI (which is "
        "robots-disallowed and rate-limited).",
        "Save the extract as pipeline/ground_truth/familysearch-<state>-<ed>.json "
        "using the same shape as pipeline/ground_truth/il-53-51.json.",
        "Re-run with --grading-source familysearch.",
    )

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path

    def available(self) -> bool:
        return bool(self.path and os.path.exists(self.path))

    def describe(self) -> str:
        if self.available():
            return f"FamilySearch 1940 index extract at {self.path}"
        return "FamilySearch 1940 index (unavailable: requires manual operator steps)"

    def expectations(self) -> List[Expectation]:
        if not self.available():
            steps = "\n  ".join(f"{i}. {s}" for i, s in enumerate(self.MANUAL_STEPS, 1))
            raise GradingSourceUnavailable(
                "the FamilySearch 1940 index is free but login-walled for search and "
                "blocks bots, so it cannot be fetched programmatically from here.\n"
                f"Requires manual operator steps:\n  {steps}"
            )
        source = HandVerifiedSource(path=self.path)
        return source.expectations()


def resolve_source(choice: str, *, state: str, ed: str, path: Optional[str] = None):
    """Pick a grading source, falling back to hand-verified with a stated reason."""
    if choice == "hand-verified":
        return HandVerifiedSource(state=state, ed=ed), ""
    if choice == "familysearch":
        source = FamilySearchIndexSource(path=path)
        source.expectations()  # raises with the manual steps if unavailable
        return source, ""
    if choice == "auto":
        familysearch = FamilySearchIndexSource(path=path)
        if familysearch.available():
            return familysearch, ""
        return (
            HandVerifiedSource(state=state, ed=ed),
            "FamilySearch index not available locally (login-walled; see "
            "FamilySearchIndexSource.MANUAL_STEPS), so the hand-verified household "
            "in docs/phase0.md §6 was used instead",
        )
    raise ValueError(f"unknown grading source {choice!r}")


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #

_PUNCT = re.compile(r"[^0-9a-z ]+")


def split_name(raw: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Split a 1940 name cell into ``(surname, given)``.

    **The comma is the discriminator, so this must run before normalisation.**
    ``normalise()`` strips punctuation, which would make ``Zollinger, Lee W``
    (surname written) indistinguishable from ``Alice M`` (a continuation line
    where the surname is inherited, not written) -- and a positional split would
    then read ``Alice`` as a surname and score a correct transcription wrong.

    Returns ``(None, given)`` when no surname is written on the line.
    """
    if raw is None:
        return (None, None)
    if "," in raw:
        surname, given = raw.split(",", 1)
        return surname.strip() or None, given.strip() or None
    stripped = raw.strip()
    return (None, stripped or None)


def normalise(text: Optional[str]) -> str:
    """Casefold, drop punctuation, collapse whitespace.

    Deliberately lenient about punctuation and case (an enumerator's ``Wd`` and a
    transcriber's ``wd`` are the same answer) and deliberately strict about
    letters (``Zollinger`` vs ``Zallinger`` is a real error, caught by the
    edit-distance metric rather than hidden by normalisation).
    """
    if text is None:
        return ""
    return " ".join(_PUNCT.sub(" ", text.casefold()).split())


@dataclass
class CellGrade:
    expectation: Expectation
    actual: Optional[str]
    confidence: float
    tier: int
    exact: bool
    near: bool  # edit distance <= 1
    distance: int
    found: bool


@dataclass
class ColumnAccuracy:
    column_name: str
    graded: int
    exact: int
    near: int

    @property
    def exact_rate(self) -> Optional[float]:
        return self.exact / self.graded if self.graded else None

    @property
    def near_rate(self) -> Optional[float]:
        return self.near / self.graded if self.graded else None


@dataclass
class CalibrationBin:
    low: float
    high: float
    count: int
    correct: int

    @property
    def label(self) -> str:
        return f"{self.low:.1f}-{self.high:.1f}"

    @property
    def accuracy(self) -> Optional[float]:
        return self.correct / self.count if self.count else None


@dataclass
class GradeReport:
    source_name: str
    source_description: str
    fallback_reason: str
    grades: List[CellGrade] = field(default_factory=list)
    columns: List[ColumnAccuracy] = field(default_factory=list)
    calibration: List[CalibrationBin] = field(default_factory=list)
    surname_exact: Optional[float] = None
    surname_near: Optional[float] = None
    given_exact: Optional[float] = None
    given_near: Optional[float] = None

    @property
    def graded(self) -> int:
        return len(self.grades)

    @property
    def exact(self) -> int:
        return sum(1 for g in self.grades if g.exact)

    @property
    def near(self) -> int:
        return sum(1 for g in self.grades if g.near)

    @property
    def exact_rate(self) -> Optional[float]:
        return self.exact / self.graded if self.graded else None

    @property
    def near_rate(self) -> Optional[float]:
        return self.near / self.graded if self.graded else None

    def as_dict(self) -> Dict[str, object]:
        return {
            "source": self.source_name,
            "source_description": self.source_description,
            "fallback_reason": self.fallback_reason,
            "graded_cells": self.graded,
            "exact": self.exact,
            "near": self.near,
            "exact_rate": self.exact_rate,
            "near_rate": self.near_rate,
            "surname_exact_rate": self.surname_exact,
            "surname_near_rate": self.surname_near,
            "given_exact_rate": self.given_exact,
            "given_near_rate": self.given_near,
            "columns": [
                {
                    "column_name": c.column_name,
                    "graded": c.graded,
                    "exact_rate": c.exact_rate,
                    "near_rate": c.near_rate,
                }
                for c in self.columns
            ],
            "calibration": [
                {
                    "bin": b.label,
                    "count": b.count,
                    "correct": b.correct,
                    "accuracy": b.accuracy,
                }
                for b in self.calibration
            ],
            "detail": [
                {
                    "roll": g.expectation.roll,
                    "frame": g.expectation.frame,
                    "line": g.expectation.line,
                    "column": g.expectation.column_name,
                    "kind": g.expectation.kind,
                    "expected": g.expectation.expected,
                    "actual": g.actual,
                    "confidence": round(g.confidence, 4),
                    "tier": g.tier,
                    "exact": g.exact,
                    "edit_distance": g.distance,
                }
                for g in self.grades
            ],
        }


#: Actual cell values, keyed the way :class:`Expectation` addresses them.
Actuals = Dict[Tuple[str, str, int, str], Tuple[Optional[str], float, int]]


def grade(
    source: GradingSource,
    actuals: Actuals,
    *,
    fallback_reason: str = "",
    bin_width: float = 0.2,
) -> GradeReport:
    """Score ``actuals`` against a ground-truth source."""
    report = GradeReport(
        source_name=source.name,
        source_description=source.describe(),
        fallback_reason=fallback_reason,
    )
    per_column: Dict[str, ColumnAccuracy] = {}
    name_kinds: Dict[str, List[CellGrade]] = {"surname": [], "given": []}

    for expectation in source.expectations():
        actual, confidence, tier = actuals.get(expectation.address, (None, 0.0, -1))
        found = expectation.address in actuals
        want = normalise(expectation.expected)
        got = normalise(actual)
        if expectation.kind in ("surname", "given"):
            # Split the *raw* reading on its comma before normalising -- see
            # split_name() for why doing it the other way round is wrong.
            surname, given = split_name(actual)
            component = surname if expectation.kind == "surname" else given
            got_component = normalise(component)
            distance = edit_distance(want, got_component)
            exact = want == got_component and bool(want)
        else:
            distance = edit_distance(want, got)
            exact = want == got and bool(want)
        cell_grade = CellGrade(
            expectation=expectation,
            actual=actual,
            confidence=confidence,
            tier=tier,
            exact=exact,
            near=distance <= 1 and bool(want),
            distance=distance,
            found=found,
        )
        report.grades.append(cell_grade)
        if expectation.kind in name_kinds:
            name_kinds[expectation.kind].append(cell_grade)
            continue
        bucket = per_column.setdefault(
            expectation.column_name, ColumnAccuracy(expectation.column_name, 0, 0, 0)
        )
        bucket.graded += 1
        bucket.exact += int(cell_grade.exact)
        bucket.near += int(cell_grade.near)

    report.columns = sorted(per_column.values(), key=lambda c: c.column_name)
    for kind, grades in name_kinds.items():
        if not grades:
            continue
        exact_rate = sum(g.exact for g in grades) / len(grades)
        near_rate = sum(g.near for g in grades) / len(grades)
        if kind == "surname":
            report.surname_exact, report.surname_near = exact_rate, near_rate
        else:
            report.given_exact, report.given_near = exact_rate, near_rate

    report.calibration = _calibrate(report.grades, bin_width)
    return report


def _calibrate(grades: Sequence[CellGrade], width: float) -> List[CalibrationBin]:
    """Bin cells by reported confidence and measure how often they were right.

    This is the DESIGN.md §5 question "does 0.9 confidence mean 90%?". With a
    small ground-truth sample the bins are thin, so the report must present the
    counts alongside the rates rather than quoting a rate alone.
    """
    edges: List[Tuple[float, float]] = []
    low = 0.0
    while low < 1.0 - 1e-9:
        edges.append((round(low, 4), round(min(1.0, low + width), 4)))
        low += width
    bins = [CalibrationBin(low=lo, high=hi, count=0, correct=0) for lo, hi in edges]
    for cell_grade in grades:
        if cell_grade.expectation.kind != "cell":
            continue
        for bucket in bins:
            upper_inclusive = bucket.high >= 1.0
            if bucket.low <= cell_grade.confidence < bucket.high or (
                upper_inclusive and cell_grade.confidence == 1.0
            ):
                bucket.count += 1
                bucket.correct += int(cell_grade.exact)
                break
    return bins


def actuals_from_cell_rows(rows: Iterable[Dict[str, object]]) -> Actuals:
    """Index ``cells.parquet``-shaped rows by (roll, frame, line, column_name)."""
    out: Actuals = {}
    for row in rows:
        key = (
            str(row["roll"]),
            str(row["frame"]),
            int(row["line"]),
            str(row["column_name"]),
        )
        out[key] = (
            row.get("text"),  # type: ignore[arg-type]
            float(row.get("confidence") or 0.0),
            int(row.get("tier") or 0),
        )
    return out
