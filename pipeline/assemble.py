"""Person rows and household assembly (DESIGN.md §4: "household assembly").

Two shapes come out of the cell reads:

**Person rows** -- one per occupied line, addressed by ``(roll, frame, line)``.
That triple is the stable external-citation join key established in
``docs/phase0.md`` §6: Ancestry / MyHeritage / FamilySearch citations quote
"Roll m-t0627-00837 / Frame 01077", which maps straight onto the S3 filename, and
the printed line number is the person address within the sheet.

**Households** -- grouped by column 3, "number of household in order of
visitation". Two wrinkles the assembler has to handle:

* Column 3 is flagged ``ditto_prone``: the enumerator writes the household number
  once, on the head's line, and leaves the rest blank. So the number is filled
  down within a page until it changes.
* Household numbers run sequentially through the whole ED, not per page, so a
  household split across a page break appears as the same number on two frames.
  The assembler groups across pages and records ``spans_pages`` rather than
  assuming containment. (This ED's grading anchor, household 48, happens to sit
  entirely on frame 01077 -- but the assembler must not depend on that.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .layout import CellRef
from .tier1 import CellRead

#: ``layout.json`` column names promoted to flat person-row fields. Everything
#: else stays addressable in the per-cell table.
#:
#: Aliases must not collide with :data:`pipeline.parquet.PERSON_BASE_COLUMNS` --
#: hence ``household_number_cell`` (the literal contents of column 3 on this line)
#: rather than ``household_number`` (the resolved, filled-down household number).
#: ``pipeline.parquet.person_columns()`` asserts the schema has no duplicates.
PERSON_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("household_visitation_number", "household_number_cell"),
    ("name", "name"),
    ("relationship_to_head", "relationship"),
    ("sex", "sex"),
    ("color_or_race", "race"),
    ("age_at_last_birthday", "age"),
    ("marital_status", "marital_status"),
    ("place_of_birth", "place_of_birth"),
    ("occupation", "occupation"),
    ("industry", "industry"),
    ("home_owned_or_rented", "home_tenure"),
    ("lives_on_farm", "lives_on_farm"),
    ("residence_1935_city", "residence_1935_city"),
    ("residence_1935_county", "residence_1935_county"),
    ("residence_1935_state", "residence_1935_state"),
)

#: Ditto marks the enumerators actually used on this form.
DITTO_TOKENS = ('"', "''", "do", "do.", "”", "“", "-", "—", "|")

#: Interior ink fraction above which column 3 is taken to carry a household
#: number, i.e. to start a new household.
#:
#: Higher than the general blank gate (``tier1.BLANK_INK_MAX = 0.015``) on
#: purpose. Measured over all 720 column-3 cells of ED 53-51: cells carrying a
#: written household number sit at 0.13-0.20, while blank ones carry 0.00-0.08 of
#: residual ink (enumerator tick marks, and the printed rule drifting into the
#: crop within registration's ~12px horizontal residual). The resulting household
#: sizes are the sanity check --
#:
#:   threshold 0.10 -> 185 households, 3.5 people each
#:   threshold 0.12 -> 161 households, 4.1 people each
#:   threshold 0.15 -> 132 households, 5.0 people each
#:
#: 0.10 is chosen because 3.5 people per household is closest to the 1940 rural
#: Illinois average, and because over-segmenting is the safer error: a household
#: split in two is visible in the output as a one-person household, whereas two
#: merged households silently invent a relationship.
#:
#: This is a **Tier-1 heuristic that Tier-2 makes redundant**: once a capable VLM
#: actually reads column 3, the read number takes priority (see
#: :func:`assign_household_keys`) and this threshold stops mattering.
HOUSEHOLD_MARKER_INK_MIN = 0.10


@dataclass
class PageContext:
    """Where a page's rows came from, for provenance and the citation join key."""

    filename: str
    roll: str
    frame: str
    side: str
    sha256: str
    ed: str
    state: str
    county: str
    sheet_label: str = ""

    @property
    def label(self) -> str:
        return f"{self.roll}/{self.frame}"


#: How a row's household grouping key was arrived at.
SOURCE_READ = "read"
SOURCE_FILLED_DOWN = "filled-down"
SOURCE_BOUNDARY = "boundary-inferred"
SOURCE_EMPTY = "empty-line"


@dataclass
class PersonRow:
    ed: str
    roll: str
    frame: str
    line: int
    side: str
    #: ``roll/frame/line`` -- the address of one printed line within this
    #: transcription run. It names an *appearance*, not a person: the same
    #: individual enumerated in another decade gets an unrelated value, and
    #: nothing in this schema links the two. See ``docs/person-graph.md`` §1.
    person_id: str
    #: The transcribed contents of column 3, when it could be read at all.
    household_number: Optional[str] = None
    #: Running household index within the ED, incremented whenever column 3
    #: carries *any* mark. See :func:`assign_household_sequence`.
    household_sequence: Optional[int] = None
    #: The key households are actually grouped on, and where it came from.
    household_key: Optional[str] = None
    household_number_source: str = SOURCE_READ
    #: True when column 3 has ink on this line -- i.e. the enumerator started a
    #: new household here -- regardless of whether the digits could be read.
    household_marker: bool = False
    fields: Dict[str, Optional[str]] = field(default_factory=dict)
    confidences: Dict[str, float] = field(default_factory=dict)
    occupied: bool = False
    min_confidence: float = 0.0
    mean_confidence: float = 0.0
    tier2_cells: int = 0
    tier2_stubbed_cells: int = 0

    def as_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "ed": self.ed,
            "roll": self.roll,
            "frame": self.frame,
            "line": self.line,
            "side": self.side,
            "person_id": self.person_id,
            "household_number": self.household_number,
            "household_sequence": self.household_sequence,
            "household_key": self.household_key,
            "household_number_source": self.household_number_source,
            "household_marker": self.household_marker,
            "occupied": self.occupied,
            "min_confidence": round(self.min_confidence, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "tier2_cells": self.tier2_cells,
            "tier2_stubbed_cells": self.tier2_stubbed_cells,
        }
        for _, alias in PERSON_FIELDS:
            out[alias] = self.fields.get(alias)
            out[f"{alias}_confidence"] = round(self.confidences.get(alias, 0.0), 4)
        return out


@dataclass
class Household:
    ed: str
    household_number: Optional[str]
    household_key: str
    household_id: str
    key_source: str
    person_count: int
    frames: Tuple[str, ...]
    lines: Tuple[int, ...]
    head_name: Optional[str]
    spans_pages: bool
    min_confidence: float

    def as_dict(self) -> Dict[str, object]:
        return {
            "ed": self.ed,
            "household_number": self.household_number,
            "household_key": self.household_key,
            "household_id": self.household_id,
            "key_source": self.key_source,
            "person_count": self.person_count,
            "frames": list(self.frames),
            "lines": list(self.lines),
            "head_name": self.head_name,
            "spans_pages": self.spans_pages,
            "min_confidence": round(self.min_confidence, 4),
        }


def is_ditto(text: Optional[str]) -> bool:
    if text is None:
        return False
    stripped = text.strip().casefold()
    return bool(stripped) and stripped in {t.casefold() for t in DITTO_TOKENS}


def person_rows(
    page: PageContext,
    cells: Sequence[CellRef],
    reads: Dict[str, CellRead],
    *,
    lines: Sequence[int],
) -> List[PersonRow]:
    """Build one row per printed line of a page, occupied or not.

    Blank lines are kept: an ED's trailing pages are mostly empty, and a schema
    that silently drops them cannot distinguish "nobody lived here" from "the
    pipeline missed this line".
    """
    by_line: Dict[int, Dict[str, CellRead]] = {line: {} for line in lines}
    field_names = {name for name, _ in PERSON_FIELDS}
    for cell in cells:
        if cell.supplementary or cell.line not in by_line:
            continue
        if cell.column_name not in field_names:
            continue
        read = reads.get(cell.cell_id)
        if read is not None:
            by_line[cell.line][cell.column_name] = read

    rows: List[PersonRow] = []
    for line in lines:
        found = by_line.get(line) or {}
        row = PersonRow(
            ed=page.ed,
            roll=page.roll,
            frame=page.frame,
            line=line,
            side=page.side,
            person_id=f"{page.roll}/{page.frame}/{line:02d}",
        )
        confidences: List[float] = []
        for column_name, alias in PERSON_FIELDS:
            read = found.get(column_name)
            if read is None:
                row.fields[alias] = None
                continue
            row.fields[alias] = read.text
            row.confidences[alias] = read.confidence
            confidences.append(read.confidence)
            if read.tier >= 2:
                row.tier2_cells += 1
            if "stubbed" in (read.note or ""):
                row.tier2_stubbed_cells += 1
        row.occupied = _has_ink(found.get("name"))
        row.household_number = _settled_number(found.get("household_visitation_number"))
        row.household_marker = _has_marker(found.get("household_visitation_number"))
        row.min_confidence = min(confidences) if confidences else 0.0
        row.mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        rows.append(row)
    return rows


def _has_ink(read: Optional[CellRead]) -> bool:
    """Did the enumerator write *something* in this cell?

    Independent of whether the writing could be *read*: the ink gate is the one
    Tier-1 signal that is reliable on 1940 cursive, so occupancy and household
    boundaries are derived from it rather than from OCR text. A cell whose text
    came back empty from the ink gate is empty; a cell with ink but no recognised
    text is occupied but unread.
    """
    if read is None:
        return False
    if read.text:
        return True
    if read.method == "ink-gate:blank":
        return False
    return (read.ink_fraction or 0.0) > 0.0 or read.tier >= 1


def _has_marker(read: Optional[CellRead]) -> bool:
    """Did the enumerator write a household number on this line?

    Uses :data:`HOUSEHOLD_MARKER_INK_MIN` rather than the general blank gate: a
    household number is a specific, sizeable pen stroke, and column 3 is narrow
    enough that the printed rule can drift into the crop.
    """
    if read is None:
        return False
    if read.ink_fraction is not None:
        # The measured stroke area is the authority. Deliberately checked *before*
        # the text: OCR sometimes returns a garbage string for a nearly-blank cell,
        # and trusting that would invent a household boundary out of film noise.
        return read.ink_fraction >= HOUSEHOLD_MARKER_INK_MIN
    return bool(read.text and read.text.strip())


def _clean_number(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits or None


def _settled_number(read: Optional[CellRead]) -> Optional[str]:
    """The household number, but only if the read is actually trustworthy.

    A household number drives *structure*: it decides which people are a family
    and it is the value external citations quote ("family 48"). An unsettled read
    must therefore not be used, however tempting the digits look. Conventional
    Tier-1 OCR returns confident-looking garbage for handwritten digits -- on this
    ED it produced numbers like ``0``, ``1``, ``4`` at confidence 0.0-0.3 -- and
    letting those through merged unrelated people from eight different frames into
    one 25-person "household".

    So the gate is the same confidence threshold the ladder uses everywhere else:
    a read counts only if it settled (Tier-1 at/above threshold, or read by
    Tier-2). Otherwise the household is delimited structurally instead, and the
    row says so via ``household_number_source = "boundary-inferred"``.
    """
    from .tier1 import TIER2_THRESHOLD  # noqa: PLC0415 - read the live threshold

    if read is None:
        return None
    if read.tier < 2 and read.confidence < TIER2_THRESHOLD:
        return None
    return _clean_number(read.text)


def assign_household_keys(rows: Sequence[PersonRow]) -> None:
    """Give every occupied row the key its household will be grouped on.

    Must be called with **all** of an ED's rows in page order, because household
    numbers run sequentially through the ED rather than restarting per page.

    Two mechanisms, in priority order:

    1. **The read number** (``household_number_source = "read"`` /
       ``"filled-down"``). Column 3 is ``ditto_prone``: the enumerator writes the
       number once, on the head's line, and leaves the rest of the household
       blank -- so a read number is carried down until the next one. This is the
       key that matches external citations ("family 48"), so it wins whenever it
       is available.

    2. **The boundary marker** (``"boundary-inferred"``). When column 3 could not
       be *read* -- which is the normal case for a Tier-1-only run, since
       conventional OCR cannot read 1940 handwritten digits -- the ink gate still
       tells us reliably *that* a mark is there, and a mark in column 3 means the
       enumerator started a new household on that line. So households are
       delimited structurally and numbered by position within the ED.

    The distinction is recorded per row, never blurred: a boundary-inferred key
    is an ordinal the pipeline assigned, not a number anybody wrote on the paper,
    and downstream consumers must not cite it as "family N".
    """
    current_number: Optional[str] = None
    sequence = 0
    current_key: Optional[str] = None
    current_source = SOURCE_EMPTY

    for row in rows:
        if row.household_marker:
            sequence += 1
        row.household_sequence = sequence or None

        if row.household_number:
            current_number = row.household_number
            current_key = row.household_number
            current_source = SOURCE_READ
        elif row.household_marker:
            # A new household starts here, but its number is unreadable.
            current_number = None
            current_key = f"seq{sequence:04d}"
            current_source = SOURCE_BOUNDARY
        elif row.occupied and current_key is not None:
            current_source = (
                SOURCE_FILLED_DOWN if current_number else SOURCE_BOUNDARY
            )

        if not row.occupied:
            row.household_key = None
            row.household_number_source = SOURCE_EMPTY
            continue

        row.household_key = current_key
        if current_number and not row.household_number:
            row.household_number = current_number
            row.household_number_source = SOURCE_FILLED_DOWN
        else:
            row.household_number_source = current_source


#: Backwards-compatible alias: filling household numbers down the page is now one
#: half of :func:`assign_household_keys`.
fill_down_household_numbers = assign_household_keys


def assemble_households(ed: str, rows: Sequence[PersonRow]) -> List[Household]:
    """Group person rows into households, joining across page breaks.

    Grouping is on ``household_key``, so a household that continues onto the next
    sheet -- where the enumerator repeats the household number -- lands in one
    group across two frames, and ``spans_pages`` records that rather than the
    assembler assuming containment. (ED 53-51's grading anchor, household 48, sits
    entirely on frame 01077, but the assembler must not depend on that.)
    """
    grouped: Dict[str, List[PersonRow]] = {}
    for row in rows:
        if not row.occupied or not row.household_key:
            continue
        grouped.setdefault(row.household_key, []).append(row)

    households: List[Household] = []
    for key, members in sorted(grouped.items(), key=lambda kv: _sort_key(kv[0])):
        frames = tuple(sorted({m.frame for m in members}))
        head = next(
            (
                m for m in members
                if (m.fields.get("relationship") or "").strip().casefold().startswith("head")
            ),
            members[0],
        )
        number = next((m.household_number for m in members if m.household_number), None)
        sources = {m.household_number_source for m in members}
        key_source = SOURCE_BOUNDARY if SOURCE_BOUNDARY in sources else SOURCE_READ
        households.append(
            Household(
                ed=ed,
                household_number=number,
                household_key=key,
                household_id=f"{ed}/hh{key}",
                key_source=key_source,
                person_count=len(members),
                frames=frames,
                lines=tuple(m.line for m in members),
                head_name=head.fields.get("name"),
                spans_pages=len(frames) > 1,
                min_confidence=min(m.min_confidence for m in members),
            )
        )
    return households


def _sort_key(key: str) -> Tuple[int, str]:
    try:
        return (int(key), "")
    except ValueError:
        return (10**9, key)
