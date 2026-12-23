"""Cell enumeration and column semantics on top of ``templates/1940/layout.json``.

This module deliberately does **not** reimplement column/row lookup: it imports
``scripts/overlay_template.py`` and reuses its ``cell_box()`` / ``find_column()``
/ ``side_for_line()`` addressing API, which is the single source of truth for
``(line, column) -> fractional box`` (see issue #7).

What it adds on top is the *processing strategy* the OCR pipeline needs:

* every cell of a page enumerated once, in a stable order, with a stable id;
* a per-cell :class:`Strategy` derived from ``column_types`` / ``column_flags``
  so the pipeline treats a checkbox column differently from a name column and
  does not waste reads on Census-Bureau office-use code boxes.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS = os.path.join(_REPO_ROOT, "scripts")
if _SCRIPTS not in sys.path:  # scripts/ is a flat script directory, not a package
    sys.path.insert(0, _SCRIPTS)

import overlay_template as _ot  # noqa: E402  (path shim must run first)

LayoutError = _ot.LayoutError
DEFAULT_LAYOUT = os.path.join(_REPO_ROOT, "templates", "1940", "layout.json")

load_layout = _ot.load_layout
validate_layout = _ot.validate_layout
find_column = _ot.find_column
cell_box = _ot.cell_box
side_for_line = _ot.side_for_line


# --------------------------------------------------------------------------- #
# Per-cell processing strategy
# --------------------------------------------------------------------------- #

#: Pre-printed anchor (the line-number margin strips). Never transcribed --
#: its value is known from the row grid, and registration *measures* it.
PRINTED = "printed"
#: Census-Bureau coder field (``CODE (Leave blank)`` / lettered A-Z columns).
#: Present in the schema for provenance, never sent through Tier-1 or Tier-2.
OFFICE_USE = "office_use"
#: One or two characters from a small known code set -- crop tight, classify.
SINGLE_MARK = "single_mark"
#: Whole number / dollar amount -- digits only, cheap to validate.
NUMERIC = "numeric"
#: Free handwriting: names, places, occupations. The Tier-2 escalation volume.
FREE_TEXT = "free_text"

STRATEGIES = (PRINTED, OFFICE_USE, SINGLE_MARK, NUMERIC, FREE_TEXT)

#: Strategies that are actually read by Tier-1 (and so can escalate to Tier-2).
READABLE_STRATEGIES = (SINGLE_MARK, NUMERIC, FREE_TEXT)


def strategy_for(column: dict) -> str:
    """Map one ``layout.json`` column entry onto a processing strategy."""
    flags = set(column.get("flags") or ())
    ctype = column["type"]
    if OFFICE_USE in flags or ctype == "code":
        return OFFICE_USE
    if ctype == "line_number":
        return PRINTED
    if SINGLE_MARK in flags or ctype in ("yes_no", "enum"):
        return SINGLE_MARK
    if ctype in ("integer", "currency"):
        return NUMERIC
    return FREE_TEXT


@dataclass(frozen=True)
class CellRef:
    """One addressable cell on one page side, with everything needed to read it.

    ``cell_id`` is stable across runs and template versions for the same
    ``(line, column)``, which is what makes the idempotency cache in
    :mod:`pipeline.cache` a diff rather than a migration.
    """

    cell_id: str
    line: int
    side: str
    column_id: str
    column_number: Optional[int]
    code_letter: Optional[str]
    column_name: str
    column_label: str
    column_group: str
    column_type: str
    flags: Tuple[str, ...]
    supplementary: bool
    strategy: str
    box: Tuple[float, float, float, float]  # fractional (x0, y0, x1, y1)

    @property
    def readable(self) -> bool:
        return self.strategy in READABLE_STRATEGIES

    @property
    def ditto_prone(self) -> bool:
        return "ditto_prone" in self.flags


def _cell_id(line: int, column_id: str) -> str:
    return f"L{line:02d}.{column_id}"


def enumerate_cells(layout: dict, side: str) -> List[CellRef]:
    """Every cell on one side of a 1940 sheet, main grid then supplementary.

    The supplementary block (columns 35-50 plus the lettered office-use boxes)
    is only produced for the two lines that side actually sampled -- side A asks
    them of lines 14 and 29, side B of lines 55 and 68 -- matching how
    ``cell_box()`` dispatches on the supplementary row pool. Emitting them for
    all 40 lines would invent cells that do not exist on the paper.
    """
    if side not in layout["sides"]:
        raise LayoutError(f"unknown side {side!r}; expected one of {sorted(layout['sides'])}")
    spec = layout["sides"][side]
    cells: List[CellRef] = []

    for row in layout["rows"][side]:
        for column in layout["columns"]:
            cells.append(_make(layout, side, row, column, supplementary=False))

    supplementary_lines = set(spec.get("supplementary_lines") or ())
    for row in layout["supplementary_rows"][side]:
        if row["line"] not in supplementary_lines:
            continue
        for column in layout["supplementary_columns"]:
            cells.append(_make(layout, side, row, column, supplementary=True))
    return cells


def _make(layout: dict, side: str, row: dict, column: dict, *, supplementary: bool) -> CellRef:
    return CellRef(
        cell_id=_cell_id(row["line"], column["id"]),
        line=row["line"],
        side=side,
        column_id=column["id"],
        column_number=column.get("column"),
        code_letter=column.get("code_letter"),
        column_name=column["name"],
        column_label=column.get("label", column["name"]),
        column_group=column.get("group", ""),
        column_type=column["type"],
        flags=tuple(column.get("flags") or ()),
        supplementary=supplementary,
        strategy=strategy_for(column),
        box=(column["x0"], row["y0"], column["x1"], row["y1"]),
    )


def line_number_columns(layout: dict) -> List[dict]:
    """The two pre-printed line-number margin strips of the main grid.

    :mod:`pipeline.registration` reads these to recover each page's row phase
    (which printed line sits where) without relying on a rule-comb fit that
    cannot tell one uniform row pitch from the next.
    """
    return [c for c in layout["columns"] if c["type"] == "line_number"]


def main_rule_fractions(layout: dict) -> List[float]:
    """Unique fractional x of every printed vertical rule in the main grid."""
    seen = set()
    for column in layout["columns"]:
        seen.add(round(column["x0"], 6))
        seen.add(round(column["x1"], 6))
    return sorted(seen)


def row_rule_fractions(layout: dict, side: str) -> List[float]:
    """Unique fractional y of every printed horizontal rule the pipeline fits.

    Includes the table's outer top/bottom rules and the supplementary-block
    rows as well as the 40 main-grid rows. The main grid alone has a uniform
    pitch, so a comb fit against it is *phase-ambiguous* by exactly one row --
    the non-uniform outer and supplementary rules are what break the tie.
    """
    reg = layout["registration"]
    seen = {round(reg["y_top"], 6), round(reg["y_bottom"], 6)}
    for pool in (layout["rows"][side], layout["supplementary_rows"][side]):
        for row in pool:
            seen.add(round(row["y0"], 6))
            seen.add(round(row["y1"], 6))
    return sorted(seen)


def row_centres(layout: dict, side: str) -> Dict[int, float]:
    """Fractional y of the centre of each main-grid row, keyed by printed line."""
    return {r["line"]: (r["y0"] + r["y1"]) / 2.0 for r in layout["rows"][side]}


def row_pitch(layout: dict, side: str) -> float:
    """Mean fractional height of a main-grid row."""
    rows = layout["rows"][side]
    return sum(r["y1"] - r["y0"] for r in rows) / len(rows)


def sides(layout: dict) -> List[str]:
    return sorted(layout["sides"])


def lines_for_side(layout: dict, side: str) -> List[int]:
    return [r["line"] for r in layout["rows"][side]]


def summarise_strategies(cells: Sequence[CellRef]) -> Dict[str, int]:
    counts: Dict[str, int] = {s: 0 for s in STRATEGIES}
    for cell in cells:
        counts[cell.strategy] += 1
    return counts


# --------------------------------------------------------------------------- #
# Column-selective escalation (issue #93 / DESIGN.md, phase0.md §7.4 lever 2)
# --------------------------------------------------------------------------- #

#: The columns a name-searchable index actually needs, per phase0.md §7.4's
#: second lever: "name, relationship, sex, age, birthplace and residence-1935 --
#: roughly a quarter of the escalated volume." ``column_name`` values (stable
#: across template versions), not column numbers, so this list survives a
#: layout.json revision that renumbers columns.
INDEX_COLUMNS: Tuple[str, ...] = (
    "name",
    "relationship_to_head",
    "sex",
    "age_at_last_birthday",
    "place_of_birth",
    "residence_1935_city",
    "residence_1935_county",
    "residence_1935_state",
)

#: Name for the ``INDEX_COLUMNS`` preset, so ``--tier2-columns index`` does not
#: require spelling the list out on every invocation.
INDEX_PRESET = "index"
#: Name for "no restriction" -- the reproducible default that touches every
#: readable column, exactly as before this lever existed.
ALL_COLUMNS = "all"


def parse_column_selection(spec: Optional[str]) -> Optional[Tuple[str, ...]]:
    """Resolve a ``--tier2-columns`` value to a tuple of ``column_name`` values.

    ``None`` (or the literal ``"all"``) means no restriction -- every readable
    cell may escalate, which is the default and the reproducible baseline. The
    ``"index"`` preset is :data:`INDEX_COLUMNS`; anything else is treated as a
    comma-separated list of ``column_name`` values, so an operator can target a
    custom set without editing code.
    """
    if not spec or spec == ALL_COLUMNS:
        return None
    if spec == INDEX_PRESET:
        return INDEX_COLUMNS
    return tuple(name.strip() for name in spec.split(",") if name.strip())


def cell_in_selection(cell: CellRef, columns: Optional[Sequence[str]]) -> bool:
    """Whether ``cell`` is eligible to escalate under a column selection.

    ``columns is None`` means no restriction (every cell is eligible), matching
    :func:`parse_column_selection`'s ``None`` for ``"all"``.
    """
    return columns is None or cell.column_name in columns


def index_column_cell_share(layout: Optional[dict] = None, side: str = "A") -> float:
    """Share of *escalatable* cells that fall in :data:`INDEX_COLUMNS`.

    Computed from the real committed ``layout.json`` schema rather than assumed:
    this is what replaces phase0.md §7.4's "~25%" hand estimate for the
    column-selective escalation lever with a number derived from the actual form
    layout. Both sides carry the same columns, so either side gives the same
    share; ``side`` exists only so a caller can be explicit.
    """
    layout = layout or load_layout()
    cells = enumerate_cells(layout, side)
    readable = [c for c in cells if c.readable]
    if not readable:
        return 0.0
    selected = [c for c in readable if c.column_name in INDEX_COLUMNS]
    return len(selected) / len(readable)
