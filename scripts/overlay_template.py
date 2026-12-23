#!/usr/bin/env python3
"""Render ``templates/1940/layout.json`` as a grid over a real 1940 census page.

This is a **debug / visual-verification** tool, not part of the OCR pipeline. Its
whole job is to answer one question by eye: *do the template's column and row
boundaries actually land on the printed rules of the form?*

Unlike ``scripts/fetch_1940_ed.py`` (deliberately stdlib-only, because it is the
acquisition path), this script needs to draw on a JPEG, so it depends on
**Pillow**::

    python3 -m pip install -r scripts/requirements.txt   # Pillow>=10

It never touches the network. The sample imagery must already be on disk;
populate it with::

    python3 scripts/fetch_1940_ed.py

Examples
--------
    # Default: overlay the grid on the grading-anchor page (frame 01077, side B)
    scripts/overlay_template.py

    # Zoom in on the top-left corner of the data grid to check alignment closely
    scripts/overlay_template.py --region 0.04,0.20,0.35,0.45 --scale 1.0

    # Any other page: register the template to that frame's printed rules first
    scripts/overlay_template.py --image .../m-t0627-00837-01076.jpg --side A --register

    # Crop one cell: line 42, column 7 (name) -- should read "Zollinger, Lee W"
    scripts/overlay_template.py --cell 42:7

    # Validate the template without rendering anything (no Pillow needed)
    scripts/overlay_template.py --validate-only

Notes
-----
**Column lookups search the main grid first.** ``--cell LINE:COLUMN`` and
:func:`find_column` try ``layout["columns"]`` before
``layout["supplementary_columns"]``, so a *name* carried by both pools always
resolves to the main-grid entry. Three supplementary entries collide that way
today -- ``name``, ``line_number_left`` and ``line_number_right`` -- and are
reachable only through their ``id``: ``supp_35_name``,
``supp_line_line_number_left`` and ``supp_line_line_number_right``. Prefer the
``id`` whenever you mean the sampled-line block; a bare name silently gives you
the main grid.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_LAYOUT = os.path.join(REPO_ROOT, "templates", "1940", "layout.json")
DEFAULT_IMAGE = os.path.join(
    REPO_ROOT, "data", "raw", "1940", "il", "livingston-county", "53-51",
    "m-t0627-00837-01077.jpg",
)
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "data", "overlays")

FETCH_HINT = (
    "run `python3 scripts/fetch_1940_ed.py` to download ED 53-51 into "
    "data/raw/1940/il/livingston-county/53-51/ (this tool never fetches from S3 "
    "itself -- network I/O stays in fetch_1940_ed.py)"
)
PILLOW_HINT = (
    "Pillow is required to render an overlay: "
    "`python3 -m pip install -r scripts/requirements.txt` (or `pip install Pillow`). "
    "Use --validate-only to check the template without Pillow."
)

SCHEMA = "censusapi/page-layout/v1"

COLOR = {
    "main_column": (220, 30, 30),
    "main_column_code": (255, 140, 0),
    "sub_cell": (255, 200, 60),
    "row": (30, 90, 220),
    "grid_bounds": (0, 170, 90),
    "supp_column": (170, 40, 200),
    "supp_row": (0, 150, 200),
    "zone": (0, 170, 90),
    "header_field": (0, 190, 190),
    "label": (200, 0, 0),
}


class LayoutError(ValueError):
    """The layout template is missing, unreadable, or schema-invalid."""


# --------------------------------------------------------------------------- #
# Layout loading + validation (pure stdlib -- importable without Pillow)
# --------------------------------------------------------------------------- #

_REQUIRED_TOP = (
    "schema",
    "layout_version",
    "census_year",
    "form",
    "coordinates",
    "calibration",
    "registration",
    "sides",
    "zones",
    "column_types",
    "column_flags",
    "columns",
    "supplementary_columns",
    "rows",
    "supplementary_rows",
)
_REQUIRED_COLUMN = ("id", "column", "code_letter", "name", "label", "group", "type", "flags", "x0", "x1")
_REQUIRED_ROW = ("line", "index", "y0", "y1")
_REQUIRED_ZONES = (
    "page_header",
    "column_header",
    "main_grid",
    "supplementary_block",
    "footer_notes",
)
_SIDES = ("A", "B")
_ROWS_PER_SIDE = 40
_MAIN_COLUMN_NUMBERS = tuple(range(1, 35))
_SUPP_COLUMN_NUMBERS = tuple(range(35, 51))
# Contiguity tolerance, in fractional units: the printed rules have real width,
# so adjacent cells share a boundary rather than leaving a gap.
_EPS = 1e-6
# Column ``id``/``code_letter`` charset. These are user-facing *selectors* that
# get interpolated straight into an output filename by the --cell path (see
# ``main``), so keeping them free of path separators, "..", spaces and shell
# metacharacters is a schema-level invariant rather than a promise the
# filename-building code has to re-check every time.
_SELECTOR_RE = re.compile(r"[A-Za-z0-9_]+")


def load_layout(path: str = DEFAULT_LAYOUT) -> dict:
    """Read and validate a layout template. Raises :class:`LayoutError`."""
    if not os.path.exists(path):
        raise LayoutError(f"layout template not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            layout = json.load(handle)
    except json.JSONDecodeError as exc:
        raise LayoutError(f"layout template is not valid JSON: {path}: {exc}") from exc
    problems = validate_layout(layout)
    if problems:
        raise LayoutError(
            f"layout template is invalid: {path}\n  - " + "\n  - ".join(problems)
        )
    return layout


def _bounded(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


def _check_box(box: object, label: str, errors: List[str]) -> None:
    if not isinstance(box, dict):
        errors.append(f"{label} must be an object with x0/y0/x1/y1")
        return
    for edge in ("x0", "y0", "x1", "y1"):
        if not _bounded(box.get(edge)):
            errors.append(f"{label}.{edge} must be a number in [0,1], got {box.get(edge)!r}")
            return
    if box["x0"] >= box["x1"]:
        errors.append(f"{label}: x0 ({box['x0']}) must be < x1 ({box['x1']})")
    if box["y0"] >= box["y1"]:
        errors.append(f"{label}: y0 ({box['y0']}) must be < y1 ({box['y1']})")


def _check_columns(
    columns: object,
    label: str,
    expected_numbers: Sequence[int],
    allowed_types: Iterable[str],
    allowed_flags: Iterable[str],
    errors: List[str],
) -> None:
    if not isinstance(columns, list) or not columns:
        errors.append(f"{label} must be a non-empty list")
        return
    allowed_types = set(allowed_types)
    allowed_flags = set(allowed_flags)
    seen_ids: Dict[str, int] = {}
    numbers: List[int] = []
    letters: List[str] = []
    previous_x1: Optional[float] = None
    previous_label = ""
    for position, column in enumerate(columns):
        where = f"{label}[{position}]"
        if not isinstance(column, dict):
            errors.append(f"{where} must be an object")
            continue
        for field in _REQUIRED_COLUMN:
            if field not in column:
                errors.append(f"{where} missing required field: {field}")
        cid = column.get("id")
        if isinstance(cid, str):
            if cid in seen_ids:
                errors.append(f"{where}.id duplicated: {cid}")
            if not _SELECTOR_RE.fullmatch(cid):
                errors.append(
                    f"{where}.id {cid!r} must match [A-Za-z0-9_]+ -- ids are lookup "
                    "selectors and are interpolated into output filenames"
                )
            seen_ids[cid] = position
            where = f"{label}[{cid}]"
        if column.get("type") not in allowed_types:
            errors.append(f"{where}.type {column.get('type')!r} is not declared in column_types")
        flags = column.get("flags")
        if not isinstance(flags, list):
            errors.append(f"{where}.flags must be a list")
        else:
            for flag in flags:
                if flag not in allowed_flags:
                    errors.append(f"{where}.flags contains undeclared flag {flag!r}")
        number, letter = column.get("column"), column.get("code_letter")
        if number is not None and letter is not None:
            errors.append(f"{where}: a cell is either a numbered column or a code letter, not both")
        if isinstance(number, int) and not isinstance(number, bool):
            numbers.append(number)
        if isinstance(letter, str):
            if not _SELECTOR_RE.fullmatch(letter):
                errors.append(
                    f"{where}.code_letter {letter!r} must match [A-Za-z0-9_]+ -- code "
                    "letters are lookup selectors and are interpolated into output filenames"
                )
            letters.append(letter)

        x0, x1 = column.get("x0"), column.get("x1")
        if not (_bounded(x0) and _bounded(x1)):
            errors.append(f"{where}: x0/x1 must be numbers in [0,1], got {x0!r}/{x1!r}")
            continue
        if x0 >= x1:
            errors.append(f"{where}: x0 ({x0}) must be < x1 ({x1})")
        if previous_x1 is not None:
            if x0 < previous_x1 - _EPS:
                errors.append(
                    f"{where}: x0 ({x0}) overlaps the previous column {previous_label} (x1={previous_x1})"
                )
            elif x0 > previous_x1 + _EPS:
                errors.append(
                    f"{where}: x0 ({x0}) leaves a gap after {previous_label} (x1={previous_x1}); "
                    "columns must tile the grid contiguously"
                )
        previous_x1, previous_label = x1, where

        subs = column.get("sub_cells")
        if subs is not None:
            if not isinstance(subs, list) or len(subs) < 2:
                errors.append(f"{where}.sub_cells must be a list of 2 or more boxes")
                continue
            edge = x0
            for index, sub in enumerate(subs):
                if not isinstance(sub, dict) or not (
                    _bounded(sub.get("x0")) and _bounded(sub.get("x1"))
                ):
                    errors.append(f"{where}.sub_cells[{index}] must have x0/x1 in [0,1]")
                    break
                if abs(sub["x0"] - edge) > _EPS:
                    errors.append(
                        f"{where}.sub_cells[{index}].x0 ({sub['x0']}) must continue from {edge}"
                    )
                if sub["x0"] >= sub["x1"]:
                    errors.append(f"{where}.sub_cells[{index}]: x0 must be < x1")
                edge = sub["x1"]
            else:
                if abs(edge - x1) > _EPS:
                    errors.append(f"{where}.sub_cells must end at the parent x1 ({x1}), got {edge}")

    if sorted(numbers) != list(expected_numbers):
        missing = sorted(set(expected_numbers) - set(numbers))
        extra = sorted(set(numbers) - set(expected_numbers))
        errors.append(
            f"{label}: numbered columns must be exactly {expected_numbers[0]}-{expected_numbers[-1]}"
            + (f"; missing {missing}" if missing else "")
            + (f"; unexpected {extra}" if extra else "")
        )
    duplicate_letters = sorted({x for x in letters if letters.count(x) > 1})
    if duplicate_letters:
        errors.append(f"{label}: duplicated code letters {duplicate_letters}")


def _check_rows(
    rows: object, label: str, expected_count: int, expected_lines: Optional[Sequence[int]],
    zone: Optional[dict], errors: List[str],
) -> None:
    if not isinstance(rows, list):
        errors.append(f"{label} must be a list")
        return
    if len(rows) != expected_count:
        errors.append(f"{label} must have exactly {expected_count} entries, got {len(rows)}")
    previous_y1: Optional[float] = None
    lines: List[int] = []
    for position, row in enumerate(rows):
        where = f"{label}[{position}]"
        if not isinstance(row, dict):
            errors.append(f"{where} must be an object")
            continue
        for field in _REQUIRED_ROW:
            if field not in row:
                errors.append(f"{where} missing required field: {field}")
        if isinstance(row.get("line"), int) and not isinstance(row.get("line"), bool):
            lines.append(row["line"])
        if row.get("index") != position:
            errors.append(f"{where}.index must equal its position ({position}), got {row.get('index')!r}")
        y0, y1 = row.get("y0"), row.get("y1")
        if not (_bounded(y0) and _bounded(y1)):
            errors.append(f"{where}: y0/y1 must be numbers in [0,1], got {y0!r}/{y1!r}")
            continue
        if y0 >= y1:
            errors.append(f"{where}: y0 ({y0}) must be < y1 ({y1})")
        if previous_y1 is not None and abs(y0 - previous_y1) > 1e-4:
            errors.append(
                f"{where}: y0 ({y0}) must continue from the previous row's y1 ({previous_y1})"
            )
        if zone is not None:
            bounds = zone.get("bounds", {})
            if _bounded(bounds.get("y0")) and y0 < bounds["y0"] - 1e-4:
                errors.append(f"{where}: y0 ({y0}) starts above its zone (y0={bounds['y0']})")
            if _bounded(bounds.get("y1")) and y1 > bounds["y1"] + 1e-4:
                errors.append(f"{where}: y1 ({y1}) runs past its zone (y1={bounds['y1']})")
        previous_y1 = y1
    if expected_lines is not None and lines and lines != list(expected_lines):
        errors.append(f"{label}: line numbers must be {list(expected_lines)}, got {lines}")


def validate_layout(layout: object) -> List[str]:
    """Return a list of schema violations (empty list == valid)."""
    errors: List[str] = []
    if not isinstance(layout, dict):
        return ["layout must be a JSON object"]

    for field in _REQUIRED_TOP:
        if field not in layout:
            errors.append(f"missing required field: {field}")
    if layout.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}, got {layout.get('schema')!r}")
    version = layout.get("layout_version")
    if not isinstance(version, str) or not version.strip():
        errors.append(f"layout_version must be a non-empty string, got {version!r}")
    elif not all(part.isdigit() for part in version.split(".")):
        errors.append(f"layout_version must be dotted-numeric (e.g. '1.0.0'), got {version!r}")
    if layout.get("census_year") != 1940:
        errors.append(f"census_year must be 1940, got {layout.get('census_year')!r}")

    coordinates = layout.get("coordinates")
    if not isinstance(coordinates, dict) or coordinates.get("units") != "fraction":
        errors.append("coordinates.units must be 'fraction' (bounds are resolution-independent)")

    calibration = layout.get("calibration")
    if not isinstance(calibration, dict) or not isinstance(calibration.get("reference_image"), dict):
        errors.append("calibration.reference_image is required (which page the bounds were measured on)")
    else:
        reference = calibration["reference_image"]
        for field in ("filename", "roll", "frame", "side", "width_px", "height_px"):
            if not reference.get(field):
                errors.append(f"calibration.reference_image.{field} is required")

    registration = layout.get("registration")
    if not isinstance(registration, dict):
        errors.append("registration must be an object with x_left/x_right/y_top/y_bottom anchors")
    else:
        for anchor in ("x_left", "x_right", "y_top", "y_bottom"):
            if not _bounded(registration.get(anchor)):
                errors.append(f"registration.{anchor} must be a number in [0,1], got {registration.get(anchor)!r}")
        if _bounded(registration.get("x_left")) and _bounded(registration.get("x_right")):
            if registration["x_left"] >= registration["x_right"]:
                errors.append("registration.x_left must be < registration.x_right")
        if _bounded(registration.get("y_top")) and _bounded(registration.get("y_bottom")):
            if registration["y_top"] >= registration["y_bottom"]:
                errors.append("registration.y_top must be < registration.y_bottom")

    zones = layout.get("zones")
    if not isinstance(zones, dict):
        errors.append("zones must be an object")
        zones = {}
    for name in _REQUIRED_ZONES:
        zone = zones.get(name)
        if not isinstance(zone, dict):
            errors.append(f"zones.{name} is required")
            continue
        _check_box(zone.get("bounds"), f"zones.{name}.bounds", errors)
    header = zones.get("page_header")
    if isinstance(header, dict):
        fields = header.get("fields")
        if not isinstance(fields, list) or not fields:
            errors.append("zones.page_header.fields must be a non-empty list")
        else:
            for position, field in enumerate(fields):
                if not isinstance(field, dict) or not field.get("id"):
                    errors.append(f"zones.page_header.fields[{position}] needs an id")
                    continue
                _check_box(field.get("bounds"), f"zones.page_header.fields[{field['id']}].bounds", errors)
    main_zone = zones.get("main_grid") if isinstance(zones.get("main_grid"), dict) else None
    supp_zone = zones.get("supplementary_block") if isinstance(zones.get("supplementary_block"), dict) else None
    if main_zone and supp_zone:
        main_bounds, supp_bounds = main_zone.get("bounds", {}), supp_zone.get("bounds", {})
        if _bounded(main_bounds.get("y1")) and _bounded(supp_bounds.get("y0")):
            if supp_bounds["y0"] < main_bounds["y1"] - _EPS:
                errors.append(
                    "zones.supplementary_block must sit below zones.main_grid -- the "
                    "sampled-line block is a distinct sub-region, not part of the 40-line grid"
                )
        if main_zone.get("row_count") != _ROWS_PER_SIDE:
            errors.append(f"zones.main_grid.row_count must be {_ROWS_PER_SIDE}, got {main_zone.get('row_count')!r}")

    types = layout.get("column_types") if isinstance(layout.get("column_types"), dict) else {}
    flags = layout.get("column_flags") if isinstance(layout.get("column_flags"), dict) else {}
    if not types:
        errors.append("column_types must be a non-empty object (the declared type vocabulary)")
    if not flags:
        errors.append("column_flags must be a non-empty object (the declared flag vocabulary)")
    _check_columns(layout.get("columns"), "columns", _MAIN_COLUMN_NUMBERS, types, flags, errors)
    _check_columns(
        layout.get("supplementary_columns"), "supplementary_columns",
        _SUPP_COLUMN_NUMBERS, types, flags, errors,
    )

    sides = layout.get("sides")
    if not isinstance(sides, dict) or set(sides) != set(_SIDES):
        errors.append(f"sides must describe exactly {list(_SIDES)}, got {sorted(sides) if isinstance(sides, dict) else sides!r}")
        sides = {}
    rows = layout.get("rows") if isinstance(layout.get("rows"), dict) else {}
    supp_rows = layout.get("supplementary_rows") if isinstance(layout.get("supplementary_rows"), dict) else {}
    for side in _SIDES:
        spec = sides.get(side)
        if not isinstance(spec, dict):
            continue
        first, last = spec.get("first_line"), spec.get("last_line")
        if not isinstance(first, int) or not isinstance(last, int) or last - first + 1 != _ROWS_PER_SIDE:
            errors.append(f"sides.{side}: first_line/last_line must span exactly {_ROWS_PER_SIDE} lines")
            expected_lines = None
        else:
            expected_lines = range(first, last + 1)
        if side not in rows:
            errors.append(f"rows.{side} is required")
        else:
            _check_rows(rows[side], f"rows.{side}", _ROWS_PER_SIDE, expected_lines, main_zone, errors)
        sampled = spec.get("supplementary_lines")
        if not isinstance(sampled, list) or len(sampled) != 2:
            errors.append(f"sides.{side}.supplementary_lines must list the 2 sampled lines")
            sampled = None
        elif expected_lines is not None:
            for line in sampled:
                if line not in expected_lines:
                    errors.append(
                        f"sides.{side}.supplementary_lines: line {line} is outside this side's range "
                        f"{first}-{last}"
                    )
        if side not in supp_rows:
            errors.append(f"supplementary_rows.{side} is required")
        else:
            _check_rows(supp_rows[side], f"supplementary_rows.{side}", 2, sampled, supp_zone, errors)
    if isinstance(rows, dict):
        for extra in sorted(set(rows) - set(_SIDES)):
            errors.append(f"rows.{extra} is not a known side")
    return errors


# --------------------------------------------------------------------------- #
# Cell geometry helpers
# --------------------------------------------------------------------------- #


def side_for_line(layout: dict, line: int) -> str:
    for side, spec in layout["sides"].items():
        if spec["first_line"] <= line <= spec["last_line"]:
            return side
    raise LayoutError(
        f"line {line} is not on a 1940 sheet; valid lines are 1-80 (side A = 1-40, side B = 41-80)"
    )


def find_column(layout: dict, selector: str, *, want_pool: bool = False):
    """Look a column up by printed number ("7"), code letter ("A"), or name.

    With ``want_pool=True`` the return value is ``(column, is_supplementary)``,
    where the flag records *which pool the match came from*. Callers that need
    to know whether a column belongs to the supplementary block must use that
    flag rather than inspecting ``column["column"]``: 22 of the 38
    supplementary entries carry ``"column": null`` (the code letters G-Z plus
    the two margin line-number strips), so a number-range test misclassifies
    them as main-grid columns.

    **Pool order is significant.** ``pools`` tries ``layout["columns"]`` (the
    main grid) before ``layout["supplementary_columns"]`` at every lookup
    stage, so a *name* that exists in both pools always resolves to the
    main-grid entry -- silently, with no ambiguity error. Three supplementary
    entries currently collide with a main-grid name -- listed as
    ``name`` -> what the lookup returns / what you probably wanted::

        name               -> main_07_name                 / supp_35_name
        line_number_left   -> main_line_line_number_left   / supp_line_line_number_left
        line_number_right  -> main_line_line_number_right  / supp_line_line_number_right

    Address those three by ``id`` when you mean the sampled-line block -- the
    ``id`` is their only unambiguous selector. Numbers and code letters are
    unique across both pools, so only name lookups are affected. This ordering
    is a pinned contract, not an accident: see
    ``test_name_lookups_prefer_the_main_grid_on_a_collision`` in
    ``scripts/test_overlay_template.py``.
    """
    selector = str(selector).strip()
    pools = ((layout["columns"], False), (layout["supplementary_columns"], True))

    def found(column: dict, is_supplementary: bool):
        return (column, is_supplementary) if want_pool else column

    if selector.isdigit():
        number = int(selector)
        for pool, is_supplementary in pools:
            for column in pool:
                if column["column"] == number:
                    return found(column, is_supplementary)
        raise LayoutError(f"no column numbered {number} (1-34 main grid, 35-50 supplementary)")
    upper = selector.upper()
    for pool, is_supplementary in pools:
        for column in pool:
            if column["code_letter"] == upper:
                return found(column, is_supplementary)
    for pool, is_supplementary in pools:
        for column in pool:
            if column["name"] == selector or column["id"] == selector:
                return found(column, is_supplementary)
    raise LayoutError(f"no column matches {selector!r} (try a number 1-50, a code letter, or a column name)")


def cell_box(layout: dict, line: int, selector: str) -> Tuple[float, float, float, float]:
    """Fractional ``(x0, y0, x1, y1)`` for one cell, addressed by ``(line, column)``."""
    side = side_for_line(layout, line)
    column, supplementary = find_column(layout, selector, want_pool=True)
    if supplementary:
        rows = layout["supplementary_rows"][side]
    else:
        rows = layout["rows"][side]
    for row in rows:
        if row["line"] == line:
            return column["x0"], row["y0"], column["x1"], row["y1"]
    if supplementary:
        sampled = layout["sides"][side]["supplementary_lines"]
        raise LayoutError(
            f"column {selector} is a supplementary-question column, only asked on lines "
            f"{sampled} of side {side}; line {line} has no such cell"
        )
    raise LayoutError(f"line {line} not found in rows.{side}")


class Transform:
    """Maps template fractions to pixels on one specific page image.

    Without registration this is just ``frac * size`` -- correct only for the
    calibration frame. With registration the template's four anchor fractions
    are fitted to the anchor rules actually found on *this* page, which absorbs
    the frame-to-frame variation in scan size and paper placement.
    """

    def __init__(self, width: int, height: int, anchors: Optional[Dict[str, float]] = None,
                 layout_anchors: Optional[Dict[str, float]] = None) -> None:
        self.width, self.height = width, height
        self.registered = bool(anchors and layout_anchors)
        if self.registered:
            assert anchors is not None and layout_anchors is not None
            self.x_scale = (anchors["x_right"] - anchors["x_left"]) / (
                (layout_anchors["x_right"] - layout_anchors["x_left"]) * width
            )
            self.x_shift = anchors["x_left"] - layout_anchors["x_left"] * width * self.x_scale
            self.y_scale = (anchors["y_bottom"] - anchors["y_top"]) / (
                (layout_anchors["y_bottom"] - layout_anchors["y_top"]) * height
            )
            self.y_shift = anchors["y_top"] - layout_anchors["y_top"] * height * self.y_scale
        else:
            self.x_scale = self.y_scale = 1.0
            self.x_shift = self.y_shift = 0.0

    def x(self, fraction: float) -> int:
        return round(fraction * self.width * self.x_scale + self.x_shift)

    def y(self, fraction: float) -> int:
        return round(fraction * self.height * self.y_scale + self.y_shift)

    def box(self, box: Sequence[float]) -> Tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        return (self.x(x0), self.y(y0), self.x(x1), self.y(y1))

    def describe(self) -> str:
        if not self.registered:
            return "no registration (template fractions applied directly)"
        return (
            f"registered: x scale {self.x_scale:.4f} shift {self.x_shift:+.1f}px, "
            f"y scale {self.y_scale:.4f} shift {self.y_shift:+.1f}px"
        )


_INK = 150          # 8-bit level below which a pixel counts as printed ink
_MIN_COVERAGE = 0.78  # fraction of the scan band a rule must darken
_MAX_RULE_PX = 30     # thicker than this is a film margin or a header band, not a rule
_MAX_NEIGHBOUR = 0.35  # a rule must be locally isolated (excludes dark film margins)


def _coverage(image, axis: str, lo: int, hi: int, stride: int = 8, slack: int = 4) -> List[float]:
    """Per-column (axis='x') or per-row (axis='y') fraction of ink in a band.

    ``slack`` absorbs the ~0.3 degrees of skew every microfilm frame carries: a
    rule is counted as present at offset *i* if any pixel within +/-``slack`` of
    *i* is ink, so a drifting rule still reads as one continuous run.
    """
    pixels = image.load()
    width, height = image.size
    samples = range(lo, hi, stride)
    count = len(samples) or 1
    if axis == "x":
        return [
            sum(
                1 for y in samples
                if any(pixels[k, y] < _INK for k in range(max(0, x - slack), min(width, x + slack + 1)))
            ) / count
            for x in range(width)
        ]
    return [
        sum(
            1 for x in samples
            if any(pixels[x, k] < _INK for k in range(max(0, y - slack), min(height, y + slack + 1)))
        ) / count
        for y in range(height)
    ]


def _rules(coverage: Sequence[float], margin: int) -> List[float]:
    """Centres of thin, locally isolated, high-coverage runs -- i.e. printed rules."""
    runs: List[List[int]] = []
    for index in range(margin, len(coverage) - margin):
        if coverage[index] < _MIN_COVERAGE:
            continue
        if runs and index - runs[-1][-1] <= 3:
            runs[-1].append(index)
        else:
            runs.append([index])
    found: List[float] = []
    for run in runs:
        if len(run) > _MAX_RULE_PX:
            continue  # a wide dark band, not a rule
        before = coverage[max(0, run[0] - 45):max(0, run[0] - 12)]
        after = coverage[run[-1] + 12:run[-1] + 45]
        flank = list(before) + list(after)
        if flank and sum(flank) / len(flank) > _MAX_NEIGHBOUR:
            continue  # sits inside a dark region (film margin) rather than on paper
        found.append(sum(run) / len(run))
    return found


def detect_anchors(image) -> Dict[str, float]:
    """Find the table's outermost printed rules on this page, in pixels."""
    grey = image.convert("L")
    width, height = grey.size
    vertical = _rules(
        _coverage(grey, "x", round(height * 0.32), round(height * 0.68)), margin=round(width * 0.02)
    )
    horizontal = _rules(
        _coverage(grey, "y", round(width * 0.16), round(width * 0.54)), margin=round(height * 0.02)
    )
    if len(vertical) < 2 or len(horizontal) < 2:
        raise LayoutError(
            "registration failed: could not find the table's outer rules on this page "
            f"({len(vertical)} vertical, {len(horizontal)} horizontal candidates). "
            "Render without --register and compare by eye instead."
        )
    return {
        "x_left": vertical[0],
        "x_right": vertical[-1],
        "y_top": horizontal[0],
        "y_bottom": horizontal[-1],
    }


_PLAUSIBLE_SCALE = (0.90, 1.10)


def build_transform(layout: dict, image, register: bool) -> Transform:
    """Build the fraction->pixel transform for one page.

    ``register`` is a **best-effort diagnostic**, not a production registration
    pass: it fits the template to the outer rules this page happens to expose.
    When the fit is implausible it refuses rather than silently drawing a wrong
    grid -- a real per-image registration/deskew step belongs in the OCR
    pipeline, not in a visualisation tool.
    """
    width, height = image.size
    if not register:
        return Transform(width, height)
    anchors = detect_anchors(image)
    layout_anchors = {key: layout["registration"][key] for key in ("x_left", "x_right", "y_top", "y_bottom")}
    transform = Transform(width, height, anchors, layout_anchors)
    low, high = _PLAUSIBLE_SCALE
    for axis, scale in (("x", transform.x_scale), ("y", transform.y_scale)):
        if not low <= scale <= high:
            raise LayoutError(
                f"registration rejected: detected {axis} scale {scale:.3f} is outside the plausible "
                f"range {low}-{high}, so the anchor rules found on this page are not the table's "
                "outer border (heavy film margin, a torn edge, or a bled-through rule). Re-run "
                "without --register and compare by eye."
            )
    return transform


def _to_pixels(box: Sequence[float], width: int, height: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return (round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height))


# --------------------------------------------------------------------------- #
# Rendering (Pillow)
# --------------------------------------------------------------------------- #


def _require_pillow():
    try:
        from PIL import Image, ImageDraw  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(f"error: {PILLOW_HINT}") from exc
    return Image, ImageDraw


def _open_image(path: str):
    if not os.path.exists(path):
        raise SystemExit(
            f"error: sample image not found: {path}\n"
            f"       {FETCH_HINT}"
        )
    Image, _ = _require_pillow()
    try:
        return Image.open(path)
    except OSError as exc:
        raise SystemExit(f"error: cannot read {path} as an image: {exc}") from exc


def _load_font(size: int):
    from PIL import ImageFont  # noqa: PLC0415

    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_overlay(
    layout: dict,
    image_path: str,
    out_path: str,
    side: Optional[str] = None,
    scale: float = 0.25,
    region: Optional[Sequence[float]] = None,
    draw_zones: bool = True,
    draw_labels: bool = True,
    register: bool = False,
) -> str:
    """Draw the template grid over ``image_path`` and save it to ``out_path``."""
    _, ImageDraw = _require_pillow()
    source = _open_image(image_path)
    width, height = source.size
    if side is None:
        side = layout["calibration"]["reference_image"].get("side") or "A"
    if side not in layout["sides"]:
        raise SystemExit(f"error: --side must be one of {sorted(layout['sides'])}, got {side!r}")
    transform = build_transform(layout, source, register)
    print(f"  {width}x{height}px, side {side}, {transform.describe()}")

    canvas = source.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    # Line weights scale with the output, so a 0.25 thumbnail still shows them.
    weight = max(1, round(3 / max(scale, 0.05)))
    thin = max(1, weight // 2)

    def line(x0, y0, x1, y1, color, w):
        draw.line([(x0, y0), (x1, y1)], fill=color, width=w)

    def rect(box, color, w):
        x0, y0, x1, y1 = transform.box(box)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=w)

    grid = layout["zones"]["main_grid"]["bounds"]
    gx0, gy0, gx1, gy1 = transform.box((grid["x0"], grid["y0"], grid["x1"], grid["y1"]))
    supp = layout["zones"]["supplementary_block"]["bounds"]
    sx0, sy0, sx1, sy1 = transform.box((supp["x0"], supp["y0"], supp["x1"], supp["y1"]))

    if draw_zones:
        for name, zone in layout["zones"].items():
            bounds = zone["bounds"]
            rect((bounds["x0"], bounds["y0"], bounds["x1"], bounds["y1"]), COLOR["zone"], thin)
            if name == "page_header":
                for field in zone.get("fields", []):
                    box = field["bounds"]
                    rect((box["x0"], box["y0"], box["x1"], box["y1"]), COLOR["header_field"], thin)

    # main grid: column boundaries then row boundaries
    for column in layout["columns"]:
        color = COLOR["main_column_code"] if column["type"] == "code" else COLOR["main_column"]
        for edge in (column["x0"], column["x1"]):
            x = transform.x(edge)
            line(x, gy0, x, gy1, color, weight)
        for sub in column.get("sub_cells", [])[1:]:
            x = transform.x(sub["x0"])
            line(x, gy0, x, gy1, COLOR["sub_cell"], thin)
    for row in layout["rows"][side]:
        for edge in (row["y0"], row["y1"]):
            y = transform.y(edge)
            line(gx0, y, gx1, y, COLOR["row"], thin)
    draw.rectangle([gx0, gy0, gx1, gy1], outline=COLOR["grid_bounds"], width=weight)

    # supplementary block
    for column in layout["supplementary_columns"]:
        for edge in (column["x0"], column["x1"]):
            x = transform.x(edge)
            line(x, sy0, x, sy1, COLOR["supp_column"], weight)
        for sub in column.get("sub_cells", [])[1:]:
            x = transform.x(sub["x0"])
            line(x, sy0, x, sy1, COLOR["sub_cell"], thin)
    for row in layout["supplementary_rows"][side]:
        for edge in (row["y0"], row["y1"]):
            y = transform.y(edge)
            line(sx0, y, sx1, y, COLOR["supp_row"], thin)

    if draw_labels:
        font = _load_font(max(12, round(26 / max(scale, 0.05))))
        for column in layout["columns"]:
            text = str(column["column"] or column["code_letter"] or "#")
            x = transform.x((column["x0"] + column["x1"]) / 2)
            draw.text((x, gy0 - font.size - 4), text, fill=COLOR["label"], font=font, anchor="mm")
        for row in layout["rows"][side]:
            y = transform.y((row["y0"] + row["y1"]) / 2)
            draw.text((gx0 - 8, y), str(row["line"]), fill=COLOR["label"], font=font, anchor="rm")
        for column in layout["supplementary_columns"]:
            text = str(column["column"] or column["code_letter"] or "#")
            x = transform.x((column["x0"] + column["x1"]) / 2)
            draw.text((x, sy1 + font.size), text, fill=COLOR["label"], font=font, anchor="mm")

    if region:
        rx0, ry0, rx1, ry1 = region
        canvas = canvas.crop(_to_pixels((rx0, ry0, rx1, ry1), width, height))
    if scale != 1.0:
        canvas = canvas.resize((max(1, round(canvas.width * scale)), max(1, round(canvas.height * scale))))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_cell(
    layout: dict, image_path: str, line: int, selector: str, out_path: str,
    pad: int = 6, register: bool = False,
) -> str:
    """Crop a single ``(line, column)`` cell -- the tightest alignment check there is."""
    source = _open_image(image_path)
    width, height = source.size
    transform = build_transform(layout, source, register)
    # Echo the side the line resolved to: sides A and B currently share row
    # geometry, so a wrong --image/--cell pairing is invisible in the crop
    # itself. Printing it makes the diagnostic self-documenting.
    side = side_for_line(layout, line)
    print(f"  {width}x{height}px, side {side}, {transform.describe()}")
    x0, y0, x1, y1 = transform.box(cell_box(layout, line, selector))
    crop = source.crop((max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    crop.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _parse_region(value: str) -> List[float]:
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--region takes x0,y0,x1,y1 as fractions of the page")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--region values must be numbers: {value}") from exc
    if not all(0.0 <= n <= 1.0 for n in numbers):
        raise argparse.ArgumentTypeError("--region values must be fractions in [0,1]")
    if numbers[0] >= numbers[2] or numbers[1] >= numbers[3]:
        raise argparse.ArgumentTypeError("--region needs x0 < x1 and y0 < y1")
    return numbers


def _parse_cell(value: str) -> Tuple[int, str]:
    if ":" not in value:
        raise argparse.ArgumentTypeError("--cell takes LINE:COLUMN, e.g. 42:7")
    line, selector = value.split(":", 1)
    try:
        return int(line), selector
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--cell LINE must be an integer: {value}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render templates/1940/layout.json over a real 1940 population-schedule page.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="page image (default: the ED 53-51 grading anchor, frame 01077)")
    parser.add_argument("--layout", default=DEFAULT_LAYOUT, help="layout template JSON")
    parser.add_argument("--side", default=None, choices=("A", "B"), help="which side's line numbering to draw (default: the calibration image's side)")
    parser.add_argument("--out", default=None, help="output PNG (default: data/overlays/<stem>-overlay.png)")
    parser.add_argument("--scale", type=float, default=0.25, help="output scale factor (default: 0.25)")
    parser.add_argument("--region", type=_parse_region, default=None, metavar="X0,Y0,X1,Y1", help="crop to a fractional region of the raw image before scaling (for close-up checks)")
    parser.add_argument("--cell", type=_parse_cell, default=None, metavar="LINE:COLUMN", help="crop one cell instead of drawing the grid, e.g. 42:7 or 42:name")
    parser.add_argument("--register", action="store_true", help="fit the template to this page's printed rules before drawing (needed for any frame other than the calibration frame)")
    parser.add_argument("--no-zones", dest="zones", action="store_false", help="do not outline the header/footer zones")
    parser.add_argument("--no-labels", dest="labels", action="store_false", help="do not draw column/line number labels")
    parser.add_argument("--validate-only", action="store_true", help="validate the layout template and exit (no Pillow required)")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        layout = load_layout(args.layout)
    except LayoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"layout {args.layout}: version {layout['layout_version']} -- valid")

    if args.validate_only:
        main_columns = sum(1 for c in layout["columns"] if c["column"])
        supp_columns = sum(1 for c in layout["supplementary_columns"] if c["column"])
        print(f"  main grid: {main_columns} numbered columns, {len(layout['rows']['A'])} rows per side")
        print(f"  supplementary block: {supp_columns} numbered columns, 2 sampled rows per side")
        return 0

    stem = os.path.splitext(os.path.basename(args.image))[0]
    try:
        if args.cell:
            line, selector = args.cell
            out = args.out or os.path.join(DEFAULT_OUT_DIR, f"{stem}-line{line}-col{selector}.png")
            path = render_cell(layout, args.image, line, selector, out, register=args.register)
            print(f"  cell line {line} / column {selector} -> {path}")
        else:
            out = args.out or os.path.join(DEFAULT_OUT_DIR, f"{stem}-overlay.png")
            path = render_overlay(
                layout, args.image, out, side=args.side, scale=args.scale,
                region=args.region, draw_zones=args.zones, draw_labels=args.labels,
                register=args.register,
            )
            print(f"  overlay -> {path}")
    except LayoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
