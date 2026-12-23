"""The DESIGN.md §4 work-unit contract, as Parquet.

    Out: versioned Parquet -- rows, per-cell text + confidence + candidate
         alternates, household assembly, provenance (model id, prompt version,
         image hash, timestamp).

Shape choice (the issue leaves it to the implementer, so it is documented here):
**one Parquet row per cell**, plus two derived tables. A cell-grain fact table is
the natural unit because the tiered ladder is per cell -- a Tier-2 re-read of one
name is a single-row diff, whereas a nested person-row layout would rewrite a
whole struct to change one field. The derived tables are projections of it:

===================  ==========================================================
``cells.parquet``    One row per addressable cell of every page: text,
                     confidence, alternates, tier, ink fraction, the full
                     column semantics, and per-cell provenance. Office-use code
                     columns are **present here with ``text = null`` and
                     ``transcribed = false``** -- in the schema for
                     completeness, never sent to an OCR engine or an API.
``persons.parquet``  One row per printed line, with the main biographical
                     columns flattened and per-field confidence alongside.
``households.parquet`` One row per household in order of visitation.
===================  ==========================================================

The schema is defined as plain Python (:data:`CELL_COLUMNS` etc.) so it can be
asserted in tests without pyarrow installed; only the actual write needs pyarrow.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import PIPELINE_VERSION

SCHEMA_NAME = "censusapi/ed-transcription"
SCHEMA_VERSION = "v1"
SCHEMA = f"{SCHEMA_NAME}/{SCHEMA_VERSION}"

#: ``(column name, pyarrow type name)``. Types are named, not constructed, so
#: this module imports without pyarrow.
CELL_COLUMNS: Tuple[Tuple[str, str], ...] = (
    # --- address (the stable external-citation join key) -------------------
    ("ed", "string"),
    ("state", "string"),
    ("county", "string"),
    ("roll", "string"),
    ("frame", "string"),
    ("side", "string"),
    ("line", "int16"),
    ("cell_id", "string"),
    # --- column semantics from templates/1940/layout.json ------------------
    ("column_id", "string"),
    ("column_number", "int16"),
    ("code_letter", "string"),
    ("column_name", "string"),
    ("column_label", "string"),
    ("column_group", "string"),
    ("column_type", "string"),
    ("column_flags", "string"),
    ("supplementary", "bool"),
    ("strategy", "string"),
    ("transcribed", "bool"),
    # --- the reading ------------------------------------------------------
    ("text", "string"),
    ("confidence", "float32"),
    ("alternates", "list<string>"),
    ("tier", "int8"),
    ("method", "string"),
    ("ink_fraction", "float32"),
    ("note", "string"),
    ("tier2_stubbed", "bool"),
    # column-selective escalation (issue #93): a cell excluded by --tier2-columns
    # keeps its Tier-1 reading but Tier-2 was never *offered* it this pass --
    # "not attempted", not "absent", so a later broader pass can still fill it.
    ("tier2_not_attempted", "bool"),
    # --- provenance (DESIGN.md §4) ----------------------------------------
    ("model_id", "string"),
    ("prompt_version", "string"),
    ("image_sha256", "string"),
    ("layout_version", "string"),
    ("pipeline_version", "string"),
    ("run_id", "string"),
    ("run_timestamp", "string"),
    # --- geometry, so a crop is reproducible without re-registering -------
    ("crop_x0", "int32"),
    ("crop_y0", "int32"),
    ("crop_x1", "int32"),
    ("crop_y1", "int32"),
)

#: Provenance fields every table carries. Asserted by the test suite against the
#: work-unit contract wording in DESIGN.md §4.
REQUIRED_PROVENANCE: Tuple[str, ...] = (
    "model_id",
    "prompt_version",
    "image_sha256",
    "layout_version",
    "pipeline_version",
    "run_id",
    "run_timestamp",
)

PERSON_BASE_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("ed", "string"),
    ("roll", "string"),
    ("frame", "string"),
    ("side", "string"),
    ("line", "int16"),
    ("person_id", "string"),
    ("household_number", "string"),
    ("household_sequence", "int32"),
    ("household_key", "string"),
    ("household_number_source", "string"),
    ("household_marker", "bool"),
    ("occupied", "bool"),
    ("min_confidence", "float32"),
    ("mean_confidence", "float32"),
    ("tier2_cells", "int16"),
    ("tier2_stubbed_cells", "int16"),
)

HOUSEHOLD_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("ed", "string"),
    ("household_number", "string"),
    ("household_key", "string"),
    ("household_id", "string"),
    ("key_source", "string"),
    ("person_count", "int16"),
    ("frames", "list<string>"),
    ("lines", "list<int16>"),
    ("head_name", "string"),
    ("spans_pages", "bool"),
    ("min_confidence", "float32"),
)


def assert_unique(columns: Sequence[Tuple[str, str]], label: str) -> Tuple[Tuple[str, str], ...]:
    """Reject a schema with a duplicated column name.

    Assembled schemas splice a fixed base onto a set of aliases derived from
    ``layout.json`` column names, which makes an accidental collision easy: an
    alias equal to a base column silently produces two Parquet fields of the same
    name. That file *writes* fine and only fails at read time, deep inside
    pyarrow, with "Multiple matches for FieldRef". Failing loudly at schema
    construction is the difference between a one-line fix and a debugging session.
    """
    seen: Dict[str, int] = {}
    for name, _ in columns:
        seen[name] = seen.get(name, 0) + 1
    duplicates = sorted(name for name, count in seen.items() if count > 1)
    if duplicates:
        raise ValueError(
            f"{label} schema has duplicate column name(s): {', '.join(duplicates)}. "
            "Rename the offending alias (see pipeline.assemble.PERSON_FIELDS)."
        )
    return tuple(columns)


def person_columns() -> Tuple[Tuple[str, str], ...]:
    from .assemble import PERSON_FIELDS  # noqa: PLC0415 - avoid a circular import

    extra: List[Tuple[str, str]] = []
    for _, alias in PERSON_FIELDS:
        extra.append((alias, "string"))
        extra.append((f"{alias}_confidence", "float32"))
    columns = PERSON_BASE_COLUMNS + tuple(extra) + tuple(
        (name, "string") for name in REQUIRED_PROVENANCE if name not in dict(PERSON_BASE_COLUMNS)
    )
    return assert_unique(columns, "persons")


def household_columns() -> Tuple[Tuple[str, str], ...]:
    columns = HOUSEHOLD_COLUMNS + tuple(
        (name, "string") for name in REQUIRED_PROVENANCE if name not in dict(HOUSEHOLD_COLUMNS)
    )
    return assert_unique(columns, "households")


# --------------------------------------------------------------------------- #
# pyarrow bridge
# --------------------------------------------------------------------------- #


def _pyarrow():
    try:
        import pyarrow  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "writing Parquet needs pyarrow: pip install -r pipeline/requirements.txt"
        ) from exc
    return pyarrow


def _arrow_type(name: str):
    pa = _pyarrow()
    simple = {
        "string": pa.string,
        "bool": pa.bool_,
        "int8": pa.int8,
        "int16": pa.int16,
        "int32": pa.int32,
        "float32": pa.float32,
    }
    if name in simple:
        return simple[name]()
    if name == "list<string>":
        return pa.list_(pa.string())
    if name == "list<int16>":
        return pa.list_(pa.int16())
    raise ValueError(f"unmapped schema type {name!r}")


def arrow_schema(columns: Sequence[Tuple[str, str]], metadata: Optional[Dict[str, str]] = None):
    pa = _pyarrow()
    fields = [pa.field(name, _arrow_type(kind)) for name, kind in columns]
    meta = {"censusapi.schema": SCHEMA, "censusapi.pipeline_version": PIPELINE_VERSION}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    return pa.schema(fields, metadata=meta)


def write_table(
    rows: Sequence[Dict[str, object]],
    columns: Sequence[Tuple[str, str]],
    path: str,
    *,
    metadata: Optional[Dict[str, str]] = None,
    compression: str = "zstd",
) -> str:
    """Write ``rows`` to Parquet with an explicit schema.

    The schema is explicit rather than inferred so an all-null column keeps its
    declared type -- otherwise a page with no supplementary cells would produce a
    file that will not concatenate with its siblings.
    """
    pa = _pyarrow()
    import pyarrow.parquet as pq  # noqa: PLC0415

    schema = arrow_schema(columns, metadata)
    data = {name: [row.get(name) for row in rows] for name, _ in columns}
    table = pa.table(data, schema=schema)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pq.write_table(table, path, compression=compression)
    return path


def cell_row(
    cell,
    read,
    page,
    *,
    crop_box: Optional[Tuple[int, int, int, int]],
    layout_version: str,
    run_id: str,
    run_timestamp: str,
) -> Dict[str, object]:
    """Flatten one (cell, read) pair into a ``cells.parquet`` row."""
    box = crop_box or (None, None, None, None)
    stubbed = "stubbed" in (read.note or "")
    not_attempted = (read.method or "").startswith("not-attempted:column-skipped")
    return {
        "ed": page.ed,
        "state": page.state,
        "county": page.county,
        "roll": page.roll,
        "frame": page.frame,
        "side": page.side,
        "line": cell.line,
        "cell_id": cell.cell_id,
        "column_id": cell.column_id,
        "column_number": cell.column_number,
        "code_letter": cell.code_letter,
        "column_name": cell.column_name,
        "column_label": cell.column_label,
        "column_group": cell.column_group,
        "column_type": cell.column_type,
        "column_flags": ",".join(cell.flags),
        "supplementary": cell.supplementary,
        "strategy": cell.strategy,
        "transcribed": cell.readable,
        "text": read.text,
        "confidence": read.confidence,
        "alternates": list(read.alternates),
        "tier": read.tier,
        "method": read.method,
        "ink_fraction": read.ink_fraction,
        "note": read.note,
        "tier2_stubbed": stubbed,
        "tier2_not_attempted": not_attempted,
        "model_id": read.model_id,
        "prompt_version": read.prompt_version,
        "image_sha256": page.sha256,
        "layout_version": layout_version,
        "pipeline_version": PIPELINE_VERSION,
        "run_id": run_id,
        "run_timestamp": run_timestamp,
        "crop_x0": box[0],
        "crop_y0": box[1],
        "crop_x1": box[2],
        "crop_y1": box[3],
    }


def write_work_unit(
    out_dir: str,
    *,
    cell_rows: Sequence[Dict[str, object]],
    person_rows: Sequence[Dict[str, object]],
    household_rows: Sequence[Dict[str, object]],
    manifest: Dict[str, object],
) -> Dict[str, str]:
    """Write the three tables plus a JSON run manifest. Returns written paths."""
    os.makedirs(out_dir, exist_ok=True)
    written = {
        "cells": write_table(
            cell_rows, CELL_COLUMNS, os.path.join(out_dir, "cells.parquet"),
            metadata={"censusapi.table": "cells"},
        ),
        "persons": write_table(
            person_rows, person_columns(), os.path.join(out_dir, "persons.parquet"),
            metadata={"censusapi.table": "persons"},
        ),
        "households": write_table(
            household_rows, household_columns(), os.path.join(out_dir, "households.parquet"),
            metadata={"censusapi.table": "households"},
        ),
    }
    manifest_path = os.path.join(out_dir, "run.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    written["manifest"] = manifest_path
    return written


def read_table(path: str):
    """Read a Parquet file back (used by the tests and by grading)."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    return pq.read_table(path)
