"""Work-unit contract tests: schema, provenance, and a real Parquet round trip.

The schema assertions run without pyarrow (the schema is plain Python data); the
round-trip test skips with a clear reason when pyarrow is absent.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest

from pipeline import PIPELINE_VERSION
from pipeline import assemble as assemble_mod
from pipeline import layout as layout_mod
from pipeline import parquet as parquet_mod
from pipeline import tier1 as tier1_mod

HAVE_PYARROW = importlib.util.find_spec("pyarrow") is not None


def page() -> assemble_mod.PageContext:
    return assemble_mod.PageContext(
        filename="m-t0627-00837-01077.jpg",
        roll="m-t0627-00837",
        frame="01077",
        side="B",
        sha256="d" * 64,
        ed="53-51",
        state="il",
        county="Livingston County",
    )


class SchemaTests(unittest.TestCase):
    def test_every_table_carries_the_work_unit_provenance(self) -> None:
        """DESIGN.md §4: "provenance (model id, prompt version, image hash, timestamp)"."""
        for label, columns in (
            ("cells", parquet_mod.CELL_COLUMNS),
            ("persons", parquet_mod.person_columns()),
            ("households", parquet_mod.household_columns()),
        ):
            names = {name for name, _ in columns}
            for required in parquet_mod.REQUIRED_PROVENANCE:
                self.assertIn(required, names, f"{label} is missing {required}")

    def test_cell_schema_covers_the_contract(self) -> None:
        names = {name for name, _ in parquet_mod.CELL_COLUMNS}
        # "per-cell text + confidence + candidate alternates"
        for required in ("text", "confidence", "alternates", "tier"):
            self.assertIn(required, names)
        # the (roll, frame, line) citation join key
        for required in ("roll", "frame", "line"):
            self.assertIn(required, names)
        # the stub flag, so a $0 run is distinguishable from a read
        self.assertIn("tier2_stubbed", names)

    def test_no_duplicate_column_names(self) -> None:
        for label, columns in (
            ("cells", parquet_mod.CELL_COLUMNS),
            ("persons", parquet_mod.person_columns()),
            ("households", parquet_mod.household_columns()),
        ):
            names = [name for name, _ in columns]
            self.assertEqual(len(names), len(set(names)), label)

    def test_duplicate_detection_fails_loudly(self) -> None:
        """A colliding alias must fail at schema construction, not at read time."""
        with self.assertRaises(ValueError) as caught:
            parquet_mod.assert_unique((("a", "string"), ("a", "string")), "test")
        self.assertIn("duplicate", str(caught.exception))
        self.assertIn("a", str(caught.exception))

    def test_schema_version_is_declared(self) -> None:
        self.assertEqual("censusapi/ed-transcription/v1", parquet_mod.SCHEMA)

    def test_alternates_are_a_list_type(self) -> None:
        types = dict(parquet_mod.CELL_COLUMNS)
        self.assertEqual("list<string>", types["alternates"])


class CellRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()
        cls.cells = layout_mod.enumerate_cells(cls.layout, "B")

    def row_for(self, cell, read):
        return parquet_mod.cell_row(
            cell, read, page(),
            crop_box=(10, 20, 30, 40),
            layout_version=self.layout["layout_version"],
            run_id="run123",
            run_timestamp="2026-07-30T00:00:00Z",
        )

    def test_row_has_exactly_the_schema_keys(self) -> None:
        cell = self.cells[0]
        row = self.row_for(cell, tier1_mod.skipped_read(cell))
        self.assertEqual({name for name, _ in parquet_mod.CELL_COLUMNS}, set(row))

    def test_office_use_cells_are_present_but_not_transcribed(self) -> None:
        """In the schema for completeness, never sent through Tier-1 or Tier-2."""
        target = next(c for c in self.cells if c.strategy == layout_mod.OFFICE_USE)
        row = self.row_for(target, tier1_mod.skipped_read(target))
        self.assertFalse(row["transcribed"])
        self.assertIsNone(row["text"])
        self.assertEqual("code", row["column_type"])
        self.assertIn("office_use", row["column_flags"])

    def test_provenance_is_populated(self) -> None:
        cell = next(c for c in self.cells if c.readable)
        read = tier1_mod.CellRead(
            cell.cell_id, "Zollinger", 0.9, 2, "tier2:m",
            alternates=("Zallinger",), ink_fraction=0.2,
            model_id="claude-sonnet-4-6", prompt_version="1940-cell-read/v1",
        )
        row = self.row_for(cell, read)
        self.assertEqual("d" * 64, row["image_sha256"])
        self.assertEqual(self.layout["layout_version"], row["layout_version"])
        self.assertEqual(PIPELINE_VERSION, row["pipeline_version"])
        self.assertEqual("run123", row["run_id"])
        self.assertEqual("2026-07-30T00:00:00Z", row["run_timestamp"])
        self.assertEqual("claude-sonnet-4-6", row["model_id"])
        self.assertEqual("1940-cell-read/v1", row["prompt_version"])
        self.assertEqual(["Zallinger"], row["alternates"])

    def test_stub_flag_is_derived_from_the_note(self) -> None:
        cell = next(c for c in self.cells if c.readable)
        stubbed = tier1_mod.CellRead(
            cell.cell_id, "guess", 0.3, 1, "m",
            note="would escalate to Tier-2; stubbed ($0), Tier-1 read stands",
        )
        self.assertTrue(self.row_for(cell, stubbed)["tier2_stubbed"])
        plain = tier1_mod.CellRead(cell.cell_id, "guess", 0.3, 1, "m")
        self.assertFalse(self.row_for(cell, plain)["tier2_stubbed"])

    def test_crop_geometry_is_recorded(self) -> None:
        cell = self.cells[0]
        row = self.row_for(cell, tier1_mod.skipped_read(cell))
        self.assertEqual((10, 20, 30, 40),
                         (row["crop_x0"], row["crop_y0"], row["crop_x1"], row["crop_y1"]))


@unittest.skipUnless(HAVE_PYARROW, "needs pyarrow: pip install -r pipeline/requirements.txt")
class RoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()

    def build(self):
        cells = layout_mod.enumerate_cells(self.layout, "B")[:80]
        ctx = page()
        rows = []
        for cell in cells:
            read = (
                tier1_mod.skipped_read(cell)
                if not cell.readable
                else tier1_mod.CellRead(
                    cell.cell_id, "value", 0.42, 1, "tesseract:strip",
                    alternates=("alt1", "alt2"), ink_fraction=0.2,
                )
            )
            rows.append(parquet_mod.cell_row(
                cell, read, ctx, crop_box=(1, 2, 3, 4),
                layout_version=self.layout["layout_version"],
                run_id="r", run_timestamp="2026-07-30T00:00:00Z",
            ))
        return rows

    def test_writes_and_reads_back(self) -> None:
        rows = self.build()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cells.parquet")
            parquet_mod.write_table(rows, parquet_mod.CELL_COLUMNS, path)
            table = parquet_mod.read_table(path)
            self.assertEqual(len(rows), table.num_rows)
            self.assertEqual([name for name, _ in parquet_mod.CELL_COLUMNS], table.schema.names)
            data = table.to_pydict()
            self.assertEqual(["alt1", "alt2"], next(a for a in data["alternates"] if a))

    def test_schema_metadata_records_the_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cells.parquet")
            parquet_mod.write_table(self.build(), parquet_mod.CELL_COLUMNS, path)
            metadata = parquet_mod.read_table(path).schema.metadata or {}
            self.assertEqual(parquet_mod.SCHEMA.encode(), metadata.get(b"censusapi.schema"))
            self.assertEqual(PIPELINE_VERSION.encode(),
                             metadata.get(b"censusapi.pipeline_version"))

    def test_all_null_column_keeps_its_declared_type(self) -> None:
        """An explicit schema is why a page with no supplementary cells still
        produces a file that concatenates with its siblings."""
        import pyarrow as pa

        rows = [{name: None for name, _ in parquet_mod.CELL_COLUMNS}]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cells.parquet")
            parquet_mod.write_table(rows, parquet_mod.CELL_COLUMNS, path)
            schema = parquet_mod.read_table(path).schema
            self.assertEqual(pa.string(), schema.field("text").type)
            self.assertEqual(pa.float32(), schema.field("confidence").type)
            self.assertEqual(pa.list_(pa.string()), schema.field("alternates").type)

    def test_write_work_unit_emits_all_three_tables_plus_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "unit")
            written = parquet_mod.write_work_unit(
                out,
                cell_rows=self.build(),
                person_rows=[],
                household_rows=[],
                manifest={"run_id": "r", "schema": parquet_mod.SCHEMA},
            )
            for key in ("cells", "persons", "households", "manifest"):
                self.assertTrue(os.path.exists(written[key]), key)
            with open(written["manifest"], "r", encoding="utf-8") as handle:
                self.assertEqual("r", json.load(handle)["run_id"])
            # empty tables still carry the full schema
            self.assertEqual(
                [name for name, _ in parquet_mod.person_columns()],
                parquet_mod.read_table(written["persons"]).schema.names,
            )

    def test_person_and_household_rows_round_trip(self) -> None:
        person = {name: None for name, _ in parquet_mod.person_columns()}
        person.update({"ed": "53-51", "line": 42, "household_number": "48", "occupied": True,
                       "household_sequence": 56, "household_key": "48"})
        household = {name: None for name, _ in parquet_mod.household_columns()}
        household.update({"ed": "53-51", "household_number": "48", "household_key": "48",
                          "person_count": 3, "frames": ["01077"], "lines": [42, 43, 44],
                          "spans_pages": False})
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "unit")
            written = parquet_mod.write_work_unit(
                out, cell_rows=[], person_rows=[person], household_rows=[household],
                manifest={},
            )
            persons = parquet_mod.read_table(written["persons"]).to_pydict()
            self.assertEqual([42], persons["line"])
            households = parquet_mod.read_table(written["households"]).to_pydict()
            self.assertEqual([[42, 43, 44]], households["lines"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
