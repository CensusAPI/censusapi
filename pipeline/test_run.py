"""End-to-end tests: manifest handling, report rendering, and idempotency.

The idempotency test is the one the acceptance criteria name explicitly: a second
run on unchanged input must perform **zero** re-crops and zero re-reads. It runs
against a real ED 53-51 frame and skips with a clear reason when the imagery or
the optional dependencies are absent.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

from pipeline import cost as cost_mod
from pipeline import report as report_mod
from pipeline import run as run_mod

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(REPO_ROOT, "data", "manifests", "il-53-51.json")
IMAGE_DIR = os.path.join(REPO_ROOT, "data", "raw", "1940", "il", "livingston-county", "53-51")
FRAME = "01077"
IMAGE = os.path.join(IMAGE_DIR, f"m-t0627-00837-{FRAME}.jpg")


def _have(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAVE_DEPS = _have("PIL") and _have("numpy") and _have("pyarrow")
DEP_REASON = "needs Pillow, numpy and pyarrow: pip install -r pipeline/requirements.txt"
IMAGE_REASON = "ED 53-51 imagery not present; run scripts/fetch_1940_ed.py"


class ManifestTests(unittest.TestCase):
    def test_loads_the_committed_manifest(self) -> None:
        manifest = run_mod.load_manifest(MANIFEST)
        self.assertEqual("53-51", manifest["ed"])
        self.assertEqual("il", manifest["state"])

    def test_rejects_an_unexpected_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"schema": "wrong/v9"}, handle)
            with self.assertRaises(SystemExit) as caught:
                run_mod.load_manifest(path)
            self.assertIn("fetch_1940_ed.py", str(caught.exception))

    def test_schedule_images_excludes_the_ed_description_sheet(self) -> None:
        manifest = run_mod.load_manifest(MANIFEST)
        images = run_mod.schedule_images(manifest)
        self.assertEqual(18, len(images))
        self.assertTrue(all(i["kind"] == "schedule" for i in images))
        kinds = {i["kind"] for i in manifest["images"]}
        self.assertIn("ed-description", kinds, "manifest should still contain the description")

    def test_frame_filter(self) -> None:
        manifest = run_mod.load_manifest(MANIFEST)
        selected = run_mod.schedule_images(manifest, [FRAME])
        self.assertEqual(1, len(selected))
        self.assertIn(FRAME, selected[0]["filename"])

    def test_roll_and_frame_parsing(self) -> None:
        self.assertEqual("01077", run_mod._frame_of("m-t0627-00837-01077.jpg"))
        self.assertEqual("m-t0627-00837", run_mod._roll_of("m-t0627-00837-01077.jpg"))

    def test_image_hashes_come_from_the_manifest(self) -> None:
        """Provenance is bound to the bytes the manifest promises, not re-hashed."""
        manifest = run_mod.load_manifest(MANIFEST)
        for image in manifest["images"]:
            self.assertRegex(image["sha256"], r"^[0-9a-f]{64}$")


class ParserTests(unittest.TestCase):
    def test_defaults_are_cost_safe(self) -> None:
        args = run_mod.build_parser().parse_args([])
        self.assertEqual("auto", args.tier2)
        self.assertEqual("auto", args.grading_source)
        self.assertFalse(args.no_write)

    def test_tier2_choices_include_the_stub(self) -> None:
        args = run_mod.build_parser().parse_args(["--tier2", "stub"])
        self.assertEqual("stub", args.tier2)

    def test_rejects_an_unknown_tier2_backend(self) -> None:
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_mod.build_parser().parse_args(["--tier2", "psychic"])

    def test_tier1_engine_choices(self) -> None:
        """--tier1 threads a name straight to ocr.default_engine(); 'auto' means None."""
        import contextlib
        import io

        self.assertEqual("auto", run_mod.build_parser().parse_args([]).tier1)
        for engine in ("tesseract", "trocr", "null"):
            args = run_mod.build_parser().parse_args(["--tier1", engine])
            self.assertEqual(engine, args.tier1)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_mod.build_parser().parse_args(["--tier1", "handwriting"])

    def test_tier1_trocr_is_a_valid_engine_name(self) -> None:
        """The parsed value *is* the `force` argument -- there is no other plumbing.

        run() calls ocr.default_engine(args.tier1) directly, and main() rewrites
        only "auto" to None, so the contract to check is that the string argparse
        accepts is one default_engine() understands -- and that asking for trocr
        without its optional dependencies is a clear error rather than a silent
        fall back to another engine's numbers.
        """
        from pipeline import ocr as ocr_mod

        args = run_mod.build_parser().parse_args(["--tier1", "trocr"])
        with mock.patch.object(ocr_mod, "_module_present", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "requirements-trocr.txt"):
                ocr_mod.default_engine(args.tier1)

    def test_side_is_an_optional_escape_hatch(self) -> None:
        import contextlib
        import io

        self.assertIsNone(run_mod.build_parser().parse_args([]).side)
        self.assertEqual("B", run_mod.build_parser().parse_args(["--side", "B"]).side)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_mod.build_parser().parse_args(["--side", "C"])

    def test_tier2_reply_format_defaults_to_json_and_stays_reproducible(self) -> None:
        from pipeline import tier2 as tier2_mod

        args = run_mod.build_parser().parse_args([])
        self.assertEqual(tier2_mod.REPLY_FORMAT_JSON, args.tier2_reply_format)

    def test_tier2_reply_format_accepts_lines(self) -> None:
        from pipeline import tier2 as tier2_mod

        args = run_mod.build_parser().parse_args(["--tier2-reply-format", "lines"])
        self.assertEqual(tier2_mod.REPLY_FORMAT_LINES, args.tier2_reply_format)

    def test_tier2_reply_format_rejects_unknown_values(self) -> None:
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_mod.build_parser().parse_args(["--tier2-reply-format", "xml"])

    def test_tier2_columns_defaults_to_all(self) -> None:
        from pipeline import layout as layout_mod

        args = run_mod.build_parser().parse_args([])
        self.assertEqual(layout_mod.ALL_COLUMNS, args.tier2_columns)
        self.assertIsNone(layout_mod.parse_column_selection(args.tier2_columns))

    def test_tier2_columns_accepts_the_index_preset(self) -> None:
        from pipeline import layout as layout_mod

        args = run_mod.build_parser().parse_args(["--tier2-columns", "index"])
        self.assertEqual(layout_mod.INDEX_COLUMNS, layout_mod.parse_column_selection(args.tier2_columns))


class _FakeLedgerResult:
    """Minimal stand-in for RunResult, so report rendering is testable alone."""

    def __init__(self, stubbed: bool = True) -> None:
        self.run_id = "run123"
        self.timestamp = "2026-07-30T00:00:00Z"
        self.ed = "53-51"
        self.state = "il"
        self.layout_version = "1.0.0"
        self.tier1_engine = "tesseract"
        self.tier1_engine_version = "tesseract 5.5.3"
        self.tier2_backend = "stub" if stubbed else "api"
        self.tier2_description = "stub (no network calls, $0)" if stubbed else "live API"
        self.tier2_stubbed = stubbed
        self.seconds = 141.0
        self.written = {"cells": os.path.join(REPO_ROOT, "data", "derived", "cells.parquet")}
        self.ledger = cost_mod.CostLedger()
        for index in range(18):
            page = self.ledger.page(f"page{index:02d}")
            page.stubbed = stubbed
            page.tier1_ocr_calls = 50
            page.tier2_would_escalate = 1000 if stubbed else 0
            page.tier2_cells = 0 if stubbed else 1000
            page.tier2_crop_pixels = 1000 * 16000
            page.usd = 0.0 if stubbed else 0.08
        from pipeline import cache as cache_mod

        self.cache_stats = cache_mod.CacheStats(reused=0, new=31608)
        self.pages = [object()] * 18
        self.ok_pages = self.pages
        self.failed_pages = []
        self.grade = None

    def tier_histogram(self):
        return {
            "not_transcribed": 6552,
            "tier1_settled": 6827,
            "tier1_unsettled": 18229,
            "tier2": 0,
        }

    def household_summary(self):
        return {
            "count": 185, "occupied_lines": 655,
            "by_key_source": {"read": 2, "boundary-inferred": 183},
            "spanning_pages": 10, "mean_size": 3.54, "max_size": 18,
        }


class ReportTests(unittest.TestCase):
    def test_renders_a_stub_run_with_a_clear_zero_dollar_marker(self) -> None:
        text = report_mod.render(_FakeLedgerResult(stubbed=True), {"county": "Livingston County"})
        self.assertIn(report_mod.BEGIN, text)
        self.assertIn(report_mod.END, text)
        self.assertIn("Tier-2 was stubbed: $0 spent", text)
        self.assertIn("$0.0000", text)
        self.assertIn("18000", text)  # cells that would escalate

    def test_renders_a_live_run_without_the_stub_marker(self) -> None:
        text = report_mod.render(_FakeLedgerResult(stubbed=False), {"county": "Livingston County"})
        self.assertNotIn("Tier-2 was stubbed", text)

    def test_includes_every_required_section(self) -> None:
        text = report_mod.render(_FakeLedgerResult(), {"county": "Livingston County"})
        for heading in (
            "What ran", "landed on the ladder", "Rows and households", "Cost",
            "Accuracy", "Idempotency", "Findings",
        ):
            self.assertIn(heading, text, heading)

    def test_includes_the_design_scale_extrapolation(self) -> None:
        text = report_mod.render(_FakeLedgerResult(), {"county": "Livingston County"})
        for name, _ in cost_mod.SCALE_TARGETS:
            self.assertIn(name, text)

    def test_write_section_replaces_rather_than_appends(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "phase0.md")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("# Doc\n\nSome existing prose.\n")
            first = report_mod.render(_FakeLedgerResult(), {"county": "X"})
            report_mod.write_section(path, first)
            report_mod.write_section(path, first)
            with open(path, "r", encoding="utf-8") as handle:
                body = handle.read()
            self.assertEqual(1, body.count(report_mod.BEGIN))
            self.assertEqual(1, body.count(report_mod.END))
            self.assertIn("Some existing prose.", body)

    def test_idempotency_section_reads_differently_for_a_cold_run_and_a_re_run(self) -> None:
        from pipeline import cache as cache_mod

        cold = _FakeLedgerResult()
        cold.cache_stats = cache_mod.CacheStats(reused=0, new=31608)
        text = report_mod.render(cold, {"county": "X"})
        self.assertIn("cold run", text)
        self.assertNotIn("idempotency measurement itself", text)

        rerun = _FakeLedgerResult()
        rerun.cache_stats = cache_mod.CacheStats(reused=13379, new=0, reprocessed=18229)
        text = report_mod.render(rerun, {"county": "X"})
        self.assertIn("idempotency measurement itself", text)
        self.assertIn("13379", text)

    def test_write_section_creates_the_file_when_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "new.md")
            report_mod.write_section(path, report_mod.render(_FakeLedgerResult(), {}))
            self.assertTrue(os.path.exists(path))


@unittest.skipUnless(HAVE_DEPS, DEP_REASON)
@unittest.skipUnless(os.path.exists(IMAGE), IMAGE_REASON)
class IdempotencyEndToEndTests(unittest.TestCase):
    """The acceptance criterion: a second run re-processes zero settled cells."""

    def run_once(self, out_dir: str, extra=()):
        argv = [
            "--manifest", MANIFEST,
            "--frames", FRAME,
            "--out", out_dir,
            "--tier2", "stub",
            # Deterministic and fast (0.2s/page), and independent of whether a
            # tesseract binary happens to be installed: with no Tier-1 engine the
            # ink gate still runs, so occupancy, household boundaries, escalation
            # and the cache all behave exactly as in a full run.
            "--tier1", "null",
            # ...but with no engine the printed line-number margins cannot be read,
            # so the sheet side has to be supplied. Frame 01077 is sheet 3B
            # (docs/phase0.md §1), i.e. side B / lines 41-80.
            "--side", "B",
            "--run-id", "testrun",
            *extra,
        ]
        args = run_mod.build_parser().parse_args(argv)
        if args.tier1 == "auto":
            args.tier1 = None
        with mock.patch("builtins.print"):
            return run_mod.run(args)

    def test_second_run_touches_only_unsettled_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = self.run_once(tmp)
            self.assertEqual([], first.failed_pages)
            self.assertGreater(first.cache_stats.new, 1000)
            self.assertEqual(0, first.cache_stats.reused)
            first_touched = first.cache_stats.touched
            first_crops = sum(p.crops for p in first.ok_pages)
            self.assertGreater(first_crops, 0)

            second = self.run_once(tmp)
            self.assertEqual([], second.failed_pages)
            self.assertEqual(0, second.cache_stats.new, "nothing should be new")
            self.assertGreater(second.cache_stats.reused, 0)
            # Settled cells are never re-cropped or re-read.
            self.assertLess(second.cache_stats.touched, first_touched)
            self.assertLess(sum(p.crops for p in second.ok_pages), first_crops)
            self.assertEqual(
                second.cache_stats.reused + second.cache_stats.touched,
                first_touched,
                "every cell must be accounted for as reused or touched",
            )

    def test_settled_cells_are_reused_verbatim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = self.run_once(tmp)
            second = self.run_once(tmp)
            page_a = first.ok_pages[0]
            page_b = second.ok_pages[0]
            settled = [
                cell_id for cell_id, read in page_a.reads.items()
                if read.settled
            ]
            self.assertGreater(len(settled), 100)
            for cell_id in settled:
                self.assertEqual(
                    page_a.reads[cell_id].as_dict(),
                    page_b.reads[cell_id].as_dict(),
                    cell_id,
                )

    def test_a_settled_run_makes_no_ocr_calls_at_all(self) -> None:
        """Zero OCR calls once everything that can settle has settled."""
        with tempfile.TemporaryDirectory() as tmp:
            self.run_once(tmp, extra=["--threshold", "0.0"])
            second = self.run_once(tmp, extra=["--threshold", "0.0"])
            self.assertEqual(0, sum(p.ocr_calls for p in second.ok_pages))
            self.assertEqual(0, sum(p.crops for p in second.ok_pages))
            self.assertEqual(0, second.cache_stats.touched)

    def test_a_changed_threshold_reopens_previously_settled_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.run_once(tmp, extra=["--threshold", "0.0"])
            stricter = self.run_once(tmp, extra=["--threshold", "0.99"])
            self.assertGreater(stricter.cache_stats.reprocessed, 0)

    def test_stub_run_spends_nothing_but_records_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_once(tmp)
            self.assertEqual(0.0, result.ledger.total_usd)
            self.assertTrue(result.ledger.stubbed)
            self.assertGreater(result.ledger.would_escalate, 0)
            self.assertGreater(result.ledger.crop_pixels, 0)

    def test_writes_a_complete_work_unit_and_grades_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_once(tmp)
            for key in ("cells", "persons", "households", "manifest"):
                self.assertTrue(os.path.exists(result.written[key]), key)
            self.assertIsNotNone(result.grade)
            self.assertGreater(result.grade.graded, 0)
            self.assertEqual("hand-verified", result.grade.source_name)
            with open(result.written["manifest"], "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual("testrun", manifest["run_id"])
            self.assertTrue(manifest["tier2"]["stubbed"])
            self.assertIn("grade", manifest)

    def test_an_ed_without_ground_truth_is_written_ungraded(self) -> None:
        with mock.patch.object(run_mod.grading_mod.HandVerifiedSource, "available", return_value=False):
            with tempfile.TemporaryDirectory() as tmp:
                result = self.run_once(tmp)
        self.assertIsNone(result.grade)
        self.assertTrue(result.written)

    def test_ground_truth_household_is_present_in_the_output(self) -> None:
        """Frame 01077 lines 42-44 must appear as one 3-person household."""
        from pipeline import parquet as parquet_mod

        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_once(tmp)
            households = parquet_mod.read_table(result.written["households"]).to_pydict()
            matching = [
                (key, lines, count)
                for key, frames, lines, count in zip(
                    households["household_key"], households["frames"],
                    households["lines"], households["person_count"],
                )
                if frames == ["01077"] and 42 in lines
            ]
            self.assertEqual(1, len(matching), f"expected one household on line 42: {matching}")
            _, lines, count = matching[0]
            self.assertEqual([42, 43, 44], sorted(lines))
            self.assertEqual(3, count)

    def test_office_use_cells_are_in_the_parquet_but_never_read(self) -> None:
        from pipeline import parquet as parquet_mod

        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_once(tmp)
            cells = parquet_mod.read_table(result.written["cells"]).to_pydict()
            office = [
                (text, method)
                for strategy, text, method in zip(
                    cells["strategy"], cells["text"], cells["method"]
                )
                if strategy == "office_use"
            ]
            self.assertGreater(len(office), 100)
            for text, method in office:
                self.assertIsNone(text)
                self.assertEqual("not-transcribed:office_use", method)

    def test_column_selective_escalation_marks_skipped_columns_not_attempted(self) -> None:
        """Issue #93: a column outside the selection is *not attempted*, never absent."""
        from pipeline import parquet as parquet_mod

        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_once(tmp, extra=["--tier2-columns", "index"])
            cells = parquet_mod.read_table(result.written["cells"]).to_pydict()
            rows = list(zip(
                cells["column_name"], cells["method"], cells["tier2_not_attempted"],
                cells["text"], cells["transcribed"],
            ))

            # A column outside the index set: any cell Tier-1 could not settle
            # is skipped, recorded distinctly as not-attempted -- and it still
            # keeps its Tier-1 reading, it is not blanked out.
            occupation_skipped = [
                r for r in rows if r[0] == "occupation" and r[1] == "not-attempted:column-skipped"
            ]
            self.assertTrue(occupation_skipped, "expected at least one skipped occupation cell")
            for column_name, method, not_attempted, text, transcribed in occupation_skipped:
                self.assertTrue(not_attempted)
                self.assertTrue(transcribed)

            # A column inside the index set must never be recorded as skipped.
            name_skipped = [r for r in rows if r[0] == "name" and r[1] == "not-attempted:column-skipped"]
            self.assertEqual([], name_skipped)
            name_not_attempted_flags = [r[2] for r in rows if r[0] == "name"]
            self.assertTrue(name_not_attempted_flags)
            self.assertFalse(any(name_not_attempted_flags))

    def test_column_selective_escalation_does_not_disturb_the_anchor_household(self) -> None:
        """The graded columns (§7.5) are all inside the default index set."""
        from pipeline import parquet as parquet_mod

        with tempfile.TemporaryDirectory() as tmp:
            households = parquet_mod.read_table(
                self.run_once(tmp, extra=["--tier2-columns", "index"]).written["households"]
            ).to_pydict()
            matching = [
                lines for frames, lines in zip(households["frames"], households["lines"])
                if frames == ["01077"] and 42 in lines
            ]
            self.assertEqual(1, len(matching))
            self.assertEqual([42, 43, 44], sorted(matching[0]))

    def test_supplementary_cells_only_on_the_sampled_lines(self) -> None:
        from pipeline import parquet as parquet_mod

        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_once(tmp)
            cells = parquet_mod.read_table(result.written["cells"]).to_pydict()
            lines = {
                line for supplementary, line in zip(cells["supplementary"], cells["line"])
                if supplementary
            }
            self.assertEqual({55, 68}, lines, "frame 01077 is side B: lines 55 and 68")

    def test_missing_image_is_reported_not_crashed(self) -> None:
        manifest = run_mod.load_manifest(MANIFEST)
        with tempfile.TemporaryDirectory() as tmp:
            fake = os.path.join(tmp, "manifest.json")
            manifest["local_root"] = "data/raw/nonexistent"
            with open(fake, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle)
            args = run_mod.build_parser().parse_args([
                "--manifest", fake, "--frames", FRAME, "--out", tmp,
                "--tier2", "stub", "--tier1", "null", "--no-write",
            ])
            args.tier1 = None
            with mock.patch("builtins.print"):
                result = run_mod.run(args)
            self.assertEqual(1, len(result.failed_pages))
            self.assertIn("fetch_1940_ed.py", result.failed_pages[0].error)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
