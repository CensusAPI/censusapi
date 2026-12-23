"""Grading-harness tests: sources, metrics, calibration, and the FamilySearch stub."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from pipeline import grading as grading_mod

GROUND_TRUTH = os.path.join(grading_mod.GROUND_TRUTH_DIR, "il-53-51.json")


class HandVerifiedSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = grading_mod.HandVerifiedSource()

    def test_the_committed_answer_key_is_present_and_loads(self) -> None:
        self.assertTrue(self.source.available())
        data = self.source.load()
        self.assertEqual("censusapi/ground-truth/v1", data["schema"])
        self.assertEqual("53-51", data["ed"])

    def test_it_encodes_the_documented_household(self) -> None:
        """docs/phase0.md §6: frame 01077, household 48, lines 42-44."""
        household = self.source.load()["households"][0]
        self.assertEqual("48", household["household_number"])
        self.assertEqual("01077", household["frame"])
        self.assertEqual("m-t0627-00837", household["roll"])
        self.assertEqual("3B", household["sheet"])
        people = {p["line"]: p for p in household["people"]}
        self.assertEqual({42, 43, 44}, set(people))
        self.assertEqual("Zollinger, Lee W", people[42]["name"])
        self.assertEqual("57", people[42]["age"])
        self.assertEqual("Alice M", people[43]["name"])
        self.assertEqual("Gates, John", people[44]["name"])
        self.assertEqual("24", people[44]["age"])

    def test_expectations_address_cells_by_roll_frame_line_column(self) -> None:
        expectations = self.source.expectations()
        self.assertTrue(expectations)
        for expectation in expectations:
            self.assertEqual("m-t0627-00837", expectation.roll)
            self.assertEqual("01077", expectation.frame)
            self.assertIn(expectation.line, (42, 43, 44))
            self.assertIn(
                expectation.column_name,
                set(grading_mod.FIELD_TO_COLUMN.values()),
            )

    def test_surname_and_given_expectations_exist(self) -> None:
        kinds = {e.kind for e in self.source.expectations()}
        self.assertIn("surname", kinds)
        self.assertIn("given", kinds)

    def test_surname_is_only_expected_where_it_is_written_on_the_paper(self) -> None:
        """Line 43 reads "Alice M" -- the surname is inherited, not written.

        Expecting a transcription to produce "Zollinger" there would score a
        correct reading as an error.
        """
        surnames = {e.line for e in self.source.expectations() if e.kind == "surname"}
        givens = {e.line for e in self.source.expectations() if e.kind == "given"}
        self.assertEqual({42, 44}, surnames)
        self.assertEqual({42, 43, 44}, givens)

    def test_missing_file_raises(self) -> None:
        source = grading_mod.HandVerifiedSource(path="/nonexistent/gt.json")
        self.assertFalse(source.available())
        with self.assertRaises(grading_mod.GradingSourceUnavailable):
            source.expectations()


class FamilySearchSourceTests(unittest.TestCase):
    def test_unavailable_by_default_with_actionable_manual_steps(self) -> None:
        source = grading_mod.FamilySearchIndexSource()
        self.assertFalse(source.available())
        with self.assertRaises(grading_mod.GradingSourceUnavailable) as caught:
            source.expectations()
        message = str(caught.exception)
        self.assertIn("login-walled", message)
        self.assertIn("manual operator steps", message)
        for step in grading_mod.FamilySearchIndexSource.MANUAL_STEPS:
            self.assertIn(step, message)

    def test_makes_no_network_call(self) -> None:
        from unittest import mock

        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network!")):
            with self.assertRaises(grading_mod.GradingSourceUnavailable):
                grading_mod.FamilySearchIndexSource().expectations()

    def test_reads_an_extract_when_one_is_supplied(self) -> None:
        """Same code path as the hand-verified source, so swapping in the real
        index changes the report's coverage, not its shape."""
        source = grading_mod.FamilySearchIndexSource(path=GROUND_TRUTH)
        self.assertTrue(source.available())
        self.assertTrue(source.expectations())


class ResolveSourceTests(unittest.TestCase):
    def test_auto_falls_back_with_a_stated_reason(self) -> None:
        source, reason = grading_mod.resolve_source("auto", state="il", ed="53-51")
        self.assertIsInstance(source, grading_mod.HandVerifiedSource)
        self.assertIn("login-walled", reason)
        self.assertIn("docs/phase0.md", reason)

    def test_auto_prefers_a_supplied_extract(self) -> None:
        source, reason = grading_mod.resolve_source(
            "auto", state="il", ed="53-51", path=GROUND_TRUTH
        )
        self.assertIsInstance(source, grading_mod.FamilySearchIndexSource)
        self.assertEqual("", reason)

    def test_explicit_familysearch_without_an_extract_raises(self) -> None:
        with self.assertRaises(grading_mod.GradingSourceUnavailable):
            grading_mod.resolve_source("familysearch", state="il", ed="53-51")

    def test_unknown_choice_rejected(self) -> None:
        with self.assertRaises(ValueError):
            grading_mod.resolve_source("psychic", state="il", ed="53-51")


class NormalisationTests(unittest.TestCase):
    def test_lenient_about_case_and_punctuation(self) -> None:
        self.assertEqual("zollinger lee w", grading_mod.normalise("Zollinger, Lee W"))
        self.assertEqual("wd", grading_mod.normalise("Wd."))
        self.assertEqual("hired man", grading_mod.normalise("  Hired   man  "))

    def test_strict_about_letters(self) -> None:
        self.assertNotEqual(
            grading_mod.normalise("Zollinger"), grading_mod.normalise("Zallinger")
        )

    def test_none_and_empty(self) -> None:
        self.assertEqual("", grading_mod.normalise(None))
        self.assertEqual("", grading_mod.normalise("   "))

    def test_name_split_uses_the_comma_not_position(self) -> None:
        """The comma is what distinguishes a written surname from a continuation line.

        A positional split would read "Alice" (line 43, where the surname is
        inherited rather than written) as a surname and score a correct
        transcription as an error.
        """
        self.assertEqual(("Zollinger", "Lee W"), grading_mod.split_name("Zollinger, Lee W"))
        self.assertEqual(("Gates", "John"), grading_mod.split_name("Gates, John"))
        self.assertEqual((None, "Alice M"), grading_mod.split_name("Alice M"))
        self.assertEqual((None, None), grading_mod.split_name(None))
        self.assertEqual((None, None), grading_mod.split_name("   "))


def actuals(**overrides):
    """A perfect transcription of the ground-truth household, then overridden."""
    source = grading_mod.HandVerifiedSource()
    out: grading_mod.Actuals = {}
    for expectation in source.expectations():
        if expectation.kind != "cell":
            continue
        out[expectation.address] = (expectation.expected, 0.95, 2)
    for address, value in overrides.items():
        del address  # keys are supplied positionally below
    return out


class GradeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = grading_mod.HandVerifiedSource()

    def test_a_perfect_transcription_scores_100_percent(self) -> None:
        report = grading_mod.grade(self.source, actuals())
        self.assertEqual(report.graded, report.exact)
        self.assertEqual(1.0, report.exact_rate)
        self.assertEqual(1.0, report.near_rate)
        self.assertEqual(1.0, report.surname_exact)
        self.assertEqual(1.0, report.given_exact)

    def test_an_empty_transcription_scores_zero(self) -> None:
        report = grading_mod.grade(self.source, {})
        self.assertEqual(0, report.exact)
        self.assertEqual(0.0, report.exact_rate)
        self.assertFalse(any(g.found for g in report.grades))

    def test_one_character_error_counts_as_edit_distance_one(self) -> None:
        data = actuals()
        key = ("m-t0627-00837", "01077", 42, "name")
        data[key] = ("Zollinger, Lee X", 0.9, 2)
        report = grading_mod.grade(self.source, data)
        graded = next(
            g for g in report.grades
            if g.expectation.address == key and g.expectation.kind == "cell"
        )
        self.assertFalse(graded.exact)
        self.assertTrue(graded.near)
        self.assertEqual(1, graded.distance)

    def test_surname_is_graded_separately_from_given_name(self) -> None:
        data = actuals()
        data[("m-t0627-00837", "01077", 42, "name")] = ("Zollinger, Lee Q", 0.9, 2)
        report = grading_mod.grade(self.source, data)
        self.assertEqual(1.0, report.surname_exact, "surname was still correct")
        self.assertLess(report.given_exact, 1.0)

    def test_per_column_accuracy_is_reported(self) -> None:
        data = actuals()
        for line in (42, 43, 44):
            data[("m-t0627-00837", "01077", line, "sex")] = ("?", 0.1, 1)
        report = grading_mod.grade(self.source, data)
        by_column = {c.column_name: c for c in report.columns}
        self.assertEqual(0.0, by_column["sex"].exact_rate)
        self.assertEqual(1.0, by_column["age_at_last_birthday"].exact_rate)
        self.assertEqual(3, by_column["sex"].graded)

    def test_name_columns_are_not_double_counted_in_per_column_stats(self) -> None:
        report = grading_mod.grade(self.source, actuals())
        by_column = {c.column_name: c for c in report.columns}
        # 3 people, one name cell each -- surname/given expectations are separate
        self.assertEqual(3, by_column["name"].graded)

    def test_calibration_bins_track_confidence_against_correctness(self) -> None:
        data = actuals()
        # correct but reported at low confidence
        data[("m-t0627-00837", "01077", 42, "sex")] = ("M", 0.1, 1)
        # wrong but reported at high confidence
        data[("m-t0627-00837", "01077", 43, "sex")] = ("Q", 0.9, 1)
        report = grading_mod.grade(self.source, data)
        bins = {b.label: b for b in report.calibration}
        self.assertEqual(1, bins["0.0-0.2"].count)
        self.assertEqual(1, bins["0.0-0.2"].correct)
        high = bins["0.8-1.0"]
        self.assertGreater(high.count, 1)
        self.assertLess(high.accuracy, 1.0)

    def test_every_cell_lands_in_exactly_one_bin(self) -> None:
        report = grading_mod.grade(self.source, actuals())
        cells = sum(1 for g in report.grades if g.expectation.kind == "cell")
        self.assertEqual(cells, sum(b.count for b in report.calibration))

    def test_fallback_reason_is_carried_into_the_report(self) -> None:
        report = grading_mod.grade(self.source, actuals(), fallback_reason="because")
        self.assertEqual("because", report.fallback_reason)
        self.assertEqual("hand-verified", report.source_name)

    def test_report_is_serialisable(self) -> None:
        report = grading_mod.grade(self.source, actuals(), fallback_reason="r")
        payload = json.dumps(report.as_dict())
        self.assertIn("calibration", payload)
        self.assertIn("detail", payload)


class ActualsIndexTests(unittest.TestCase):
    def test_indexes_cell_rows_by_the_citation_key(self) -> None:
        rows = [{
            "roll": "m-t0627-00837", "frame": "01077", "line": 42,
            "column_name": "name", "text": "Zollinger", "confidence": 0.9, "tier": 2,
        }]
        index = grading_mod.actuals_from_cell_rows(rows)
        self.assertEqual(
            ("Zollinger", 0.9, 2), index[("m-t0627-00837", "01077", 42, "name")]
        )

    def test_handles_null_text_and_confidence(self) -> None:
        rows = [{
            "roll": "r", "frame": "f", "line": 1, "column_name": "name",
            "text": None, "confidence": None, "tier": None,
        }]
        index = grading_mod.actuals_from_cell_rows(rows)
        self.assertEqual((None, 0.0, 0), index[("r", "f", 1, "name")])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
