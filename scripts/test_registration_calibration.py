#!/usr/bin/env python3
"""Offline unit tests for scripts/registration_calibration.py.

Stdlib ``unittest`` only for everything that does not need imagery. The point
of the split is that the harness's *judgement* — which frames count as T627,
which side each frame should be, what counts as a margin-OCR misread rather
than a geometry error, and how the residual statistic is computed — is testable
without the 56 MB of gitignored microfilm the measurement itself needs.

    python3 scripts/test_registration_calibration.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import registration_calibration as mod  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD_PATH = os.path.join(REPO_ROOT, "eval", "registration", "t627-registration.json")

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_NUMPY = False


class FrameIdentityTests(unittest.TestCase):
    """T627 is the 1940 population-schedule film. Nothing else belongs in the sample."""

    def test_t627_recognised(self) -> None:
        self.assertTrue(mod.is_t627("m-t0627-00837-01077.jpg"))
        self.assertTrue(mod.is_t627("data/raw/1940/il/x/m-t0627-00837-01072.jpg"))

    def test_ed_description_film_excluded(self) -> None:
        # T1224 is the ED-description film that travels in the same manifest and
        # is not a population schedule -- registering it would be meaningless.
        self.assertFalse(mod.is_t627("m-t1224-00096-01839.jpg"))
        self.assertFalse(mod.is_t627("m-t0626-00001-00001.jpg"))

    def test_frame_number(self) -> None:
        self.assertEqual(1077, mod.frame_number("m-t0627-00837-01077.jpg"))
        self.assertEqual(1839, mod.frame_number("m-t1224-00096-01839.jpg"))
        self.assertIsNone(mod.frame_number("not-a-frame.jpg"))


class ExpectedSideTests(unittest.TestCase):
    """Side alternates with the frame number, anchored on the calibration frame."""

    FRAMES = tuple(f"m-t0627-00837-0{n}.jpg" for n in range(1072, 1090))

    def test_alternates_from_the_anchor(self) -> None:
        sides = mod.expected_sides(self.FRAMES, "m-t0627-00837-01077.jpg", "B")
        # layout.json's calibration frame 01077 is sheet 3B; test_registration.py
        # independently asserts 01078 is the next sheet's side A.
        self.assertEqual("B", sides["m-t0627-00837-01077.jpg"])
        self.assertEqual("A", sides["m-t0627-00837-01078.jpg"])
        self.assertEqual("A", sides["m-t0627-00837-01072.jpg"])
        self.assertEqual("B", sides["m-t0627-00837-01089.jpg"])
        self.assertEqual(len(self.FRAMES), len(sides))

    def test_matches_the_committed_layout_anchor(self) -> None:
        """The anchor is read from layout.json, so a template edit must not silently
        flip every expectation in the report."""
        with open(os.path.join(REPO_ROOT, "templates", "1940", "layout.json"),
                  "r", encoding="utf-8") as handle:
            reference = json.load(handle)["calibration"]["reference_image"]
        self.assertEqual("m-t0627-00837-01077.jpg", reference["filename"])
        self.assertEqual("B", reference["side"])

    def test_unusable_anchor_yields_no_expectations(self) -> None:
        self.assertEqual({}, mod.expected_sides(self.FRAMES, "junk.jpg", "B"))
        self.assertEqual({}, mod.expected_sides(self.FRAMES, "m-t0627-00837-01077.jpg", "?"))


class SummariseTests(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(0, mod.summarise([])["n"])
        self.assertIsNone(mod.summarise([])["median_abs_px"])

    def test_uses_magnitudes_but_keeps_the_sign_of_the_mean(self) -> None:
        stats = mod.summarise([-4.0, -4.0, -4.0, -4.0])
        self.assertEqual(4.0, stats["median_abs_px"])
        self.assertEqual(4.0, stats["max_abs_px"])
        # A systematic offset must stay visible as a signed number: it is a
        # different finding from four independent 4px errors.
        self.assertEqual(-4.0, stats["mean_signed_px"])

    def test_percentile_and_max(self) -> None:
        stats = mod.summarise([1.0, -2.0, 3.0, -4.0, 100.0])
        self.assertEqual(3.0, stats["median_abs_px"])
        self.assertEqual(100.0, stats["max_abs_px"])


class LineResidualDecompositionTests(unittest.TestCase):
    """Misreads, film skew and fit noise are three different things.

    Folding them together would report the sum as one "error" and make the
    artifact uninterpretable, so the decomposition is the load-bearing logic in
    this harness and gets tested against synthetic inputs where the true answer
    is known by construction.
    """

    PITCH = 76.0
    SEPARATION = 6255.0

    def observations(self, left=(), right=()):
        out = []
        for value in left:
            out.append({"line": len(out) + 1, "margin": "left", "delta_px": value, "confidence": 0.9})
        for value in right:
            out.append({"line": len(out) + 1, "margin": "right", "delta_px": value, "confidence": 0.9})
        return out

    def test_systematic_offset_is_removed_not_reported_as_error(self) -> None:
        node = mod.decompose_line_residuals(
            self.observations(left=(6.0, 6.5, 5.5, 6.0, 7.0)), self.PITCH, self.SEPARATION)
        self.assertEqual(6.0, node["margins"]["left"]["offset_px"])
        self.assertEqual(5, node["used"])
        self.assertEqual(0, node["misreads"])
        self.assertLessEqual(node["spread"]["max_abs_px"], 1.0)

    def test_gross_ocr_misread_is_counted_separately(self) -> None:
        node = mod.decompose_line_residuals(
            self.observations(left=(6.0, 6.5, 5.5, 6.0, 6.2, 2662.5)), self.PITCH, self.SEPARATION)
        self.assertEqual(1, node["misreads"])
        self.assertEqual(5, node["used"])
        # The 2662px read must not leak into the geometry statistic.
        self.assertLess(node["spread"]["max_abs_px"], 1.0)

    def test_skew_is_recovered_from_the_margin_difference(self) -> None:
        """A pure rotation puts a constant, opposite-signed offset on each margin.
        The harness must report it as an angle, not as 30px of 'error'."""
        rise = 32.0
        node = mod.decompose_line_residuals(
            self.observations(left=(0.0,) * 6, right=(rise,) * 6), self.PITCH, self.SEPARATION)
        import math

        self.assertAlmostEqual(
            round(math.degrees(math.atan2(rise, self.SEPARATION)), 4),
            node["implied_skew_deg"], places=4)
        # ...and the skew must not inflate the fit-quality number.
        self.assertEqual(0.0, node["spread"]["max_abs_px"])

    def test_thin_margin_is_excluded_rather_than_believed(self) -> None:
        node = mod.decompose_line_residuals(
            self.observations(left=(1.0,) * 8, right=(20.0,)), self.PITCH, self.SEPARATION)
        self.assertNotIn("right", node["margins"])
        self.assertEqual(1, node["thin_margin_reads"])
        self.assertEqual(8, node["used"])
        self.assertIsNone(node["implied_skew_deg"])

    def test_a_genuine_one_row_phase_error_is_NOT_hidden(self) -> None:
        """Removing a per-margin offset must not conceal the failure the whole
        measurement exists to detect: if the grid is a row off, every read moves
        together and the spread stays small. So the offset's own magnitude is
        reported -- and that is what the report's 'no page is a row out' rests on."""
        node = mod.decompose_line_residuals(
            self.observations(left=(6.0 + self.PITCH,) * 6), self.PITCH, self.SEPARATION)
        self.assertEqual(0, node["misreads"])
        self.assertAlmostEqual(1.08, node["worst_margin_offset_rows"], places=2)
        self.assertGreater(node["worst_margin_offset_rows"], 1.0)

    def test_threshold_is_looser_than_the_pipelines_own(self) -> None:
        from pipeline import registration as reg_mod

        self.assertGreater(mod.LINE_OUTLIER_ROWS, reg_mod.LINE_INLIER_TOL)

    def test_empty_and_degenerate(self) -> None:
        self.assertEqual(0, mod.decompose_line_residuals([], self.PITCH, self.SEPARATION)["used"])
        self.assertEqual(
            0, mod.decompose_line_residuals(self.observations(left=(1.0,)), 0.0, None)["used"])


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class RuleResidualTests(unittest.TestCase):
    """The residual measurement itself, against a synthetic ink profile."""

    def profile(self, positions, n=200, width=2):
        import numpy as np

        prof = np.zeros(n, dtype=float)
        for pos in positions:
            lo, hi = int(pos) - width, int(pos) + width + 1
            prof[max(0, lo):min(n, hi)] = 1.0
        return prof

    def test_perfect_fit_is_zero(self) -> None:
        ink = [40, 80, 120, 160]
        prof = self.profile(ink)
        # fracs chosen so frac*size*scale/down + shift/down lands exactly on ink
        fracs = [p / 200.0 for p in ink]
        res = mod.rule_residuals(prof, fracs, 200, 200, 1.0, 0.0, 1)
        self.assertEqual(4, len([r for r in res if r is not None]))
        for value in res:
            self.assertAlmostEqual(0.0, value, places=6)

    def test_detects_a_known_offset_and_scales_to_full_resolution(self) -> None:
        # size=800 at down=4 means the 200-long profile is the working image, so
        # the fitted rules land on 40/80/120/160 and the ink sits 3 small px later.
        prof = self.profile([43, 83, 123, 163])
        fracs = [p / 200.0 for p in (40, 80, 120, 160)]
        res = mod.rule_residuals(prof, fracs, 200, 800, 1.0, 0.0, 4)
        self.assertEqual(4, len([r for r in res if r is not None]))
        for value in res:
            self.assertAlmostEqual(3.0 * 4, value, places=6)  # 3 small px x down=4

    def test_missing_rule_reports_none_rather_than_a_fake_zero(self) -> None:
        prof = self.profile([40, 120, 160])  # the 80 rule is absent (film damage)
        fracs = [p / 200.0 for p in (40, 80, 120, 160)]
        res = mod.rule_residuals(prof, fracs, 200, 200, 1.0, 0.0, 1)
        self.assertIsNone(res[1])
        self.assertEqual(3, len([r for r in res if r is not None]))

    def test_window_never_reaches_a_neighbouring_rule(self) -> None:
        """Closely-spaced rules (the supplementary block) must not be matched to
        each other's ink, which would report a tiny residual for a gross mis-fit."""
        prof = self.profile([100, 104], width=0)
        fracs = [100 / 200.0, 104 / 200.0]
        res = mod.rule_residuals(prof, fracs, 200, 200, 1.0, 0.0, 1)
        for value in res:
            self.assertIsNotNone(value)
            self.assertLessEqual(abs(value), 2.0)


class CommittedRecordTests(unittest.TestCase):
    """The committed artifact must stay self-consistent with the harness.

    A record that drifted out of shape, or was edited by hand, fails here.
    """

    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.exists(RECORD_PATH):
            raise unittest.SkipTest(f"{RECORD_PATH} not present")
        with open(RECORD_PATH, "r", encoding="utf-8") as handle:
            cls.record = json.load(handle)

    def test_schema_and_provenance(self) -> None:
        self.assertEqual("censusapi/registration-calibration/v1", self.record["schema"])
        source = self.record["source"]
        self.assertEqual("T627", source["microfilm_publication"])
        self.assertTrue(source["manifest"].endswith(".json"))
        self.assertEqual(64, len(source["manifest_sha256"]))

    def test_manifest_still_matches_the_one_that_was_measured(self) -> None:
        path = os.path.join(REPO_ROOT, self.record["source"]["manifest"])
        self.assertEqual(self.record["source"]["manifest_sha256"], mod.sha256_file(path),
                         "the measured manifest changed; re-run the harness")

    def test_every_measured_frame_is_t627_and_in_the_manifest(self) -> None:
        path = os.path.join(REPO_ROOT, self.record["source"]["manifest"])
        with open(path, "r", encoding="utf-8") as handle:
            by_name = {im["filename"]: im for im in json.load(handle)["images"]}
        for frame in self.record["frames"]:
            self.assertTrue(mod.is_t627(frame["filename"]), frame["filename"])
            self.assertIn(frame["filename"], by_name)
            # Bound to exact bytes: the manifest's sha256, never a recomputed one.
            self.assertEqual(by_name[frame["filename"]]["sha256"], frame["sha256"])

    def test_totals_agree_with_the_per_frame_rows(self) -> None:
        totals, frames = self.record["totals"], self.record["frames"]
        registered = [f for f in frames if f.get("registered")]
        self.assertEqual(totals["frames"], len(frames))
        self.assertEqual(totals["registered"], len(registered))
        self.assertEqual(totals["failed"], len(frames) - len(registered))
        self.assertEqual(
            totals["side_matches"],
            sum(1 for f in registered if f.get("expected_side") == f["side"]),
        )
        self.assertEqual(
            totals["column_residual"]["n"],
            sum(len(f["column_rules"]["values_px"]) for f in registered),
        )

    def test_it_actually_evidences_calibration(self) -> None:
        """The claim the artifact exists to back: the pipeline registers T627.

        These bounds are
        assertions about the *committed record*, so if a re-measurement degrades
        past them the artifact stops silently backing a claim it no longer
        supports.
        """
        totals = self.record["totals"]
        self.assertGreaterEqual(totals["frames"], 18)
        self.assertEqual(totals["frames"], totals["registered"])
        self.assertEqual(totals["side_checked"], totals["side_matches"])
        # No page within reach of a one-row phase error, by either measurement.
        self.assertLess(totals["worst_margin_offset_rows"], 1.0)
        self.assertLess(totals["margin_ink"]["max_offset_rows"], 0.5)
        # Per-rule fit stays inside the residual envelope layout.json documents
        # for the single calibration frame (12px columns / 16px rows).
        self.assertLess(totals["column_residual"]["median_abs_px"], 12.0)
        self.assertLess(totals["row_residual"]["median_abs_px"], 16.0)

    def test_thresholds_recorded_match_the_live_pipeline(self) -> None:
        from pipeline import registration as reg_mod

        thresholds = self.record["thresholds"]
        self.assertEqual(reg_mod.MIN_X_RULE_HIT, thresholds["min_x_rule_hit"])
        self.assertEqual(reg_mod.MIN_Y_RULE_HIT, thresholds["min_y_rule_hit"])
        self.assertEqual(reg_mod.MIN_LINE_INLIERS, thresholds["min_line_inliers"])

    def test_every_frame_cleared_the_pipelines_own_gates(self) -> None:
        thresholds = self.record["thresholds"]
        for frame in self.record["frames"]:
            if not frame.get("registered"):
                continue
            self.assertGreaterEqual(frame["x_rule_hit"], thresholds["min_x_rule_hit"])
            self.assertGreaterEqual(frame["y_rule_hit"], thresholds["min_y_rule_hit"])

    def test_markdown_report_is_regenerable_from_the_record(self) -> None:
        """The .md is generated, not written by hand -- so it must render from the
        committed JSON alone."""
        text = mod.render_markdown(self.record)
        self.assertIn("T627", text)
        self.assertIn(self.record["source"]["ed"], text)
        for frame in self.record["frames"]:
            short = frame["filename"].replace("m-t0627-", "").replace(".jpg", "")
            self.assertIn(short, text)

    def test_committed_markdown_matches_the_committed_record(self) -> None:
        markdown_path = os.path.join(os.path.dirname(RECORD_PATH), "t627-registration.md")
        if not os.path.exists(markdown_path):
            self.skipTest("markdown report not present")
        with open(markdown_path, "r", encoding="utf-8") as handle:
            committed = handle.read()
        self.assertEqual(mod.render_markdown(self.record), committed,
                         "eval/registration/t627-registration.md is out of sync with its "
                         ".json -- regenerate it, do not hand-edit it")


if __name__ == "__main__":
    unittest.main()
