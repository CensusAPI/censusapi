"""Report-truthfulness tests: workload vs. spend, CLI billing, stub narrative.

The first live Tier-2 run exposed a conflation in ``report.render()``: the ED's
*workload* (escalation volume, crop geometry) was derived from the run's *spend
ledger*, so a fully-cached re-run -- which legitimately spends $0 by inheriting
every Tier-2 read -- reported a workload of zero and projected $0/page for the
whole country while §7.2 said 18k cells were read at Tier-2 a few lines above.
These tests pin the fix: workload comes from the run's cell outcomes, spend is
stated honestly (including the claude-cli case where API dollars are never
metered), and the stub-run story still renders for stub runs.
"""

from __future__ import annotations

import unittest

from pipeline import cache as cache_mod
from pipeline import cost as cost_mod
from pipeline import grading as grading_mod
from pipeline import report as report_mod
from pipeline import tier1 as tier1_mod

PAGES = 18
ESCALATED_PER_PAGE = 10  # rows per page that fail to settle at Tier-1
SETTLED_PER_PAGE = 5
CROP_AREA = 100 * 160  # px, every escalated cell in these fakes


def _row(*, tier: int, confidence: float, transcribed: bool = True) -> dict:
    return {
        "transcribed": transcribed,
        "tier": tier,
        "confidence": confidence,
        "crop_x0": 0,
        "crop_y0": 0,
        "crop_x1": 100,
        "crop_y1": 160,
    }


class _FakePage:
    def __init__(self, cell_rows) -> None:
        self.cell_rows = cell_rows
        self.ok = True


def _grade(graded: int = 18, exact: int = 14, near: int = 15, tier: int = 2):
    grades = []
    for index in range(graded):
        grades.append(
            grading_mod.CellGrade(
                expectation=grading_mod.Expectation(
                    roll="m-t0627-00837",
                    frame="01077",
                    line=42,
                    column_name=f"col{index}",
                    expected="x",
                    kind="cell",
                ),
                actual="x" if index < exact else "y",
                confidence=0.6,
                tier=tier,
                exact=index < exact,
                near=index < near,
                distance=0 if index < exact else 2,
                found=True,
            )
        )
    return grading_mod.GradeReport(
        source_name="hand-verified",
        source_description="hand-verified test household",
        fallback_reason="",
        grades=grades,
    )


class _FakeResult:
    """A run whose cell outcomes and cost ledger can disagree, as in real life.

    ``cached=True`` models yesterday's failure mode: every Tier-2 read was
    inherited from the cache, so the ledger saw zero Tier-2 cells and zero crop
    pixels even though the work unit contains 180 Tier-2-settled cells.
    """

    def __init__(self, *, backend: str = "api", stubbed: bool = False,
                 cached: bool = True, grade=None) -> None:
        self.run_id = "run123"
        self.timestamp = "2026-08-02T00:00:00Z"
        self.ed = "53-51"
        self.state = "il"
        self.layout_version = "1.0.0"
        self.tier1_engine = "tesseract"
        self.tier1_engine_version = "tesseract 5.5.3"
        self.tier2_backend = backend
        self.tier2_description = {
            "stub": "stub (no network calls, $0)",
            "api": "live Anthropic Messages API",
            "claude-cli": "live `claude` CLI (billed to the session's account)",
        }[backend]
        self.tier2_stubbed = stubbed
        self.seconds = 10.0
        self.written = {}
        self.grade = grade
        self.cache_stats = cache_mod.CacheStats(
            reused=PAGES * (ESCALATED_PER_PAGE + SETTLED_PER_PAGE) if cached else 0,
            new=0 if cached else PAGES * (ESCALATED_PER_PAGE + SETTLED_PER_PAGE),
        )

        self.pages = []
        for _ in range(PAGES):
            rows = []
            for _ in range(ESCALATED_PER_PAGE):
                if stubbed:
                    # Stub run: the cell keeps its unsettled Tier-1 read.
                    rows.append(_row(tier=1, confidence=0.3))
                else:
                    rows.append(_row(tier=2, confidence=0.6))
            for _ in range(SETTLED_PER_PAGE):
                rows.append(_row(tier=1, confidence=0.95))
            rows.append(_row(tier=0, confidence=0.0, transcribed=False))
            self.pages.append(_FakePage(rows))
        self.ok_pages = self.pages
        self.failed_pages = []

        self.ledger = cost_mod.CostLedger()
        for index in range(PAGES):
            page = self.ledger.page(f"page{index:02d}")
            page.stubbed = stubbed
            if stubbed:
                page.tier2_would_escalate = ESCALATED_PER_PAGE
                page.tier2_crop_pixels = ESCALATED_PER_PAGE * CROP_AREA
            elif not cached:
                page.tier2_cells = ESCALATED_PER_PAGE
                page.tier2_crop_pixels = ESCALATED_PER_PAGE * CROP_AREA
                page.usd = 0.08
            # cached live pass: the ledger saw no Tier-2 work at all.

    def tier_histogram(self):
        counts = {"not_transcribed": 0, "tier1_settled": 0, "tier1_unsettled": 0, "tier2": 0}
        for page in self.ok_pages:
            for row in page.cell_rows:
                if not row["transcribed"]:
                    counts["not_transcribed"] += 1
                elif int(row["tier"] or 0) >= 2:
                    counts["tier2"] += 1
                elif float(row["confidence"] or 0.0) >= tier1_mod.TIER2_THRESHOLD:
                    counts["tier1_settled"] += 1
                else:
                    counts["tier1_unsettled"] += 1
        return counts

    def household_summary(self):
        return {
            "count": 150, "occupied_lines": 655,
            "by_key_source": {"read": 125, "boundary-inferred": 25},
            "spanning_pages": 44, "mean_size": 4.37, "max_size": 18,
        }


MANIFEST = {"county": "Livingston County"}


class WorkloadFromOutcomesTests(unittest.TestCase):
    """Escalation volume is a property of the ED, not of this pass's spend."""

    def test_fully_cached_run_still_reports_the_true_workload(self) -> None:
        result = _FakeResult(backend="api", cached=True)
        self.assertEqual(0, result.ledger.tier2_cells, "precondition: ledger saw no work")
        self.assertEqual(0, result.ledger.crop_pixels, "precondition: ledger saw no crops")
        text = report_mod.render(result, MANIFEST)
        self.assertIn(
            f"{PAGES * ESCALATED_PER_PAGE} escalated cells over {PAGES} pages = "
            f"{ESCALATED_PER_PAGE} cells per page",
            text,
        )
        # ...and the projections are repopulated from that workload, not $0.
        self.assertNotIn("projects **$0.0000/page**", text)
        self.assertNotIn("= 0 cells per page", text)

    def test_workload_matches_between_stub_and_cached_live_runs(self) -> None:
        """The same ED must report the same cells/page however the pass paid."""
        stub_text = report_mod.render(_FakeResult(backend="stub", stubbed=True), MANIFEST)
        live_text = report_mod.render(_FakeResult(backend="api", cached=True), MANIFEST)
        needle = (
            f"{PAGES * ESCALATED_PER_PAGE} escalated cells over {PAGES} pages = "
            f"{ESCALATED_PER_PAGE} cells per page"
        )
        self.assertIn(needle, stub_text)
        self.assertIn(needle, live_text)

    def test_crop_area_comes_from_the_cell_rows(self) -> None:
        text = report_mod.render(_FakeResult(backend="api", cached=True), MANIFEST)
        self.assertIn(f"mean crop area of {CROP_AREA:,.0f} px", text)
        self.assertIn("crop boxes recorded on this run's cell rows", text)

    def test_cache_inherited_reads_are_disclosed(self) -> None:
        text = report_mod.render(_FakeResult(backend="api", cached=True), MANIFEST)
        self.assertIn("inherited from the cache", text)
        self.assertIn("This pass re-read 0 cells", text)
        self.assertIn("not the cost of producing the transcription", text)

    def test_cold_live_run_does_not_claim_cache_inheritance(self) -> None:
        text = report_mod.render(_FakeResult(backend="api", cached=False), MANIFEST)
        self.assertNotIn("inherited from the cache", text)


class ClaudeCliBillingTests(unittest.TestCase):
    def test_cli_run_states_session_billing_not_a_false_zero(self) -> None:
        text = report_mod.render(_FakeResult(backend="claude-cli", cached=True), MANIFEST)
        self.assertIn("billed to the `claude` CLI session", text)
        self.assertIn("not metered", text)
        self.assertNotIn("**Total API spend** | **$0.0000**", text)
        self.assertNotIn("**Measured $/page** | **$0.000000**", text)

    def test_api_run_keeps_the_measured_spend_rows(self) -> None:
        text = report_mod.render(_FakeResult(backend="api", cached=False), MANIFEST)
        self.assertNotIn("not metered", text)
        self.assertIn("**Total API spend**", text)


class StubNarrativeRegressionTests(unittest.TestCase):
    """The stub-run story must still render for stub runs -- and only for them."""

    def setUp(self) -> None:
        self.stub_text = report_mod.render(
            _FakeResult(backend="stub", stubbed=True, grade=_grade(tier=1, exact=0, near=0)),
            MANIFEST,
        )
        self.live_text = report_mod.render(
            _FakeResult(backend="claude-cli", cached=True, grade=_grade()), MANIFEST
        )

    def test_stub_run_keeps_its_story(self) -> None:
        self.assertIn("Tier-2 was stubbed: $0 spent", self.stub_text)
        self.assertIn("a $0 stub run measures it exactly", self.stub_text)
        self.assertIn("Tier-2 ran as a $0 stub", self.stub_text)
        self.assertIn("Tier-1 scored 0.0% exact", self.stub_text)

    def test_live_run_drops_the_stub_story(self) -> None:
        self.assertNotIn("Tier-2 was stubbed", self.live_text)
        self.assertNotIn("$0 stub run", self.live_text)
        self.assertNotIn("Tier-2 ran as a $0 stub", self.live_text)


class LiveGradeAttributionTests(unittest.TestCase):
    """Finding 2 must use Tier-1-attributed accuracy, never the blended grade."""

    def setUp(self) -> None:
        self.text = report_mod.render(
            _FakeResult(backend="claude-cli", cached=True, grade=_grade()), MANIFEST
        )

    def test_tier1_is_not_credited_with_tier2_reads(self) -> None:
        self.assertNotIn("Tier-1 scored 77.8% exact", self.text)
        self.assertIn("effectively 0/18 exact (0.0%)", self.text)
        self.assertIn("18 graded cells settled only at Tier-2", self.text)

    def test_blended_grade_is_attributed_to_the_pipeline(self) -> None:
        self.assertIn("77.8% is the *pipeline's* grade, earned at Tier-2", self.text)

    def test_verdict_states_the_measured_live_result_and_sample_size(self) -> None:
        self.assertIn("14/18 exact (77.8%)", self.text)
        self.assertIn("15/18 within edit distance 1 (83.3%)", self.text)
        self.assertIn("n=18", self.text)
        self.assertIn("FamilySearch", self.text)
        self.assertNotIn("not yet measured", self.text)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
