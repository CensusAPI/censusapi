"""Cost-accounting tests, in both live and stub modes."""

from __future__ import annotations

import json
import unittest

from pipeline import cost as cost_mod


class PriceTests(unittest.TestCase):
    def test_known_model_uses_its_table_entry(self) -> None:
        self.assertEqual((3.00, 15.00), cost_mod.price_for("claude-sonnet-4-6"))
        self.assertEqual((1.00, 5.00), cost_mod.price_for("claude-haiku-4-5"))

    def test_unknown_model_falls_back(self) -> None:
        self.assertEqual(cost_mod.DEFAULT_PRICE, cost_mod.price_for("some-other-model"))

    def test_token_cost(self) -> None:
        # 1M in + 1M out at $3/$15
        self.assertAlmostEqual(18.0, cost_mod.token_cost("claude-sonnet-4-6", 10**6, 10**6))
        self.assertAlmostEqual(0.0, cost_mod.token_cost("claude-sonnet-4-6", 0, 0))

    def test_price_override(self) -> None:
        self.assertAlmostEqual(
            2.0,
            cost_mod.token_cost("claude-sonnet-4-6", 10**6, 10**6, price_in=1.0, price_out=1.0),
        )


#: Sonnet 5's published price. It launched as introductory pricing through
#: 2026-08-31; Anthropic then made $2/$10 the standard price and cancelled the
#: scheduled 2026-09-01 increase to $3/$15
#: (https://platform.claude.com/docs/en/about-claude/pricing, footnote 3).
SONNET_5_PRICE = (2.00, 10.00)


class PriceTableFreshnessTests(unittest.TestCase):
    """``PRICE_TABLE`` must carry Sonnet 5's published price, because every
    ``$/page`` figure is derived from it. The dated intro-expiry tripwire that
    used to live here retired once no price change was pending (#32, #114).
    """

    def test_sonnet_5_price_matches_published_rate(self) -> None:
        current_price = cost_mod.PRICE_TABLE["claude-sonnet-5"]
        self.assertEqual(
            SONNET_5_PRICE,
            current_price,
            "pipeline/cost.py PRICE_TABLE['claude-sonnet-5'] no longer matches "
            f"Sonnet 5's published $2/$10 per MTok (found {current_price!r}). "
            "If Anthropic changed the published rate, update SONNET_5_PRICE "
            "and docs/tier2-model-matrix.md's 'Model pricing at run time' "
            "line together; otherwise revert PRICE_TABLE.",
        )


class LedgerStubModeTests(unittest.TestCase):
    """A $0 run must still produce every number the report needs."""

    def setUp(self) -> None:
        self.ledger = cost_mod.CostLedger()
        for index in range(18):
            page = self.ledger.page(f"page{index:02d}")
            page.stubbed = True
            page.tier1_ocr_calls = 50
            page.tier1_cells = 1392
            page.tier2_would_escalate = 1000
            page.tier2_crop_pixels = 1000 * 16000

    def test_zero_spend_but_full_escalation_accounting(self) -> None:
        self.assertEqual(0.0, self.ledger.total_usd)
        self.assertEqual(0.0, self.ledger.usd_per_page)
        self.assertTrue(self.ledger.stubbed)
        self.assertEqual(18, self.ledger.page_count)
        self.assertEqual(18000, self.ledger.would_escalate)
        self.assertEqual(0, self.ledger.tier2_cells)

    def test_tier1_cost_is_recorded_as_zero_not_absent(self) -> None:
        self.assertEqual(0.0, self.ledger.tier1_usd)
        self.assertIn("tier1_usd", self.ledger.as_dict())

    def test_mean_crop_pixels_is_measured(self) -> None:
        self.assertAlmostEqual(16000.0, self.ledger.mean_crop_pixels)

    def test_live_projection_from_a_stub_run(self) -> None:
        projection = self.ledger.project_live(batch_size=12)
        self.assertAlmostEqual(1000.0, projection["cells_per_page"])
        self.assertAlmostEqual(1000 / 12, projection["requests_per_page"], places=2)
        self.assertGreater(projection["usd_per_page"], 0.0)
        # image tokens dominate: 1000 crops x 16000px / 750
        self.assertGreater(projection["input_tokens_per_page"], 1000 * 16000 / 750)

    def test_batching_reduces_cost_but_only_the_prompt_term(self) -> None:
        unbatched = self.ledger.project_live(batch_size=1)
        batched = self.ledger.project_live(batch_size=40)
        self.assertLess(batched["usd_per_page"], unbatched["usd_per_page"])
        # batching changes only the fixed per-request prompt overhead
        self.assertLess(batched["prompt_tokens_per_page"], unbatched["prompt_tokens_per_page"])
        self.assertAlmostEqual(
            unbatched["image_tokens_per_page"], batched["image_tokens_per_page"]
        )
        self.assertAlmostEqual(
            unbatched["output_tokens_per_page"], batched["output_tokens_per_page"]
        )

    def test_cost_decomposes_into_image_prompt_and_output(self) -> None:
        projection = self.ledger.project_live(batch_size=12)
        parts = (
            projection["usd_image_per_page"]
            + projection["usd_prompt_per_page"]
            + projection["usd_output_per_page"]
        )
        self.assertAlmostEqual(projection["usd_per_page"], parts, places=10)

    def test_dominant_term_is_reported_not_assumed(self) -> None:
        """The report's recommendation is derived from this, so it must be real."""
        term, share = self.ledger.dominant_cost_term(batch_size=12)
        self.assertIn(term, (
            "cell crop images",
            "per-request and per-cell prompt text",
            "the JSON reply (output tokens)",
        ))
        self.assertGreater(share, 0.0)
        self.assertLessEqual(share, 1.0)

    def test_dominant_term_on_an_empty_ledger(self) -> None:
        self.assertEqual(("none", 0.0), cost_mod.CostLedger().dominant_cost_term(batch_size=12))

    def test_a_terser_reply_reduces_cost(self) -> None:
        """The lever the report actually recommends."""
        verbose = self.ledger.project_live(batch_size=40)["usd_per_page"]
        terse = self.ledger.project_live(batch_size=40, output_tokens_per_cell=8)["usd_per_page"]
        self.assertLess(terse, verbose)

    def test_a_cheaper_model_reduces_cost(self) -> None:
        sonnet = self.ledger.project_live(batch_size=40, model_id="claude-sonnet-4-6")
        haiku = self.ledger.project_live(batch_size=40, model_id="claude-haiku-4-5")
        self.assertLess(haiku["usd_per_page"], sonnet["usd_per_page"])
        # same token counts, different price
        self.assertAlmostEqual(
            sonnet["output_tokens_per_page"], haiku["output_tokens_per_page"]
        )

    def test_projection_on_an_empty_ledger_is_zero_not_an_error(self) -> None:
        projection = cost_mod.CostLedger().project_live(batch_size=12)
        self.assertEqual(0.0, projection["usd_per_page"])

    def test_extrapolation_targets_are_declared(self) -> None:
        names = dict(cost_mod.SCALE_TARGETS)
        self.assertEqual(18, names["ED 53-51 (this unit)"])
        self.assertEqual(3_700_000, names["1940 national"])
        self.assertEqual(219_590, names["Illinois, all 8,328 EDs"])

    def test_serialisable(self) -> None:
        payload = json.dumps(self.ledger.as_dict())
        self.assertIn("tier2_cells_would_escalate", payload)
        self.assertIn("mean_crop_pixels", payload)


class LedgerLiveModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = cost_mod.CostLedger()
        for index in range(2):
            page = self.ledger.page(f"page{index}")
            page.tier2_cells = 100
            page.tier2_requests = 9
            page.input_tokens = 15000
            page.output_tokens = 2500
            page.usd = 0.0825

    def test_totals_and_per_page(self) -> None:
        self.assertAlmostEqual(0.165, self.ledger.total_usd)
        self.assertAlmostEqual(0.0825, self.ledger.usd_per_page)
        self.assertFalse(self.ledger.stubbed)
        self.assertEqual(30000, self.ledger.input_tokens)
        self.assertEqual(5000, self.ledger.output_tokens)

    def test_per_tier2_cell(self) -> None:
        self.assertAlmostEqual(0.165 / 200, self.ledger.usd_per_tier2_cell())

    def test_no_tier2_cells_gives_none_not_a_divide_by_zero(self) -> None:
        self.assertIsNone(cost_mod.CostLedger().usd_per_tier2_cell())

    def test_extrapolate(self) -> None:
        self.assertAlmostEqual(0.0825 * 3_700_000, self.ledger.extrapolate(3_700_000))

    def test_per_page_rows_are_sorted_in_the_dict(self) -> None:
        pages = self.ledger.as_dict()["pages"]
        self.assertEqual(["page0", "page1"], [p["page"] for p in pages])


class ReplyFormatMeasurementTests(unittest.TestCase):
    """Issue #93: the reply-format lever priced from real transcribed text."""

    def test_ratio_is_measured_from_real_sample_cells_not_asserted(self) -> None:
        ratio = cost_mod.reply_format_savings_ratio()
        self.assertGreater(ratio, 0.0)
        self.assertLess(ratio, 1.0)

    def test_ratio_uses_the_real_reply_builder(self) -> None:
        from pipeline import tier2 as tier2_mod

        sample = cost_mod.MEASURED_SAMPLE_CELLS
        baseline = tier2_mod.build_reply(sample, reply_format=tier2_mod.REPLY_FORMAT_JSON)
        terse = tier2_mod.build_reply(sample, reply_format=tier2_mod.REPLY_FORMAT_LINES)
        self.assertAlmostEqual(len(terse) / len(baseline), cost_mod.reply_format_savings_ratio())

    def test_json_output_tokens_per_cell_is_the_existing_measured_baseline(self) -> None:
        from pipeline import tier2 as tier2_mod

        self.assertEqual(
            cost_mod.OUTPUT_TOKENS_PER_CELL,
            cost_mod.output_tokens_per_cell(tier2_mod.REPLY_FORMAT_JSON),
        )

    def test_lines_output_tokens_per_cell_scales_the_measured_baseline(self) -> None:
        from pipeline import tier2 as tier2_mod

        lines_tokens = cost_mod.output_tokens_per_cell(tier2_mod.REPLY_FORMAT_LINES)
        self.assertLess(lines_tokens, cost_mod.OUTPUT_TOKENS_PER_CELL)
        self.assertAlmostEqual(
            cost_mod.OUTPUT_TOKENS_PER_CELL * cost_mod.reply_format_savings_ratio(), lines_tokens
        )

    def test_unknown_reply_format_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cost_mod.output_tokens_per_cell("xml")

    def test_terser_reply_format_lever_reduces_projected_cost(self) -> None:
        """The lever this issue implements, wired end to end through cost.py."""
        from pipeline import tier2 as tier2_mod

        ledger = cost_mod.CostLedger()
        for index in range(18):
            page = ledger.page(f"page{index:02d}")
            page.stubbed = True
            page.tier2_would_escalate = 1000
            page.tier2_crop_pixels = 1000 * 16000
        json_cost = ledger.project_live(
            batch_size=12, output_tokens_per_cell=cost_mod.output_tokens_per_cell(tier2_mod.REPLY_FORMAT_JSON)
        )["usd_per_page"]
        lines_cost = ledger.project_live(
            batch_size=12, output_tokens_per_cell=cost_mod.output_tokens_per_cell(tier2_mod.REPLY_FORMAT_LINES)
        )["usd_per_page"]
        self.assertLess(lines_cost, json_cost)


class ColumnSelectionMeasurementTests(unittest.TestCase):
    """Issue #93: the column-selective escalation lever priced from the real layout."""

    def test_index_column_cell_share_is_between_zero_and_one(self) -> None:
        from pipeline import layout as layout_mod

        share = layout_mod.index_column_cell_share()
        self.assertGreater(share, 0.0)
        self.assertLess(share, 1.0)

    def test_column_selective_escalation_lever_reduces_projected_cost(self) -> None:
        from pipeline import layout as layout_mod

        ledger = cost_mod.CostLedger()
        for index in range(18):
            page = ledger.page(f"page{index:02d}")
            page.stubbed = True
            page.tier2_would_escalate = 1000
            page.tier2_crop_pixels = 1000 * 16000
        full = ledger.project_live(batch_size=12)["usd_per_page"]
        share = layout_mod.index_column_cell_share()
        selective = full * share
        self.assertLess(selective, full)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
