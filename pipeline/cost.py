"""Cost accounting.

DESIGN.md §7 turns one measured per-page cost into the whole project's economics
(3.7M 1940 pages), and DESIGN.md §6 makes "error rate + cost/page" the Phase-0
go/no-go output. So cost is a first-class pipeline output, not a log line --
and it is required in **both** modes: real spend in a live Tier-2 run, an
explicit ``$0 (stubbed)`` in a stub run, with the count of cells that *would*
have been billed so the live cost can be projected from a $0 run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

#: Indicative Anthropic API list prices in USD per million tokens, as of
#: 2026-07. **Verify before trusting a live-run cost figure** -- prices move, and
#: this table is only a fallback for backends that report token usage but not a
#: dollar amount. There is no CLI override: pass ``price_in`` / ``price_out`` to
#: :func:`token_cost`, :meth:`CostLedger.project_live` or ``tier2.ApiBackend`` from
#: Python when you need a price other than this table's.
PRICE_TABLE: Dict[str, Tuple[float, float]] = {
    # Prices from the pricing docs, 2026-12. First match wins, so point releases
    # come before the family prefix they contain.
    "claude-opus-5-6": (4.00, 20.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
    "claude-fable-5": (10.00, 50.00),
    # Launched as intro pricing through 2026-08-31; $2/$10 is now the standard
    # price and the scheduled $3/$15 increase did not happen (pricing docs).
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-1": (15.00, 75.00),
}

#: Used when the model id is not in the table.
DEFAULT_PRICE = (3.00, 15.00)


def price_for(model_id: str) -> Tuple[float, float]:
    for key, price in PRICE_TABLE.items():
        if key in model_id:
            return price
    return DEFAULT_PRICE


def token_cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    *,
    price_in: Optional[float] = None,
    price_out: Optional[float] = None,
) -> float:
    table_in, table_out = price_for(model_id)
    per_in = table_in if price_in is None else price_in
    per_out = table_out if price_out is None else price_out
    return (input_tokens * per_in + output_tokens * per_out) / 1_000_000.0


#: Anthropic's documented approximation for how many input tokens an image costs:
#: ``tokens ~= width * height / 750``. Used to project a live run's cost from a
#: stub run's *measured* crop geometry, which is far more defensible than
#: assuming a dollar figure per cell.
IMAGE_PIXELS_PER_TOKEN = 750

#: Prompt overhead per Tier-2 request (the instructions plus one id/label line per
#: cell), and output tokens per cell of the JSON reply. Measured from
#: ``tier2.build_prompt`` at a batch of 12: ~290 tokens of instructions plus ~18
#: per cell, and a reply of ~25 tokens per cell.
PROMPT_TOKENS_FIXED = 290
PROMPT_TOKENS_PER_CELL = 18
OUTPUT_TOKENS_PER_CELL = 25

#: Anthropic's documented rule of thumb for English text: ~4 characters per
#: token. Used below to *measure* (not assume) how many output tokens/cell a
#: reply format costs, from real transcribed text.
CHARS_PER_TOKEN = 4.0

#: A representative sample of real Tier-2 output, taken verbatim from the live
#: run graded in ``docs/phase0.md`` §7.5 (the anchor household, frame 01077,
#: lines 42-44). ``(cell_id, text, confidence)``. This is real pipeline output,
#: not an invented placeholder -- it exists so the two reply-format levers below
#: are priced from something a live run actually produced, per issue #93's
#: acceptance criterion that both levers be "priced by pipeline/cost.py from a
#: real run rather than the projection multiplier".
MEASURED_SAMPLE_CELLS: Tuple[Tuple[str, str, float], ...] = (
    ("L42.main_07_name", "Bollinger Lee W", 0.50),
    ("L42.main_08_relationship_to_head", "Head", 0.55),
    ("L42.main_09_sex", "M", 0.68),
    ("L42.main_11_age_at_last_birthday", "57", 0.62),
    ("L42.main_03_household_visitation_number", "48", 0.45),
    ("L43.main_07_name", "Alice M", 0.62),
    ("L43.main_08_relationship_to_head", "Wife", 0.78),
    ("L43.main_09_sex", "F", 0.85),
    ("L43.main_11_age_at_last_birthday", "8", 0.25),
    ("L44.main_07_name", "Gates, John", 0.86),
    ("L44.main_08_relationship_to_head", "Hired man", 0.62),
    ("L44.main_09_sex", "M", 0.93),
    ("L44.main_11_age_at_last_birthday", "24", 0.85),
)


def reply_format_savings_ratio(
    baseline_format: str = "json",
    terse_format: str = "lines",
    sample: Sequence[Tuple[str, str, float]] = MEASURED_SAMPLE_CELLS,
) -> float:
    """How much smaller ``terse_format``'s reply is than ``baseline_format``'s.

    Measured on real transcribed text (:data:`MEASURED_SAMPLE_CELLS`) by actually
    building the reply string :mod:`pipeline.tier2` would send in each format
    (:func:`pipeline.tier2.build_reply`) and comparing lengths -- not assumed.
    Returns a fraction in (0, 1]; local import of ``tier2`` avoids the module
    cycle (``tier2`` imports this module for :func:`token_cost`).
    """
    from . import tier2 as tier2_mod  # noqa: PLC0415 - avoid a circular import

    baseline = tier2_mod.build_reply(sample, reply_format=baseline_format)
    terse = tier2_mod.build_reply(sample, reply_format=terse_format)
    if not baseline:
        return 1.0
    return len(terse) / len(baseline)


def output_tokens_per_cell(reply_format: str) -> float:
    """Output tokens/cell for a Tier-2 reply format.

    ``"json"`` returns :data:`OUTPUT_TOKENS_PER_CELL` unchanged -- that figure is
    itself already a measurement, from the live run's API-reported usage
    (docs/phase0.md §7.4). ``"lines"`` scales that *measured* baseline by
    :func:`reply_format_savings_ratio`, so the terser format's projected cost is
    grounded in a real API-usage number times a real measured shrinkage ratio,
    rather than a second, independent guess.
    """
    from . import tier2 as tier2_mod  # noqa: PLC0415 - avoid a circular import

    if reply_format == tier2_mod.REPLY_FORMAT_LINES:
        return OUTPUT_TOKENS_PER_CELL * reply_format_savings_ratio()
    if reply_format == tier2_mod.REPLY_FORMAT_JSON:
        return float(OUTPUT_TOKENS_PER_CELL)
    raise ValueError(f"unknown Tier-2 reply format {reply_format!r}")


@dataclass
class PageCost:
    """Everything billable that happened on one page."""

    page: str
    tier1_ocr_calls: int = 0
    tier1_cells: int = 0
    tier2_cells: int = 0
    tier2_would_escalate: int = 0
    tier2_requests: int = 0
    #: Total pixel area of the crops that were (or would have been) sent to
    #: Tier-2. This is the measurement that makes the live-cost projection real.
    tier2_crop_pixels: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    stubbed: bool = False

    def as_dict(self) -> Dict[str, object]:
        return {
            "page": self.page,
            "tier1_ocr_calls": self.tier1_ocr_calls,
            "tier1_cells": self.tier1_cells,
            "tier2_cells": self.tier2_cells,
            "tier2_would_escalate": self.tier2_would_escalate,
            "tier2_requests": self.tier2_requests,
            "tier2_crop_pixels": self.tier2_crop_pixels,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usd": round(self.usd, 6),
            "stubbed": self.stubbed,
        }


@dataclass
class Workload:
    """The ED's Tier-2 workload: how many cells escalate, and their crop geometry.

    Deliberately distinct from :class:`CostLedger`. The ledger records what one
    particular *pass* spent, and the pipeline's re-run-is-a-diff design means a
    later pass can legitimately spend $0 by inheriting every Tier-2 read from the
    cache -- but the ED's workload has not changed. Projections must therefore be
    driven by a :class:`Workload` built from the run's actual cell outcomes (which
    are stable across cached re-runs), not by the ledger. ``CostLedger.workload()``
    still builds one from the ledger for a cold run, where the two coincide.
    """

    #: Cells that escalate to Tier-2: settled at tier >= 2, or still unsettled.
    cells: int
    pages: int
    #: Total pixel area of the escalated cells' crops -- what an image-token
    #: price is charged on.
    crop_pixels: int

    @property
    def cells_per_page(self) -> float:
        return self.cells / self.pages if self.pages else 0.0

    @property
    def mean_crop_pixels(self) -> float:
        return self.crop_pixels / self.cells if self.cells else 0.0

    def project_live(
        self,
        *,
        batch_size: int,
        model_id: str = "claude-sonnet-4-6",
        price_in: Optional[float] = None,
        price_out: Optional[float] = None,
        output_tokens_per_cell: int = OUTPUT_TOKENS_PER_CELL,
    ) -> Dict[str, float]:
        """Project a live Tier-2 run's cost from this measured workload.

        Uses the escalated-cell count and total crop pixel area plus Anthropic's
        documented ``pixels / 750`` image-token approximation. So the only
        assumptions left are the token price and the per-cell prompt/reply
        overheads -- not the workload, which is measured.
        """
        keys = (
            "cells_per_page", "requests_per_page",
            "image_tokens_per_page", "prompt_tokens_per_page",
            "input_tokens_per_page", "output_tokens_per_page",
            "usd_image_per_page", "usd_prompt_per_page", "usd_output_per_page",
            "usd_per_page",
        )
        cells = self.cells
        pages = self.pages
        if not cells or not pages:
            return {key: 0.0 for key in keys}
        batch = max(1, batch_size)
        requests = -(-cells // batch)  # ceiling division
        image_tokens = self.crop_pixels / IMAGE_PIXELS_PER_TOKEN
        prompt_tokens = requests * PROMPT_TOKENS_FIXED + cells * PROMPT_TOKENS_PER_CELL
        input_tokens = image_tokens + prompt_tokens
        output_tokens = cells * output_tokens_per_cell
        table_in, table_out = price_for(model_id)
        per_in = table_in if price_in is None else price_in
        per_out = table_out if price_out is None else price_out
        usd_image = image_tokens * per_in / 1_000_000.0
        usd_prompt = prompt_tokens * per_in / 1_000_000.0
        usd_output = output_tokens * per_out / 1_000_000.0
        return {
            "cells_per_page": cells / pages,
            "requests_per_page": requests / pages,
            "image_tokens_per_page": image_tokens / pages,
            "prompt_tokens_per_page": prompt_tokens / pages,
            "input_tokens_per_page": input_tokens / pages,
            "output_tokens_per_page": output_tokens / pages,
            "usd_image_per_page": usd_image / pages,
            "usd_prompt_per_page": usd_prompt / pages,
            "usd_output_per_page": usd_output / pages,
            "usd_per_page": (usd_image + usd_prompt + usd_output) / pages,
        }

    def dominant_cost_term(self, **kwargs) -> Tuple[str, float]:
        """Which of image / prompt / output tokens dominates $/page, and its share.

        Reported rather than assumed: on ED 53-51 the intuitive answer (batching,
        i.e. the fixed prompt overhead) turns out **not** to be the lever, because
        output tokens are priced 5x higher and the reply carries ~25 tokens per
        cell. Naming the dominant term from the numbers keeps the report's
        recommendations from contradicting its own table.
        """
        projection = self.project_live(**kwargs)
        total = projection["usd_per_page"]
        if total <= 0:
            return ("none", 0.0)
        terms = {
            "cell crop images": projection["usd_image_per_page"],
            "per-request and per-cell prompt text": projection["usd_prompt_per_page"],
            "the JSON reply (output tokens)": projection["usd_output_per_page"],
        }
        name = max(terms, key=lambda key: terms[key])
        return (name, terms[name] / total)


@dataclass
class CostLedger:
    """Per-page and total cost for one pipeline run."""

    pages: Dict[str, PageCost] = field(default_factory=dict)
    #: Tier-1 is local compute: no API spend, so its dollar cost is zero by
    #: construction. Recorded explicitly so the report cannot be misread as
    #: "Tier-1 cost was not measured".
    tier1_usd: float = 0.0

    def page(self, name: str) -> PageCost:
        return self.pages.setdefault(name, PageCost(page=name))

    @property
    def total_usd(self) -> float:
        return sum(p.usd for p in self.pages.values())

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def usd_per_page(self) -> float:
        return self.total_usd / self.page_count if self.page_count else 0.0

    @property
    def tier2_cells(self) -> int:
        return sum(p.tier2_cells for p in self.pages.values())

    @property
    def would_escalate(self) -> int:
        return sum(p.tier2_would_escalate for p in self.pages.values())

    @property
    def stubbed(self) -> bool:
        return bool(self.pages) and all(p.stubbed for p in self.pages.values())

    @property
    def input_tokens(self) -> int:
        return sum(p.input_tokens for p in self.pages.values())

    @property
    def output_tokens(self) -> int:
        return sum(p.output_tokens for p in self.pages.values())

    def usd_per_tier2_cell(self) -> Optional[float]:
        cells = self.tier2_cells
        return self.total_usd / cells if cells else None

    @property
    def crop_pixels(self) -> int:
        return sum(p.tier2_crop_pixels for p in self.pages.values())

    @property
    def mean_crop_pixels(self) -> float:
        cells = self.would_escalate + self.tier2_cells
        return self.crop_pixels / cells if cells else 0.0

    def extrapolate(self, pages: int) -> float:
        """DESIGN.md §7-style projection: measured $/page times a page count."""
        return self.usd_per_page * pages

    def projected_usd_per_page(self, usd_per_cell: float) -> float:
        """What a live run would cost, from a $0 stub run's escalation volume.

        A stub run measures the one thing that actually drives Tier-2 spend --
        how many cells fail to settle at Tier-1 -- so multiplying that by a
        per-cell price gives the live figure without spending anything.
        """
        if not self.page_count:
            return 0.0
        return (self.would_escalate + self.tier2_cells) * usd_per_cell / self.page_count

    def workload(self) -> Workload:
        """This pass's escalation volume as a :class:`Workload`.

        Correct for a cold run (nothing came from the cache), where the cells
        this pass touched *are* the ED's workload. On a cached re-run the ledger
        undercounts -- inherited Tier-2 reads cost this pass nothing and appear
        nowhere here -- so the report builds its workload from the run's cell
        outcomes instead (see ``report._workload_from_result``).
        """
        return Workload(
            cells=self.would_escalate + self.tier2_cells,
            pages=self.page_count,
            crop_pixels=self.crop_pixels,
        )

    def project_live(self, **kwargs) -> Dict[str, float]:
        """Project a live Tier-2 run's cost from this pass's measured geometry.

        Delegates to :meth:`Workload.project_live`; see :meth:`workload` for
        when the ledger's own workload is (and is not) the right one to project
        from.
        """
        return self.workload().project_live(**kwargs)

    def dominant_cost_term(self, **kwargs) -> Tuple[str, float]:
        """See :meth:`Workload.dominant_cost_term`."""
        return self.workload().dominant_cost_term(**kwargs)

    def as_dict(self) -> Dict[str, object]:
        return {
            "tier1_usd": round(self.tier1_usd, 6),
            "total_usd": round(self.total_usd, 6),
            "usd_per_page": round(self.usd_per_page, 6),
            "page_count": self.page_count,
            "tier2_cells_read": self.tier2_cells,
            "tier2_cells_would_escalate": self.would_escalate,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "stubbed": self.stubbed,
            "tier2_crop_pixels": self.crop_pixels,
            "mean_crop_pixels": round(self.mean_crop_pixels, 1),
            "pages": [p.as_dict() for p in sorted(self.pages.values(), key=lambda p: p.page)],
        }


#: Page counts for the DESIGN.md §7 extrapolation. Sourced from DESIGN.md §3
#: (1940 ≈ 3.7M JPGs) and docs/phase0.md §6 (Illinois: 219,590 pages / 8,328 EDs).
SCALE_TARGETS: Tuple[Tuple[str, int], ...] = (
    ("ED 53-51 (this unit)", 18),
    ("Illinois, all 8,328 EDs", 219_590),
    ("1940 national", 3_700_000),
)
