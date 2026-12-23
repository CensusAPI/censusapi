#!/usr/bin/env python3
"""Cost-per-decade comparison (1940 national corpus), log-scale bar chart.

Companion source for figures/cost-comparison.tex (the inline PGFPlots version
that main.tex actually \\input{}s).

Data provenance (papers/census-reader/refs/):
  - phase0.md section 7.4 (measured workload, 1,013 escalated cells/page):
      naive frontier API, batch 12, full form:  $0.5752/page -> $2,128,113
      all three levers composed:                              $97,722
  - architecture-v2.md section 5 (flag-rate sensitivity, provisional):
      two-tier @ 10% flag rate: $75,500;  @ 5%: $38,500
      CRNN bulk tier budget: $1,000-2,000 (provisional; midpoint plotted)
  - 7B VLM bulk estimate $10-20k (midpoint plotted): derived in main.tex
    section 5.3's footnote from architecture-v2.md section 2's GPU arithmetic
    (~10x the CRNN GPU-hour budget at ~1/10 the sustained crop throughput).

Revision (census-reader.1.review comment 8): measured values render as solid
bars; projected/provisional values render hatched with a lighter fill, so the
caption's measured-vs-provisional distinction is visible in the graphic itself.

Revision (census-reader.2.review findings 1-2, fixed in cost-comparison.tex):
this companion does NOT share either PGFPlots defect — categorical ax.bar()
labels all six x positions regardless of series split, and the annotations
format raw dollar values (f"${c:,.0f}"), not log-transformed point meta. The
.tex fix (explicit symbolic xtick list + point meta=rawy) brings the inline
figure back into agreement with this script's rendering.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

LABELS = [
    "Naive frontier API\n(measured baseline)",
    "API + levers\ncomposed",
    "Two-tier\n@10% flag",
    "Two-tier\n@5% flag",
    "7B VLM bulk\n($10–20k est.)",
    "CRNN bulk\n($1–2k prov.)",
]
COSTS = [2_128_113, 97_722, 75_500, 38_500, 15_000, 1_500]
# First two bars are measured (phase0.md section 7.4); the rest are
# projected/provisional (flag-rate-conditional totals and bulk-tier estimates).
MEASURED = [True, True, False, False, False, False]


def main(out: str = "figures/cost-comparison.pdf") -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    colors = ["#2b5fa5" if m else "#d5e0f0" for m in MEASURED]
    hatches = ["" if m else "//" for m in MEASURED]
    bars = ax.bar(LABELS, COSTS, color=colors, edgecolor="#2b5fa5")
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.set_yscale("log")
    ax.set_ylim(500, 8_000_000)
    ax.set_ylabel("USD per 1940 decade (log scale)")
    for b, c in zip(bars, COSTS):
        ax.text(b.get_x() + b.get_width() / 2, c * 1.15, f"${c:,.0f}",
                ha="center", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.35)
    ax.legend(handles=[
        Patch(facecolor="#2b5fa5", label="measured"),
        Patch(facecolor="#d5e0f0", edgecolor="#2b5fa5", hatch="//",
              label="projected/provisional"),
    ], fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
