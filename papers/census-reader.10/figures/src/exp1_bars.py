#!/usr/bin/env python3
"""Experiments 1 + 1b bar chart (edit-distance<=1) -- CORRECTED data.

Companion source for figures/exp1-bars.tex (the inline PGFPlots version that
main.tex actually \\input{}s). Running this script produces a matplotlib PDF
alternative at figures/exp1-bars.pdf; it is NOT referenced by main.tex unless
the inline TikZ figure is swapped out.

Data provenance (papers/census-reader/refs/) -- corrected left-padded
re-measurement of every arm (censusapi#66/#68); earlier versions of this
script carried the right-padding-contaminated numbers:
  - exp1b-run-record/eval_results_1b_leftpad.json (base + exp1b) and
    exp1b-run-record/eval_exp1_leftpad.json (exp1):
      base  snippets 21/30 -> 70.0 | cells 7/13 -> 53.8 | test 1346/2000 -> 67.3
      exp1  snippets 22/30 -> 73.3 | cells 9/13 -> 69.2 | test 1786/2000 -> 89.3
      exp1b snippets 26/30 -> 86.7 | cells 8/13 -> 61.5 | test 1818/2000 -> 90.9
  - tier2-model-matrix.md Benchmark B: CRNN 28/30 -> 93 (snippets), 0/13 (cells)
  - held-out-test column: NO CRNN bar. The CENSUS-HWR paper (joshi2023census)
    reports CER only (mean 4.65%, 10-fold CV) -- no comparable word-level
    figure exists (v2 audit flag #2; mirrors exp1-run-record/README.md).
"""

import matplotlib.pyplot as plt
import numpy as np

BENCHMARKS = ["Snippets\n(n=30)", "Bordered cells\n(n=13)", "Held-out test\n(n=2000)"]
BASE = [70.0, 53.8, 67.3]          # olmOCR-2-7B, corrected same-protocol control
EXP1 = [73.3, 69.2, 89.3]          # + $18 LoRA fine-tune (Experiment 1)
EXP1B = [86.7, 61.5, 90.9]         # + $48 scaled LoRA (Experiment 1b)
CRNN = [93.0, 0.0, float("nan")]   # measured CRNN bar only; no corpus-test bar exists


def main(out: str = "figures/exp1-bars.pdf") -> None:
    x = np.arange(len(BENCHMARKS))
    w = 0.2
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(x - 1.5 * w, BASE, w, label="base olmOCR-2 (corrected)", color="#aac4e4")
    ax.bar(x - 0.5 * w, EXP1, w, label="Exp. 1 LoRA ($18)", color="#5b8ac6")
    ax.bar(x + 0.5 * w, EXP1B, w, label="Exp. 1b LoRA ($48)", color="#2b5fa5")
    ax.bar(x + 1.5 * w, CRNN, w, label="CENSUS-HWR CRNN (measured)", color="#c9c9c9",
           hatch="//", edgecolor="#666666")
    for xs, vals in ((x - 1.5 * w, BASE), (x - 0.5 * w, EXP1),
                     (x + 0.5 * w, EXP1B), (x + 1.5 * w, CRNN)):
        for xi, v in zip(xs, vals):
            if v == v:  # skip NaN (no CRNN bar on the held-out-test column)
                ax.text(xi, v + 1.5, f"{v:g}", ha="center", fontsize=7)
    ax.set_xticks(x, BENCHMARKS)
    ax.set_ylabel("edit-distance $\\leq 1$ (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
