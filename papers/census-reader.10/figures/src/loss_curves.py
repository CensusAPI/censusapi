#!/usr/bin/env python3
"""Experiment 1 train/eval loss curves (log-scale y).

Companion source for figures/loss-curves.tex (the inline PGFPlots version that
main.tex actually \input{}s). Data below is transcribed verbatim from
papers/census-reader/refs/exp1-run-record/trainer_state.json: TRAIN is every
4th logged training-loss point (of 154, logged every 20 steps) plus the final
point; EVAL is all six eval checkpoints. 1 epoch = 3,094 steps.
"""

import matplotlib.pyplot as plt

TRAIN = [
    (20, 1.1169), (100, 0.2398), (180, 0.1519), (260, 0.1428), (340, 0.1161),
    (420, 0.1206), (500, 0.1030), (580, 0.0967), (660, 0.0950), (740, 0.0784),
    (820, 0.0779), (900, 0.0754), (980, 0.0746), (1060, 0.0685), (1140, 0.0603),
    (1220, 0.0589), (1300, 0.0679), (1380, 0.0533), (1460, 0.0525),
    (1540, 0.0587), (1620, 0.0622), (1700, 0.0418), (1780, 0.0340),
    (1860, 0.0377), (1940, 0.0475), (2020, 0.0340), (2100, 0.0418),
    (2180, 0.0463), (2260, 0.0342), (2340, 0.0472), (2420, 0.0343),
    (2500, 0.0334), (2580, 0.0419), (2660, 0.0247), (2740, 0.0295),
    (2820, 0.0436), (2900, 0.0267), (2980, 0.0374), (3060, 0.0283),
    (3080, 0.0353),
]
EVAL = [
    (500, 0.0972), (1000, 0.0648), (1500, 0.0491),
    (2000, 0.0393), (2500, 0.0345), (3000, 0.0321),
]


def main(out: str = "figures/loss-curves.pdf") -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.semilogy(*zip(*TRAIN), color="#2b5fa5", lw=1.5, label="train loss")
    ax.semilogy(*zip(*EVAL), color="#a52b2b", lw=1.5, marker="o", ms=4,
                label="eval loss (2k held-out)")
    ax.set_xlabel("training step (1 epoch = 3,094 steps)")
    ax.set_ylabel("loss (log scale)")
    ax.set_xlim(0, 3150)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
