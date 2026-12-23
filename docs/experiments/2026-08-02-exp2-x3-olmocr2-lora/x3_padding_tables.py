#!/usr/bin/env python3
"""X3 padding-robustness tables (censusapi#73, experiment X3 + X5 rider).

Offline, stdlib-only. Declares the eight X3 eval JSONs committed in this
directory (4 adapters x 2 padding sides, produced on-instance by
``eval_exp1b_v2.py`` with explicit ``--padding-side``) to the #69 analyzer
through its arm-extension mechanism (censusapi#84), then prints the
analyzer's own extension-arm section: raw keep (edit<=1), empty counts, and
the right-minus-left X2 strict-keep delta per adapter x benchmark, with the
exp1/exp1b/base adapters as reference rows.

The arms live in [`x3_arms.json`](x3_arms.json); every number is computed by
``../2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py``, so the
keep/strict-keep semantics are byte-identical to the register's X2 rows and
the same tables regenerate from the analyzer directly:

    python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py \
        --arms docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/x3_arms.json

Run (X3 section only):
    python3 docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/x3_padding_tables.py
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APR_DIR = os.path.join(HERE, "..", "2026-07-31-exp1b-olmocr2-lora")
sys.path.insert(0, APR_DIR)

import analyze_padding_robustness as apr  # noqa: E402

MANIFEST = os.path.join(HERE, "x3_arms.json")

BENCHMARKS = apr.BENCHMARKS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=MANIFEST,
                    help="arm manifest to render (default: x3_arms.json)")
    args = ap.parse_args(argv)
    group, specs = apr.register_manifest(args.manifest)
    print(f"# X3 padding-robustness tables ({len(specs)} arms: {group})")
    print(f"# manifest: {os.path.relpath(args.manifest, os.getcwd())}")
    apr.extension_report(APR_DIR)


if __name__ == "__main__":
    main()
