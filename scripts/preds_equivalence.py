#!/usr/bin/env python3
"""Diff two `--dump-preds` prediction dumps (censusapi#92).

`local_infer_bench.py --dump-preds` and `mlx_infer_bench.py --dump-preds` write
the same `{"batch", "adapter", "preds": {filename: prediction}}` shape, so the
PyTorch-MPS and mlx-vlm engines can be compared crop-for-crop rather than only
by throughput. This is the script behind the output-equivalence table in
`docs/local-inference.md`; it exists so those numbers are reproducible from the
committed dumps in `eval/local/mlx/` instead of asserted.

Two measures, because either alone misleads:

- **Exact match after normalization** (strip, lowercase, collapse internal
  whitespace) — the honest "would these two engines give the same answer"
  number. Case and padding differences are not real disagreements.
- **Mean `difflib` character-level similarity ratio** — exact-match rate alone
  cannot distinguish `'therina'` vs `'theresa'` (one character, same read) from
  `'private home'` vs `'cook'` (a completely different read). Both count as a
  mismatch; only the ratio separates them.

Sibling of `backend_parity_diff.py` (#94), which diffs the *other* dump shape
(`backend_parity_check.py`'s `{"predictions": ...}`) for the MPS-vs-CUDA check.

Usage:
  python3 scripts/preds_equivalence.py preds-torch-x3.json preds-mlx-x3.json \
      --label-a "pytorch-mps" --label-b "mlx-vlm" --out equivalence-x3.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path


def normalize(s):
    """Strip, lowercase, collapse internal whitespace runs to one space."""
    return " ".join(str(s).lower().split())


def compare(preds_a, preds_b):
    """Return (rows, summary) comparing two {filename: prediction} maps."""
    rows = []
    for k in sorted(preds_a):
        na, nb = normalize(preds_a[k]), normalize(preds_b[k])
        rows.append({
            "image": k,
            "a": preds_a[k],
            "b": preds_b[k],
            "exact": na == nb,
            "ratio": round(difflib.SequenceMatcher(None, na, nb).ratio(), 4),
        })
    n = len(rows)
    exact = sum(1 for r in rows if r["exact"])
    summary = {
        "n": n,
        "exact_matches": exact,
        "mismatches": n - exact,
        "exact_match_rate": round(exact / n, 4) if n else 0.0,
        "mean_similarity_ratio": round(sum(r["ratio"] for r in rows) / n, 4) if n else 0.0,
    }
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="--dump-preds JSON from one engine")
    ap.add_argument("b", help="--dump-preds JSON from the other engine")
    ap.add_argument("--label-a", default="a")
    ap.add_argument("--label-b", default="b")
    ap.add_argument("--out", default=None, help="write the full report as JSON")
    args = ap.parse_args()

    a = json.loads(Path(args.a).read_text())
    b = json.loads(Path(args.b).read_text())
    preds_a, preds_b = a["preds"], b["preds"]

    if set(preds_a) != set(preds_b):
        only_a, only_b = set(preds_a) - set(preds_b), set(preds_b) - set(preds_a)
        sys.exit(f"crop sets differ: {len(only_a)} only in {args.a}, "
                 f"{len(only_b)} only in {args.b} — re-run both engines against "
                 f"the identical --crops directory before diffing")

    rows, summary = compare(preds_a, preds_b)

    print(f"{args.label_a} vs {args.label_b}")
    print(f"n={summary['n']}  exact={summary['exact_matches']}  "
          f"mismatches={summary['mismatches']}  "
          f"exact-match rate={summary['exact_match_rate']:.4f}  "
          f"mean ratio={summary['mean_similarity_ratio']:.4f}")
    for r in rows:
        if not r["exact"]:
            print(f"  {r['image']}: {args.label_a}={r['a']!r}  "
                  f"{args.label_b}={r['b']!r}  ratio={r['ratio']:.2f}")

    report = {
        "a": {"file": args.a, "label": args.label_a, "adapter": a.get("adapter"),
              "batch": a.get("batch")},
        "b": {"file": args.b, "label": args.label_b, "adapter": b.get("adapter"),
              "batch": b.get("batch")},
        "normalization": "strip + lowercase + collapse internal whitespace",
        **summary,
        "detail": rows,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
