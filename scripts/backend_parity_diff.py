#!/usr/bin/env python3
"""Diff two `backend_parity_check.py` prediction sets string-by-string.

Part of #94. Aggregate accuracy can average away a real backend divergence
(e.g. half the mismatches favor each side); this reports exact-match rate and
prints every disagreement so it can be read, not just counted.

Usage:
  python3 scripts/backend_parity_diff.py parity-mps.json parity-cuda.json
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="predictions JSON from backend_parity_check.py")
    ap.add_argument("b", help="predictions JSON from backend_parity_check.py")
    ap.add_argument("--out", default=None, help="write the full diff report as JSON")
    args = ap.parse_args()

    a = json.loads(Path(args.a).read_text())
    b = json.loads(Path(args.b).read_text())

    preds_a, preds_b = a["predictions"], b["predictions"]
    keys_a, keys_b = set(preds_a), set(preds_b)
    if keys_a != keys_b:
        sys.exit(f"crop sets differ: {len(keys_a - keys_b)} only in {args.a}, "
                 f"{len(keys_b - keys_a)} only in {args.b} — re-run both against "
                 f"the identical --crops directory before diffing")

    mismatches = []
    for k in sorted(keys_a):
        if preds_a[k] != preds_b[k]:
            mismatches.append({"image": k, args.a: preds_a[k], args.b: preds_b[k]})

    n = len(keys_a)
    match_rate = (n - len(mismatches)) / n if n else 0.0

    print(f"{a['device']} ({a.get('torch_version', '?')}) vs "
          f"{b['device']} ({b.get('torch_version', '?')})")
    print(f"n={n}  exact matches={n - len(mismatches)}  "
          f"mismatches={len(mismatches)}  exact-match rate={match_rate:.4f}")
    for m in mismatches:
        print(f"  {m['image']}: {a['device']}={m[args.a]!r}  {b['device']}={m[args.b]!r}")

    report = {
        "a": {"file": args.a, "device": a["device"], "torch_version": a.get("torch_version"),
              "transformers_version": a.get("transformers_version")},
        "b": {"file": args.b, "device": b["device"], "torch_version": b.get("torch_version"),
              "transformers_version": b.get("transformers_version")},
        "n": n,
        "exact_matches": n - len(mismatches),
        "mismatches": len(mismatches),
        "exact_match_rate": round(match_rate, 4),
        "mismatch_detail": mismatches,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
