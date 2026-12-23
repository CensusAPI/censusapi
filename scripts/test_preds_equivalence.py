#!/usr/bin/env python3
"""Offline unit tests for scripts/preds_equivalence.py.

Stdlib ``unittest`` + subprocess only — no torch, no mlx — so this runs in CI
alongside `test_backend_parity_diff.py` and `test_mlx_infer_bench.py`.

    python3 scripts/test_preds_equivalence.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "preds_equivalence.py"


def _write(tmp, name, preds, adapter=None, batch=1):
    p = Path(tmp) / name
    p.write_text(json.dumps({"batch": batch, "adapter": adapter, "preds": preds}))
    return p


def _run(args):
    return subprocess.run([sys.executable, str(SCRIPT)] + [str(a) for a in args],
                          capture_output=True, text=True)


class TestPredsEquivalence(unittest.TestCase):

    def test_identical_predictions_report_full_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            preds = {"a.png": "60", "b.png": "cook"}
            a = _write(tmp, "a.json", preds)
            b = _write(tmp, "b.json", preds)
            out = Path(tmp) / "report.json"
            r = _run([a, b, "--out", out])
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.loads(out.read_text())
            self.assertEqual(rep["n"], 2)
            self.assertEqual(rep["exact_matches"], 2)
            self.assertEqual(rep["exact_match_rate"], 1.0)
            self.assertEqual(rep["mean_similarity_ratio"], 1.0)

    def test_normalization_ignores_case_and_whitespace(self):
        """Case/padding differences are not real cross-engine disagreements."""
        with tempfile.TemporaryDirectory() as tmp:
            a = _write(tmp, "a.json", {"x.png": "Kluck  Benhardt "})
            b = _write(tmp, "b.json", {"x.png": "kluck benhardt"})
            out = Path(tmp) / "report.json"
            r = _run([a, b, "--out", out])
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.loads(out.read_text())
            self.assertEqual(rep["exact_matches"], 1)
            self.assertTrue(rep["detail"][0]["exact"])
            # The raw strings are preserved for the reader even when normalized-equal.
            self.assertEqual(rep["detail"][0]["a"], "Kluck  Benhardt ")

    def test_ratio_separates_near_miss_from_total_divergence(self):
        """Exact-match rate alone cannot tell a one-character read apart from a
        completely different one — the mean ratio is what carries that."""
        with tempfile.TemporaryDirectory() as tmp:
            a = _write(tmp, "a.json", {"near.png": "theresa", "far.png": "cook"})
            b = _write(tmp, "b.json", {"near.png": "therina", "far.png": "private home"})
            out = Path(tmp) / "report.json"
            r = _run([a, b, "--out", out])
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.loads(out.read_text())
            self.assertEqual(rep["exact_matches"], 0)
            detail = {d["image"]: d for d in rep["detail"]}
            self.assertGreater(detail["near.png"]["ratio"], 0.7)
            self.assertLess(detail["far.png"]["ratio"], 0.4)

    def test_mismatched_crop_sets_are_refused(self):
        """Comparing two different crop sets would silently report a bogus rate."""
        with tempfile.TemporaryDirectory() as tmp:
            a = _write(tmp, "a.json", {"x.png": "60"})
            b = _write(tmp, "b.json", {"y.png": "60"})
            r = _run([a, b])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("crop sets differ", r.stderr)

    def test_report_records_provenance_of_both_dumps(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = _write(tmp, "a.json", {"x.png": "60"}, adapter="/models/last", batch=1)
            b = _write(tmp, "b.json", {"x.png": "61"}, adapter="/models/last-mlx", batch=1)
            out = Path(tmp) / "report.json"
            r = _run([a, b, "--label-a", "pytorch-mps", "--label-b", "mlx-vlm",
                      "--out", out])
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.loads(out.read_text())
            self.assertEqual(rep["a"]["label"], "pytorch-mps")
            self.assertEqual(rep["a"]["adapter"], "/models/last")
            self.assertEqual(rep["b"]["label"], "mlx-vlm")
            self.assertEqual(rep["b"]["adapter"], "/models/last-mlx")
            self.assertEqual(rep["a"]["batch"], 1)


if __name__ == "__main__":
    unittest.main()
