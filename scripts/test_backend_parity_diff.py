#!/usr/bin/env python3
"""Offline unit tests for scripts/backend_parity_diff.py.

Stdlib ``unittest`` + subprocess only — no torch, so this runs in CI like
`test_local_infer_bench.py` does.

    python3 scripts/test_backend_parity_diff.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "backend_parity_diff.py"


def _write(tmp, name, device, preds, torch_version="2.13.0"):
    p = Path(tmp) / name
    p.write_text(json.dumps({
        "device": device,
        "torch_version": torch_version,
        "transformers_version": "4.57.6",
        "predictions": preds,
    }))
    return p


class TestBackendParityDiff(unittest.TestCase):

    def test_identical_predictions_report_full_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            preds = {"a.png": "60", "b.png": "cook"}
            a = _write(tmp, "a.json", "mps", preds)
            b = _write(tmp, "b.json", "cuda", preds, torch_version="2.9.0+cu124")
            out = Path(tmp) / "report.json"
            r = subprocess.run([sys.executable, str(SCRIPT), str(a), str(b),
                               "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(report["n"], 2)
            self.assertEqual(report["exact_matches"], 2)
            self.assertEqual(report["mismatches"], 0)
            self.assertEqual(report["exact_match_rate"], 1.0)

    def test_divergent_predictions_are_reported_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = _write(tmp, "a.json", "mps", {"a.png": "60", "b.png": "cook"})
            b = _write(tmp, "b.json", "cuda", {"a.png": "60", "b.png": "cooke"})
            out = Path(tmp) / "report.json"
            r = subprocess.run([sys.executable, str(SCRIPT), str(a), str(b),
                               "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(report["mismatches"], 1)
            self.assertEqual(report["exact_match_rate"], 0.5)
            self.assertEqual(report["mismatch_detail"][0]["image"], "b.png")

    def test_mismatched_crop_sets_refuses_to_diff(self):
        """A diff across two different --crops directories would silently
        compare unrelated images by accident of dict ordering; refuse instead."""
        with tempfile.TemporaryDirectory() as tmp:
            a = _write(tmp, "a.json", "mps", {"a.png": "60"})
            b = _write(tmp, "b.json", "cuda", {"c.png": "60"})
            r = subprocess.run([sys.executable, str(SCRIPT), str(a), str(b)],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("crop sets differ", r.stderr)


if __name__ == "__main__":
    unittest.main()
