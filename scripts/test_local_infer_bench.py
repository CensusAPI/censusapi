#!/usr/bin/env python3
"""Offline unit tests for scripts/local_infer_bench.py.

Stdlib ``unittest`` only, and deliberately no torch: the module keeps its
torch/transformers imports inside the functions that need them precisely so the
pure parts — the image prep that must stay byte-compatible with exp1's frozen
protocol, and the throughput-to-economics projection — can be tested in CI.

    python3 scripts/test_local_infer_bench.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from PIL import Image
    import local_infer_bench as mod
    DEPS = True
except ImportError:                                  # pragma: no cover
    DEPS = False


@unittest.skipUnless(DEPS, "needs Pillow")
class TestProtocolFrozen(unittest.TestCase):
    """exp1's published numbers depend on these three constants. A change here
    silently decouples every local measurement from the register."""

    def test_constants(self):
        self.assertEqual(mod.MAX_NEW, 32)
        self.assertEqual(mod.MIN_PX, 56)
        self.assertIn("Transcribe the handwritten text", mod.PROMPT)
        self.assertTrue(mod.PROMPT.endswith("nothing else."))

    def test_workload_constant_matches_phase0(self):
        # docs/phase0.md §7.4: 18216 escalated cells over 18 pages.
        self.assertEqual(mod.CELLS_PER_PAGE, 18216 // 18)


@unittest.skipUnless(DEPS, "needs Pillow")
class TestPrep(unittest.TestCase):

    def _img(self, tmp, w, h):
        p = Path(tmp) / f"{w}x{h}.png"
        Image.new("RGB", (w, h), "white").save(p)
        return p

    def test_upscales_only_below_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            small = mod.prep(self._img(tmp, 120, 20))     # short side 20 < 56
            self.assertGreaterEqual(min(small.size), mod.MIN_PX)

    def test_leaves_large_crops_untouched(self):
        """No resize above the floor — resampling every crop would change the
        measured workload and quietly break comparability."""
        with tempfile.TemporaryDirectory() as tmp:
            big = mod.prep(self._img(tmp, 300, 200))
            self.assertEqual(big.size, (300, 200))

    def test_preserves_aspect_ratio_when_upscaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = mod.prep(self._img(tmp, 140, 28))       # 5:1
            self.assertAlmostEqual(out.size[0] / out.size[1], 5.0, delta=0.15)


@unittest.skipUnless(DEPS, "needs Pillow")
class TestProject(unittest.TestCase):

    def test_zero_rate_returns_empty(self):
        self.assertEqual(mod.project(0, 100, 0.20), {})

    def test_seconds_per_page_uses_measured_cell_count(self):
        p = mod.project(1012.0, 100, 0.20)               # one page per second
        self.assertAlmostEqual(p["seconds_per_page"], 1.0, places=1)

    def test_cost_scales_with_power_and_tariff(self):
        # project() rounds to 6 dp, so doubling a rounded value can differ from
        # the rounded double by one ulp of that last place — hence the delta.
        base = mod.project(7.28, 100, 0.20)["usd_per_page"]
        self.assertAlmostEqual(mod.project(7.28, 200, 0.20)["usd_per_page"],
                               base * 2, delta=2e-6)
        self.assertAlmostEqual(mod.project(7.28, 100, 0.40)["usd_per_page"],
                               base * 2, delta=2e-6)

    def test_faster_is_cheaper_and_shorter(self):
        slow, fast = mod.project(3.36, 102, 0.20), mod.project(7.28, 102, 0.20)
        self.assertLess(fast["usd_per_page"], slow["usd_per_page"])
        self.assertLess(fast["illinois_pilot_days"], slow["illinois_pilot_days"])

    def test_measured_rate_reproduces_documented_figures(self):
        """Guards docs/local-inference.md: 7.28 crops/s at the measured 101.8 W
        is the row a scale-up decision would be read off."""
        p = mod.project(7.279, 102.0, 0.20)
        self.assertAlmostEqual(p["seconds_per_page"], 139.0, delta=0.5)
        self.assertAlmostEqual(p["usd_per_page"], 0.000788, delta=5e-6)
        self.assertAlmostEqual(p["illinois_pilot_days"], 353.3, delta=1.0)


if __name__ == "__main__":
    unittest.main()
