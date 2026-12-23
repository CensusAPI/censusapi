#!/usr/bin/env python3
"""Offline unit tests for scripts/mlx_infer_bench.py.

Stdlib ``unittest`` only, and deliberately no mlx/mlx_vlm: the module keeps
those imports inside the functions that need them precisely so the pure
parts — image prep (which must stay byte-identical to
local_infer_bench.py's, or the two engines' numbers stop being comparable)
and the throughput-to-economics projection — can be tested in CI (censusapi#92).

    python3 scripts/test_mlx_infer_bench.py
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
    import local_infer_bench as pt_mod
    import mlx_infer_bench as mod
    DEPS = True
except ImportError:                                  # pragma: no cover
    DEPS = False


@unittest.skipUnless(DEPS, "needs Pillow")
class TestProtocolMatchesLocalInferBench(unittest.TestCase):
    """The whole point of this script is a same-protocol comparison against
    local_infer_bench.py (censusapi#91) — divergence here would silently
    invalidate every crops/s comparison in docs/local-inference.md."""

    def test_frozen_constants_match(self):
        self.assertEqual(mod.PROMPT, pt_mod.PROMPT)
        self.assertEqual(mod.MAX_NEW, pt_mod.MAX_NEW)
        self.assertEqual(mod.MIN_PX, pt_mod.MIN_PX)
        self.assertEqual(mod.CELLS_PER_PAGE, pt_mod.CELLS_PER_PAGE)

    def test_prep_is_byte_identical_logic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "20x120.png"
            Image.new("RGB", (120, 20), "white").save(p)
            self.assertEqual(mod.prep(p).size, pt_mod.prep(p).size)


@unittest.skipUnless(DEPS, "needs Pillow")
class TestPrep(unittest.TestCase):

    def _img(self, tmp, w, h):
        p = Path(tmp) / f"{w}x{h}.png"
        Image.new("RGB", (w, h), "white").save(p)
        return p

    def test_upscales_only_below_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            small = mod.prep(self._img(tmp, 120, 20))
            self.assertGreaterEqual(min(small.size), mod.MIN_PX)

    def test_leaves_large_crops_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            big = mod.prep(self._img(tmp, 300, 200))
            self.assertEqual(big.size, (300, 200))


@unittest.skipUnless(DEPS, "needs Pillow")
class TestProject(unittest.TestCase):

    def test_zero_rate_returns_empty(self):
        self.assertEqual(mod.project(0, 100, 0.20), {})

    def test_matches_local_infer_bench_projection(self):
        # Same formula, same constants — the two scripts' "best" rows must be
        # comparable without a unit-conversion footgun.
        self.assertEqual(mod.project(4.02, 102.0, 0.20),
                          pt_mod.project(4.02, 102.0, 0.20))


if __name__ == "__main__":
    unittest.main()
