#!/usr/bin/env python3
"""Offline unit tests for scripts/extract_cells.py.

Stdlib ``unittest`` only. Builds a tiny synthetic ED — a real parquet of cell
rows plus real (small) JPEG frames — so the geometry and the hash-based frame
lookup are exercised end to end without touching data/raw.

    python3 scripts/test_extract_cells.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    import extract_cells as mod
    DEPS = True
except ImportError:                                  # pragma: no cover
    DEPS = False


def make_ed(tmp, rows, frames):
    """Write cells.parquet + frame JPEGs. ``frames`` maps name -> (w, h, colour).

    Returns (ed_dir, raw_dir, {name: sha256}) so a test can point a row's
    image_sha256 at a real file, or deliberately at a missing one.
    """
    tmp = Path(tmp)
    ed, raw = tmp / "derived", tmp / "raw"
    ed.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    shas = {}
    for name, (w, h, colour) in frames.items():
        p = raw / name
        Image.new("RGB", (w, h), colour).save(p, "JPEG", quality=95)
        shas[name] = hashlib.sha256(p.read_bytes()).hexdigest()

    pq.write_table(pa.Table.from_pylist(rows), ed / "cells.parquet")
    return ed, raw, shas


def cell(cell_id, sha, *, box=(0, 0, 10, 10), ctype="text", tier=2,
         transcribed=True, text="x", frame="01072"):
    return {
        "cell_id": cell_id, "image_sha256": sha,
        "crop_x0": box[0], "crop_y0": box[1], "crop_x1": box[2], "crop_y1": box[3],
        "column_type": ctype, "tier": tier, "transcribed": transcribed,
        "text": text, "confidence": 0.5, "frame": frame, "side": "A", "line": 1,
        "column_name": "name", "column_group": "name",
    }


def run(argv):
    """Invoke main() with argv, capturing stdout."""
    buf = io.StringIO()
    old = sys.argv
    sys.argv = ["extract_cells.py"] + argv
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


@unittest.skipUnless(DEPS, "needs pyarrow + Pillow")
class TestExtractCells(unittest.TestCase):

    def test_crops_match_recorded_box(self):
        """The crop must be cut at the pipeline's own box — a drift here would
        silently benchmark a different image than the one that was read."""
        with tempfile.TemporaryDirectory() as tmp:
            frames = {"f.jpg": (200, 100, "white")}
            # make_ed hashes the frames it writes, so the row can only reference
            # a real sha on a second pass.
            ed, raw, shas = make_ed(tmp, [cell("c1", "PLACEHOLDER")], frames)
            pq.write_table(pa.Table.from_pylist(
                [cell("c1", shas["f.jpg"], box=(10, 20, 60, 50))]), ed / "cells.parquet")

            out = Path(tmp) / "out"
            run(["--ed", str(ed), "--raw", str(raw), "--out", str(out), "--n", "1"])

            man = json.loads((out / "manifest.json").read_text())
            self.assertEqual(man["meta"]["n"], 1)
            rec = man["cells"][0]
            self.assertEqual(rec["crop_px"], [10, 20, 60, 50])
            with Image.open(out / "images" / rec["image"]) as img:
                self.assertEqual(img.size, (50, 30))

    def test_truth_blank_and_pipeline_text_carried(self):
        """truth must ship empty: filling it from the pipeline read would turn a
        later grading run into a self-consistency check without saying so."""
        with tempfile.TemporaryDirectory() as tmp:
            frames = {"f.jpg": (200, 100, "white")}
            ed, raw, shas = make_ed(tmp, [cell("c1", "x")], frames)
            pq.write_table(pa.Table.from_pylist([cell("c1", shas["f.jpg"], text="Zollinger")]),
                           ed / "cells.parquet")
            out = Path(tmp) / "out"
            run(["--ed", str(ed), "--raw", str(raw), "--out", str(out), "--n", "1"])
            rec = json.loads((out / "manifest.json").read_text())["cells"][0]
            self.assertEqual(rec["truth"], "")
            self.assertEqual(rec["pipeline_text"], "Zollinger")

    def test_missing_frame_is_fatal(self):
        """A parquet row whose frame is absent must abort, not silently shrink
        the benchmark — invisible holes are worse than a failed run."""
        with tempfile.TemporaryDirectory() as tmp:
            frames = {"f.jpg": (200, 100, "white")}
            ed, raw, _ = make_ed(tmp, [cell("c1", "deadbeef" * 8)], frames)
            out = Path(tmp) / "out"
            with self.assertRaises(SystemExit):
                run(["--ed", str(ed), "--raw", str(raw), "--out", str(out), "--n", "1"])

    def test_skips_untranscribed_and_tier1(self):
        """Only escalated, transcribed cells are the Tier-2 workload."""
        with tempfile.TemporaryDirectory() as tmp:
            frames = {"f.jpg": (200, 100, "white")}
            ed, raw, shas = make_ed(tmp, [cell("seed", "x")], frames)
            sha = shas["f.jpg"]
            pq.write_table(pa.Table.from_pylist([
                cell("keep", sha, tier=2, transcribed=True),
                cell("t1", sha, tier=1, transcribed=True),        # settled at Tier-1
                cell("blank", sha, tier=2, transcribed=False),    # ink gate said empty
            ]), ed / "cells.parquet")
            out = Path(tmp) / "out"
            run(["--ed", str(ed), "--raw", str(raw), "--out", str(out), "--n", "10"])
            man = json.loads((out / "manifest.json").read_text())
            self.assertEqual([c["cell_id"] for c in man["cells"]], ["keep"])

    def test_stratifies_across_column_types(self):
        """Single-character columns vastly outnumber name cells in a real ED;
        an unstratified sample would under-represent exactly the fields a name
        index needs (#64 asks for coverage across field kinds)."""
        with tempfile.TemporaryDirectory() as tmp:
            frames = {"f.jpg": (200, 100, "white")}
            ed, raw, shas = make_ed(tmp, [cell("seed", "x")], frames)
            sha = shas["f.jpg"]
            rows = ([cell(f"yn{i}", sha, ctype="yes_no") for i in range(50)]
                    + [cell(f"pn{i}", sha, ctype="person_name") for i in range(5)])
            pq.write_table(pa.Table.from_pylist(rows), ed / "cells.parquet")
            out = Path(tmp) / "out"
            run(["--ed", str(ed), "--raw", str(raw), "--out", str(out), "--n", "10"])
            man = json.loads((out / "manifest.json").read_text())
            by = man["meta"]["by_column_type"]
            self.assertEqual(by.get("person_name"), 5, by)   # all 5 rare cells taken
            self.assertEqual(by.get("yes_no"), 5, by)

    def test_seed_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = {"f.jpg": (200, 100, "white")}
            ed, raw, shas = make_ed(tmp, [cell("seed", "x")], frames)
            sha = shas["f.jpg"]
            pq.write_table(pa.Table.from_pylist(
                [cell(f"c{i}", sha) for i in range(40)]), ed / "cells.parquet")
            picks = []
            for i in (1, 2):
                out = Path(tmp) / f"out{i}"
                run(["--ed", str(ed), "--raw", str(raw), "--out", str(out),
                     "--n", "10", "--seed", "7"])
                picks.append([c["cell_id"]
                              for c in json.loads((out / "manifest.json").read_text())["cells"]])
            self.assertEqual(picks[0], picks[1])

    def test_pad_expands_and_clamps(self):
        """--pad must not run off the frame edge."""
        with tempfile.TemporaryDirectory() as tmp:
            frames = {"f.jpg": (100, 100, "white")}
            ed, raw, shas = make_ed(tmp, [cell("seed", "x")], frames)
            pq.write_table(pa.Table.from_pylist(
                [cell("c1", shas["f.jpg"], box=(0, 0, 20, 20))]), ed / "cells.parquet")
            out = Path(tmp) / "out"
            run(["--ed", str(ed), "--raw", str(raw), "--out", str(out),
                 "--n", "1", "--pad", "15"])
            rec = json.loads((out / "manifest.json").read_text())["cells"][0]
            self.assertEqual(rec["crop_px"], [0, 0, 35, 35])   # clamped at 0, not -15


if __name__ == "__main__":
    unittest.main()
