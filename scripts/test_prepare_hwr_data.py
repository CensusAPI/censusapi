#!/usr/bin/env python3
"""Offline unit tests for scripts/prepare_hwr_data.py.

Stdlib ``unittest`` only, no dataset dependency — metadata.tsv (1.8M rows)
lives only on remote GPU instances, so these tests build small synthetic tsv
files that reproduce the measured per-field confidence asymmetry in miniature
(censusapi#62: surname median conf 0.879 vs. education median 0.9999).

    python3 scripts/test_prepare_hwr_data.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prepare_hwr_data as mod  # noqa: E402


def write_fixture(tmp, rows, header=("image", "label", "confidence", "kind")):
    """Write a synthetic tsv + touched image tree under tmp.

    ``rows`` is a list of tuples matching ``header`` (or bare 2/3-tuples for
    the headerless variants); the first field is always the image relpath and
    every referenced image file is created empty unless its relpath starts
    with ``missing/``.
    """
    tmp = Path(tmp)
    (tmp / "images").mkdir(exist_ok=True)
    tsv = tmp / "meta.tsv"
    with open(tsv, "w", encoding="utf-8") as f:
        if header is not None:
            f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    for r in rows:
        rel = str(r[0])
        if not rel.startswith("missing/"):
            p = tmp / "images" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
    return tsv, tmp / "images"


def skewed_rows():
    """Miniature of the measured skew: surname mostly mid-confidence,
    education saturated near 1.0 (machine-scored-own-output signature)."""
    rows = []
    for i in range(600):
        rows.append((f"crops/surname_{i:04d}.png", f"hard{i}", 0.6, "surname"))
    for i in range(250):
        rows.append((f"crops/surname_m{i:04d}.png", f"smith{i}", 0.88, "surname"))
    for i in range(150):
        rows.append((f"crops/surname_h{i:04d}.png", f"jones{i}", 0.97, "surname"))
    for i in range(500):
        rows.append((f"crops/edu_{i:04d}.png", f"H{i % 4}", 0.999, "education"))
    return rows


def run_main(argv):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        mod.main(argv)
    return out.getvalue()


def load_outputs(out_dir):
    out = Path(out_dir)
    recs = {}
    for name in ("train", "val"):
        with open(out / f"{name}.jsonl") as f:
            recs[name] = [json.loads(line) for line in f if line.strip()]
    with open(out / "prep_stats.json") as f:
        stats = json.load(f)
    return recs, stats


class PerKindFloorTests(unittest.TestCase):
    def run_skewed(self, extra_argv=()):
        with tempfile.TemporaryDirectory() as tmp:
            tsv, images = write_fixture(tmp, skewed_rows())
            out_dir = Path(tmp) / "out"
            run_main(
                [
                    "--tsv", str(tsv),
                    "--image-root", str(images),
                    "--out-dir", str(out_dir),
                    "--target", "600",
                    "--val", "50",
                    *extra_argv,
                ]
            )
            return load_outputs(out_dir)

    def test_per_kind_floor_keeps_healthy_surname_fraction(self):
        # Pooled 0.95 floor (the as-run behavior) would keep only the 150
        # rows at 0.97 => 15% retained. Per-kind floors must stop at 0.85
        # for surname (kept 400 of 1000) because a higher floor could no
        # longer fill surname's share of the target.
        _, stats = self.run_skewed()
        s = stats["kinds"]["surname"]
        self.assertEqual(s["floor"], 0.85)
        self.assertEqual(s["floor_source"], "auto")
        self.assertEqual(s["kept"], 400)
        self.assertAlmostEqual(s["retained_frac"], 0.4)
        # education saturates: its floor rises to the top step harmlessly
        e = stats["kinds"]["education"]
        self.assertEqual(e["floor"], 0.95)
        self.assertEqual(e["kept"], 500)
        self.assertAlmostEqual(e["retained_frac"], 1.0)
        # and surname actually fills its share of the sample
        self.assertEqual(s["sampled"], 300)
        self.assertEqual(e["sampled"], 300)

    def test_prep_stats_bands_and_medians_match_hand_computed(self):
        _, stats = self.run_skewed()
        s = stats["kinds"]["surname"]
        self.assertEqual(s["parsed"], 1000)
        self.assertEqual(
            s["confidence"]["bands"],
            {"<0.5": 0, "0.5-0.9": 850, "0.9-0.99": 150, ">=0.99": 0, "no_conf": 0},
        )
        self.assertAlmostEqual(s["confidence"]["median"], 0.6)
        e = stats["kinds"]["education"]
        self.assertEqual(
            e["confidence"]["bands"],
            {"<0.5": 0, "0.5-0.9": 0, "0.9-0.99": 0, ">=0.99": 500, "no_conf": 0},
        )
        self.assertAlmostEqual(e["confidence"]["median"], 0.999)

    def test_provenance_ratio_matches_synthetic_mix(self):
        recs, stats = self.run_skewed()
        self.assertEqual(stats["provenance_map"]["surname"], "human")
        self.assertEqual(stats["provenance_map"]["education"], "machine")
        # train and val are reported separately and jointly account for the
        # 300 human / 300 machine sample
        for split in ("train", "val"):
            comp = stats[split]
            self.assertEqual(comp["total"], len(recs[split]))
            self.assertEqual(
                comp["provenance"]["human"] + comp["provenance"]["machine"],
                comp["total"],
            )
        human = stats["train"]["provenance"]["human"] + stats["val"]["provenance"]["human"]
        machine = (
            stats["train"]["provenance"]["machine"]
            + stats["val"]["provenance"]["machine"]
        )
        self.assertEqual(human, 300)
        self.assertEqual(machine, 300)
        self.assertEqual(stats["val"]["total"], 50)

    def test_hard_frac_reserves_below_floor_rows(self):
        recs, stats = self.run_skewed(["--hard-frac", "0.2"])
        s = stats["kinds"]["surname"]
        # 20% of surname's 300-row quota comes from below the 0.85 floor
        self.assertEqual(s["hard_sampled"], 60)
        self.assertEqual(s["sampled"], 300)
        # education has no below-floor pool (all rows at 0.999)
        self.assertEqual(stats["kinds"]["education"]["hard_sampled"], 0)
        # below-floor surname rows carry distinctive "hard*" labels
        hard = [
            r
            for r in recs["train"] + recs["val"]
            if r["kind"] == "surname" and r["text"].startswith("hard")
        ]
        self.assertEqual(len(hard), 60)

    def test_hard_frac_default_off(self):
        recs, stats = self.run_skewed()
        self.assertEqual(stats["kinds"]["surname"]["hard_sampled"], 0)
        hard = [r for r in recs["train"] + recs["val"] if r["text"].startswith("hard")]
        self.assertEqual(hard, [])

    def test_explicit_per_kind_override_beats_global(self):
        _, stats = self.run_skewed(
            ["--min-conf", "0.95", "--min-conf", "surname=0.5"]
        )
        s = stats["kinds"]["surname"]
        self.assertEqual(s["floor"], 0.5)
        self.assertEqual(s["floor_source"], "override")
        self.assertEqual(s["kept"], 1000)
        e = stats["kinds"]["education"]
        self.assertEqual(e["floor"], 0.95)
        self.assertEqual(e["floor_source"], "global")
        self.assertEqual(stats["args"]["min_conf"]["overrides"], {"surname": 0.5})
        self.assertEqual(stats["args"]["min_conf"]["global"], 0.95)

    def test_global_min_conf_backward_compatible(self):
        _, stats = self.run_skewed(["--min-conf", "0.9"])
        s = stats["kinds"]["surname"]
        self.assertEqual(s["floor_source"], "global")
        self.assertEqual(s["kept"], 150)  # only the 0.97 rows survive 0.9


class EdgeCaseTests(unittest.TestCase):
    def test_no_confidence_column_noops_floor(self):
        rows = [(f"crops/surname_{i}.png", f"lbl{i}", "surname") for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            tsv, images = write_fixture(tmp, rows, header=("image", "label", "kind"))
            out_dir = Path(tmp) / "out"
            run_main(
                ["--tsv", str(tsv), "--image-root", str(images),
                 "--out-dir", str(out_dir), "--target", "100", "--val", "2"]
            )
            recs, stats = load_outputs(out_dir)
        s = stats["kinds"]["surname"]
        self.assertIsNone(s["floor"])
        self.assertEqual(s["floor_source"], "none")
        self.assertEqual(s["kept"], 20)
        self.assertEqual(s["confidence"]["bands"]["no_conf"], 20)
        self.assertIsNone(s["confidence"]["median"])
        # the 60% per-kind cap applies even with a single kind (preserved
        # as-run behavior): 12 of 20 rows are sampled
        self.assertEqual(len(recs["train"]) + len(recs["val"]), 12)

    def test_headerless_tsv_infers_kind_from_path(self):
        rows = [(f"crops/surname_{i}.png", f"lbl{i}") for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            tsv, images = write_fixture(tmp, rows, header=None)
            out_dir = Path(tmp) / "out"
            run_main(
                ["--tsv", str(tsv), "--image-root", str(images),
                 "--out-dir", str(out_dir), "--target", "100", "--val", "1"]
            )
            recs, stats = load_outputs(out_dir)
        self.assertEqual(set(stats["kinds"]), {"surname"})
        self.assertGreater(len(recs["train"]) + len(recs["val"]), 0)
        for r in recs["train"] + recs["val"]:
            self.assertEqual(r["kind"], "surname")

    def test_val_larger_than_sample_is_graceful(self):
        rows = [(f"crops/surname_{i}.png", f"lbl{i}", 0.9, "surname") for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            tsv, images = write_fixture(tmp, rows)
            out_dir = Path(tmp) / "out"
            run_main(
                ["--tsv", str(tsv), "--image-root", str(images),
                 "--out-dir", str(out_dir), "--target", "100", "--val", "10000"]
            )
            recs, stats = load_outputs(out_dir)
        # single-kind 60% cap samples 4 of 8; --val larger than the sample
        # routes everything to val and leaves train empty, without crashing
        self.assertEqual(recs["train"], [])
        self.assertEqual(len(recs["val"]), 4)
        self.assertEqual(stats["train"]["total"], 0)
        self.assertIsNone(stats["train"]["human_frac"])

    def test_missing_images_over_5_percent_aborts(self):
        rows = [(f"missing/surname_x{i}.png", f"lbl{i}", 0.9, "surname") for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            tsv, images = write_fixture(tmp, rows)
            out_dir = Path(tmp) / "out"
            with self.assertRaises(SystemExit) as ctx:
                run_main(
                    ["--tsv", str(tsv), "--image-root", str(images),
                     "--out-dir", str(out_dir), "--target", "100", "--val", "2"]
                )
            self.assertIn("missing", str(ctx.exception.code))
            # stats are written before the abort so the miss count is
            # available for diagnosis
            with open(out_dir / "prep_stats.json") as f:
                stats = json.load(f)
            # every sampled row referenced a missing image
            self.assertGreater(stats["missing_images"], 0)
            self.assertEqual(
                stats["missing_images"], stats["kinds"]["surname"]["sampled"]
            )

    def test_default_invocation_preserves_record_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            tsv, images = write_fixture(tmp, skewed_rows())
            out_dir = Path(tmp) / "out"
            run_main(
                ["--tsv", str(tsv), "--image-root", str(images),
                 "--out-dir", str(out_dir), "--target", "200", "--val", "20"]
            )
            recs, _ = load_outputs(out_dir)
        for r in recs["train"] + recs["val"]:
            self.assertEqual(set(r), {"image", "text", "kind"})
            self.assertTrue(Path(r["image"]).is_absolute())


class HelperTests(unittest.TestCase):
    def test_parse_min_conf_args(self):
        g, ov = mod.parse_min_conf_args(["0.9", "surname=0.5", "education=0.99"])
        self.assertEqual(g, 0.9)
        self.assertEqual(ov, {"surname": 0.5, "education": 0.99})
        self.assertEqual(mod.parse_min_conf_args(None), (None, {}))
        with self.assertRaises(ValueError):
            mod.parse_min_conf_args(["surname=abc"])
        with self.assertRaises(ValueError):
            mod.parse_min_conf_args(["notafloat"])

    def test_provenance_mapping_per_census_hwr_s5(self):
        for kind in ("surname", "given", "name", "given_name", "birth_date"):
            self.assertEqual(mod.provenance_for_kind(kind), "human", kind)
        for kind in ("edu", "education", "occ", "occupation", "ind", "industry"):
            self.assertEqual(mod.provenance_for_kind(kind), "machine", kind)
        self.assertEqual(mod.provenance_for_kind("unknown"), "unknown")

    def test_allocate_quotas_respects_cap_and_availability(self):
        q = mod.allocate_quotas(100, {"a": 500, "b": 30}, cap=60)
        self.assertEqual(q["b"], 30)  # availability-bound
        self.assertEqual(q["a"], 60)  # cap-bound
        q = mod.allocate_quotas(100, {"a": 500, "b": 500}, cap=60)
        self.assertEqual(q, {"a": 50, "b": 50})

    def test_infer_kind(self):
        self.assertEqual(mod.infer_kind("crops/surname_1.png"), "surname")
        self.assertEqual(mod.infer_kind("crops/edu_1.png"), "edu")
        self.assertEqual(mod.infer_kind("crops/mystery.png"), "unknown")


if __name__ == "__main__":
    unittest.main()
