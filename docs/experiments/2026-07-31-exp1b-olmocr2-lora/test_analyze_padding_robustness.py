#!/usr/bin/env python3
"""Offline unit tests for analyze_padding_robustness.py (censusapi#69).

Stdlib ``unittest`` only, matching the scripts/test_*.py convention (#70/#71).
All fixtures are small synthetic dicts -- the real eval JSONs are NOT required
for these tests to pass.

    python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/test_analyze_padding_robustness.py
    python3 -m unittest discover \
        -s docs/experiments/2026-07-31-exp1b-olmocr2-lora -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analyze_padding_robustness as mod  # noqa: E402


def rec(image="a.jpg", truth="smith", pred="smith", edit=0):
    return {"image": image, "truth": truth, "pred": pred, "edit": edit}


class ClassifyTests(unittest.TestCase):
    def test_empty_string(self):
        self.assertEqual(mod.classify(rec(pred="", edit=5)), "empty")

    def test_whitespace_only_is_empty(self):
        # harness strips preds before storing, but the classifier must not
        # depend on that -- whitespace-only counts as empty output.
        self.assertEqual(mod.classify(rec(pred="  \n ", edit=5)), "empty")

    def test_exact(self):
        self.assertEqual(mod.classify(rec(pred="smith", edit=0)), "exact")

    def test_near_miss(self):
        self.assertEqual(mod.classify(rec(pred="smith", edit=1)), "near_miss")

    def test_truncated_prefix(self):
        r = rec(truth="donahue", pred="dona", edit=3)
        self.assertEqual(mod.classify(r), "truncated_prefix")

    def test_prefix_check_uses_harness_norm(self):
        # 'Private, Home' normalizes to 'private home'; 'Private' is a prefix.
        r = rec(truth="Private, Home", pred="Private", edit=5)
        self.assertEqual(mod.classify(r), "truncated_prefix")

    def test_corrupted(self):
        self.assertEqual(mod.classify(rec(pred="jones", edit=4)), "corrupted")

    def test_empty_but_kept_only_on_short_truths(self):
        kept = mod.empty_but_kept([
            rec(truth="0", pred="", edit=1),      # 1-char truth: artifact keep
            rec(truth="smith", pred="", edit=5),  # normal empty loss
            rec(truth="0", pred="0", edit=0),     # exact, not empty
        ])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["truth"], "0")


class ShortTruthTests(unittest.TestCase):
    """The <=1-char truth population backing the empty-but-kept artifact."""

    def test_counts_truths_of_normalized_length_le_1(self):
        images = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
        arm = {
            "a.jpg": rec(image="a.jpg", truth="0"),        # 1 char
            "b.jpg": rec(image="b.jpg", truth="smith"),    # 5 chars
            "c.jpg": rec(image="c.jpg", truth="(X)"),      # normalizes to ''
            "d.jpg": rec(image="d.jpg", truth="8."),       # norm strips '.'
        }
        self.assertEqual(mod.short_truth_images(images, {"arm": arm}),
                         ["a.jpg", "c.jpg", "d.jpg"])

    def test_max_len_is_configurable(self):
        images = ["a.jpg", "b.jpg"]
        arm = {"a.jpg": rec(image="a.jpg", truth="ab"),
               "b.jpg": rec(image="b.jpg", truth="abc")}
        self.assertEqual(mod.short_truth_images(images, {"arm": arm}), [])
        self.assertEqual(mod.short_truth_images(images, {"arm": arm}, max_len=2),
                         ["a.jpg"])

    def test_agreeing_arms_are_not_double_counted(self):
        images = ["a.jpg"]
        per_arm = {"left": {"a.jpg": rec(truth="0", pred="0", edit=0)},
                   "right": {"a.jpg": rec(truth="0", pred="", edit=1)}}
        self.assertEqual(mod.short_truth_images(images, per_arm), ["a.jpg"])

    def test_fails_loudly_when_arms_disagree_on_truth(self):
        images = ["a.jpg"]
        per_arm = {"left": {"a.jpg": rec(truth="0")},
                   "right": {"a.jpg": rec(truth="smith")}}
        with self.assertRaises(ValueError):
            mod.short_truth_images(images, per_arm)

    def test_every_empty_but_kept_record_is_a_short_truth(self):
        # the artifact is by construction a subset of the <=1-char pool
        images = ["a.jpg", "b.jpg", "c.jpg"]
        arm = {
            "a.jpg": rec(image="a.jpg", truth="0", pred="", edit=1),   # artifact
            "b.jpg": rec(image="b.jpg", truth="smith", pred="", edit=5),
            "c.jpg": rec(image="c.jpg", truth="0", pred="0", edit=0),
        }
        short = set(mod.short_truth_images(images, {"arm": arm}))
        artifacts = {r["image"] for r in mod.empty_but_kept(list(arm.values()))}
        self.assertEqual(artifacts, {"a.jpg"})
        self.assertTrue(artifacts <= short)


class X2MetricTests(unittest.TestCase):
    def test_strict_keep_requires_nonempty(self):
        # ordinary keeps count ...
        self.assertTrue(mod.strict_keep(rec(pred="smith", edit=0)))
        self.assertTrue(mod.strict_keep(rec(pred="smiht", edit=1)))
        # ... but the empty-but-kept artifact (1-char truth) does not
        self.assertFalse(mod.strict_keep(rec(truth="0", pred="", edit=1)))
        # and ordinary losses stay losses
        self.assertFalse(mod.strict_keep(rec(pred="jones", edit=4)))
        self.assertFalse(mod.strict_keep(rec(pred="", edit=5)))

    def test_x2_delta_counts_and_percentage_points(self):
        left = [rec(edit=0), rec(edit=1), rec(edit=0), rec(edit=3)]   # 3 strict
        right = [rec(pred="", edit=5), rec(edit=0),                   # 1 strict keep,
                 rec(truth="0", pred="", edit=1), rec(edit=4)]        # 1 artifact keep
        d = mod.x2_delta(left, right)
        self.assertEqual(d["n"], 4)
        self.assertEqual(d["left_strict"], 3)
        self.assertEqual(d["right_strict"], 1)   # artifact keep excluded
        self.assertEqual(d["delta"], -2)
        self.assertAlmostEqual(d["delta_pp"], -50.0)

    def test_x2_delta_zero_for_robust_arm(self):
        recs = [rec(edit=0), rec(edit=1)]
        d = mod.x2_delta(recs, list(recs))
        self.assertEqual(d["delta"], 0)
        self.assertAlmostEqual(d["delta_pp"], 0.0)

    def test_x2_delta_size_mismatch_raises(self):
        with self.assertRaises(ValueError):
            mod.x2_delta([rec()], [rec(), rec()])


class JoinTests(unittest.TestCase):
    def test_join_happy_path_preserves_reference_order(self):
        arms = {
            "a": {"b1": [rec(image="x.jpg"), rec(image="y.jpg")]},
            "b": {"b1": [rec(image="y.jpg"), rec(image="x.jpg")]},  # reordered ok
        }
        images, per_arm = mod.join_items(arms, "b1")
        self.assertEqual(images, ["x.jpg", "y.jpg"])
        self.assertEqual(set(per_arm), {"a", "b"})
        self.assertEqual(per_arm["b"]["y.jpg"]["image"], "y.jpg")

    def test_join_skips_arms_lacking_the_benchmark(self):
        # diag files legitimately lack census_hwr_test
        arms = {
            "a": {"b1": [rec(image="x.jpg")]},
            "diag": {"other": [rec(image="x.jpg")]},
        }
        images, per_arm = mod.join_items(arms, "b1")
        self.assertEqual(list(per_arm), ["a"])

    def test_join_fails_loudly_on_missing_item(self):
        arms = {
            "a": {"b1": [rec(image="x.jpg"), rec(image="y.jpg")]},
            "b": {"b1": [rec(image="x.jpg")]},
        }
        with self.assertRaises(ValueError):
            mod.join_items(arms, "b1")

    def test_join_fails_loudly_on_extra_item(self):
        arms = {
            "a": {"b1": [rec(image="x.jpg")]},
            "b": {"b1": [rec(image="x.jpg"), rec(image="z.jpg")]},
        }
        with self.assertRaises(ValueError):
            mod.join_items(arms, "b1")

    def test_join_fails_loudly_on_duplicate_keys(self):
        arms = {"a": {"b1": [rec(image="x.jpg"), rec(image="x.jpg")]}}
        with self.assertRaises(ValueError):
            mod.join_items(arms, "b1")

    def test_join_fails_when_no_arm_has_benchmark(self):
        with self.assertRaises(ValueError):
            mod.join_items({"a": {"b1": []}}, "nope")


class CrosstabTests(unittest.TestCase):
    def test_all_four_cells(self):
        images = ["1", "2", "3", "4"]
        a = {"1": rec(edit=0), "2": rec(edit=0), "3": rec(edit=5), "4": rec(edit=5)}
        b = {"1": rec(edit=1), "2": rec(edit=4), "3": rec(edit=0), "4": rec(edit=2)}
        ct = mod.crosstab(images, a, b)
        self.assertEqual(ct["both_keep"], ["1"])
        self.assertEqual(ct["a_only"], ["2"])
        self.assertEqual(ct["b_only"], ["3"])
        self.assertEqual(ct["neither"], ["4"])


class StatsTests(unittest.TestCase):
    def test_point_biserial_matches_hand_computed_pearson(self):
        flags = [1, 1, 0, 0]
        values = [1.0, 2.0, 3.0, 4.0]
        # Pearson r of these vectors is -0.8944271909999159
        self.assertAlmostEqual(mod.point_biserial(flags, values),
                               -0.8944271909999159, places=12)

    def test_point_biserial_zero_variance_raises(self):
        with self.assertRaises(ValueError):
            mod.point_biserial([1, 1, 1], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            mod.point_biserial([1, 0, 1], [2.0, 2.0, 2.0])

    def test_rankdata_averages_ties(self):
        self.assertEqual(mod.rankdata([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])

    def test_mann_whitney_direction_and_effect_size(self):
        # xs strictly below ys: U1 = 0, rank-biserial = -1
        out = mod.mann_whitney([1, 2], [10, 11, 12])
        self.assertEqual(out["U"], 0.0)
        self.assertAlmostEqual(out["rank_biserial"], -1.0)
        self.assertLess(out["z"], 0)
        self.assertGreater(out["p"], 0)
        self.assertLessEqual(out["p"], 1.0)

    def test_mann_whitney_symmetric_center(self):
        out = mod.mann_whitney([1, 4], [2, 3])
        self.assertAlmostEqual(out["U"], 2.0)          # mu = 2 -> z = 0
        self.assertAlmostEqual(out["z"], 0.0)
        self.assertAlmostEqual(out["p"], 1.0)

    def test_mann_whitney_all_tied_raises(self):
        with self.assertRaises(ValueError):
            mod.mann_whitney([5, 5], [5, 5, 5])


class FieldTests(unittest.TestCase):
    def test_snippets_are_surnames(self):
        self.assertEqual(mod.field_of("004952479_00034_23.jpg", "snippets"),
                         "surname")

    def test_cells_field_from_filename(self):
        self.assertEqual(mod.field_of("L42C7_name.jpg", "cells"), "name")
        self.assertEqual(
            mod.field_of("L42C3_household_visitation_number.jpg", "cells"),
            "household_visitation_number")

    def test_census_surname_style(self):
        self.assertEqual(
            mod.field_of("004952071_00283_9.jpg", "census_hwr_test"), "surname")

    def test_census_1940_fields(self):
        self.assertEqual(
            mod.field_of("m-t0627-00084-00599_edu_row_15.jpg", "census_hwr_test"),
            "edu")
        self.assertEqual(
            mod.field_of("m-t0627-00039-00113_occ_row_23.jpg", "census_hwr_test"),
            "occ")
        self.assertEqual(
            mod.field_of("m-t0627-00097-00540_ind_row_34.jpg", "census_hwr_test"),
            "ind")

    def test_unknown_pattern(self):
        self.assertEqual(mod.field_of("weird.png", "census_hwr_test"), "unknown")


class BatchProfileTests(unittest.TestCase):
    def test_batches_partition_in_order(self):
        recs = ([rec(pred="", edit=5)] * 3 + [rec()] * 29    # batch 1: 3 empties
                + [rec(pred="", edit=5)] * 2)                 # batch 2 (partial): 2
        self.assertEqual(mod.batch_empty_profile(recs, batch_size=32), [3, 2])


class NormAndKeepTests(unittest.TestCase):
    def test_norm_matches_harness(self):
        # same behavior as eval_exp1b_v2.py::norm
        self.assertEqual(mod.norm("Zollinger, Lee W"), "zollinger lee w")
        self.assertEqual(mod.norm("  Smith.  "), "smith")
        self.assertEqual(mod.norm("(X)"), "")

    def test_keep_is_edit_le_1(self):
        self.assertTrue(mod.keep(rec(edit=0)))
        self.assertTrue(mod.keep(rec(edit=1)))
        self.assertFalse(mod.keep(rec(edit=2)))


class LoadArmsTests(unittest.TestCase):
    def test_load_arms_reads_all_specs_from_synthetic_dir(self):
        bench = {"n": 1, "exact": 1, "near": 1, "protocol": "generic",
                 "details": [rec()]}
        with tempfile.TemporaryDirectory() as td:
            files = {}
            for _label, _m, _p, fname, key in mod.ARM_SPECS:
                files.setdefault(fname, {})[key] = {"snippets": bench}
            for fname, payload in files.items():
                with open(os.path.join(td, fname), "w") as fh:
                    json.dump(payload, fh)
            arms = mod.load_arms(td)
        self.assertEqual(set(arms), {s[0] for s in mod.ARM_SPECS})
        self.assertEqual(arms["exp1b/right"]["snippets"][0]["truth"], "smith")


class ArmSpecTests(unittest.TestCase):
    def test_mapping_derives_label_from_model_and_padding(self):
        spec = mod.normalize_arm_spec(
            {"model": "x9", "padding": "left", "path": "e.json", "key": "k"})
        self.assertEqual(spec, ("x9/left", "x9", "left", "e.json", "k"))

    def test_mapping_explicit_label_wins(self):
        spec = mod.normalize_arm_spec(
            {"label": "L", "model": "x9", "padding": "right",
             "path": "e.json", "key": "k"})
        self.assertEqual(spec[0], "L")

    def test_relative_path_resolves_against_base_dir(self):
        spec = mod.normalize_arm_spec(
            {"model": "x9", "padding": "left", "path": "e.json", "key": "k"},
            base_dir="/tmp/x9")
        self.assertEqual(spec[3], os.path.join("/tmp", "x9", "e.json"))

    def test_absolute_path_is_kept_verbatim(self):
        abs_path = os.path.join(os.sep, "data", "e.json")
        spec = mod.normalize_arm_spec(
            {"model": "x9", "padding": "left", "path": abs_path, "key": "k"},
            base_dir="/tmp/x9")
        self.assertEqual(spec[3], abs_path)

    def test_sequence_form_accepted(self):
        spec = mod.normalize_arm_spec(("L", "x9", "right", "e.json", "k"))
        self.assertEqual(spec, ("L", "x9", "right", "e.json", "k"))

    def test_every_base_spec_normalizes_unchanged(self):
        for spec in mod.BASE_ARM_SPECS:
            self.assertEqual(mod.normalize_arm_spec(spec), spec)

    def test_rejects_bad_padding_side(self):
        with self.assertRaises(ValueError):
            mod.normalize_arm_spec(
                {"model": "x9", "padding": "middle", "path": "e.json", "key": "k"})

    def test_rejects_missing_required_field(self):
        with self.assertRaises(ValueError):
            mod.normalize_arm_spec({"model": "x9", "padding": "left", "key": "k"})

    def test_rejects_unknown_field(self):
        with self.assertRaises(ValueError):
            mod.normalize_arm_spec({"model": "x9", "padding": "left",
                                    "path": "e.json", "key": "k", "epoch": 1})

    def test_rejects_wrong_length_sequence(self):
        with self.assertRaises(ValueError):
            mod.normalize_arm_spec(("L", "x9", "left", "e.json"))

    def test_rejects_empty_string_field(self):
        with self.assertRaises(ValueError):
            mod.normalize_arm_spec(
                {"model": "x9", "padding": "left", "path": "", "key": "k"})


class ArmIndexTests(unittest.TestCase):
    def test_arm_index_first_spec_wins(self):
        index = mod.arm_index(mod.BASE_ARM_SPECS)
        # base/left precedes the replication arm base/left-diag
        self.assertEqual(index[("base", "left")], "base/left")
        self.assertEqual(index[("exp1b", "left")], "exp1b/left")

    def test_paired_models_skips_single_sided_arms(self):
        # ckpt4500/ckpt6000 were only ever scored right-padded
        self.assertEqual(mod.paired_models(mod.BASE_ARM_SPECS),
                         ["exp1", "exp1b", "base"])

    def test_common_dir_none_when_dirs_differ(self):
        specs = [("a", "m", "left", "/x/1.json", "k"),
                 ("b", "m", "right", "/y/2.json", "k")]
        self.assertIsNone(mod.common_dir(specs))
        self.assertEqual(mod.common_dir(specs[:1]), "/x")


class RegisterArmsTests(unittest.TestCase):
    def tearDown(self):
        mod.reset_arms()

    def test_register_appends_to_live_table(self):
        added = mod.register_arms(
            [{"model": "x9", "padding": "left", "path": "e.json", "key": "k"}])
        self.assertEqual(added[0][0], "x9/left")
        self.assertEqual(mod.ARM_SPECS[-1], added[0])
        self.assertEqual(len(mod.ARM_SPECS), len(mod.BASE_ARM_SPECS) + 1)

    def test_register_leaves_base_specs_untouched(self):
        before = list(mod.BASE_ARM_SPECS)
        mod.register_arms([("L", "x9", "left", "e.json", "k")])
        self.assertEqual(mod.BASE_ARM_SPECS, before)

    def test_register_rejects_duplicate_label(self):
        with self.assertRaises(ValueError):
            mod.register_arms([("exp1b/left", "x9", "left", "e.json", "k")])
        self.assertEqual(len(mod.ARM_SPECS), len(mod.BASE_ARM_SPECS))

    def test_register_rejects_duplicate_within_one_call(self):
        with self.assertRaises(ValueError):
            mod.register_arms([("L", "x9", "left", "a.json", "k"),
                               ("L", "x9", "right", "b.json", "k")])

    def test_register_is_atomic_on_invalid_spec(self):
        with self.assertRaises(ValueError):
            mod.register_arms([("ok", "x9", "left", "a.json", "k"),
                               ("bad", "x9", "sideways", "b.json", "k")])
        self.assertEqual(mod.ARM_SPECS, list(mod.BASE_ARM_SPECS))

    def test_reset_arms_restores_base_table(self):
        mod.register_arms([("L", "x9", "left", "e.json", "k")])
        mod.reset_arms()
        self.assertEqual(mod.ARM_SPECS, list(mod.BASE_ARM_SPECS))
        self.assertEqual(mod.EXTENSION_GROUPS, [])

    def test_load_arms_reads_a_registered_extension_arm(self):
        bench = {"n": 1, "exact": 1, "near": 1, "protocol": "generic",
                 "details": [rec(pred="jones", edit=4)]}
        with tempfile.TemporaryDirectory() as td:
            ext_dir = os.path.join(td, "elsewhere")
            os.makedirs(ext_dir)
            with open(os.path.join(ext_dir, "ext.json"), "w") as fh:
                json.dump({"x9_generic": {"snippets": bench}}, fh)
            mod.register_arms(
                [{"model": "x9", "padding": "left", "path": "ext.json",
                  "key": "x9_generic"}], base_dir=ext_dir)
            # the report directory holds none of the extension files: the
            # absolute path resolved at registration time is what is opened.
            arms = mod.load_arms(td, specs=mod.ARM_SPECS[len(mod.BASE_ARM_SPECS):])
        self.assertEqual(list(arms), ["x9/left"])
        self.assertEqual(arms["x9/left"]["snippets"][0]["pred"], "jones")


def _bench(details):
    return {"n": len(details), "exact": 0, "near": 0, "protocol": "generic",
            "details": details}


def write_manifest(directory, arms, group=None, name="arms.json"):
    payload = {"arms": arms}
    if group is not None:
        payload["group"] = group
    path = os.path.join(directory, name)
    with open(path, "w") as fh:
        json.dump(payload, fh)
    return path


class ManifestTests(unittest.TestCase):
    def tearDown(self):
        mod.reset_arms()

    def test_manifest_paths_resolve_relative_to_the_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_manifest(td, [{"model": "x9", "padding": "left",
                                        "path": "e.json", "key": "k"}],
                                  group="X9 run")
            group, specs = mod.load_arm_manifest(path)
        self.assertEqual(group, "X9 run")
        self.assertEqual(specs[0][3], os.path.join(td, "e.json"))

    def test_manifest_group_defaults_to_filename(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_manifest(td, [{"model": "x9", "padding": "left",
                                        "path": "e.json", "key": "k"}])
            group, _specs = mod.load_arm_manifest(path)
        self.assertEqual(group, "arms.json")

    def test_manifest_requires_an_arms_list(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bad.json")
            with open(path, "w") as fh:
                json.dump({"group": "X9"}, fh)
            with self.assertRaises(ValueError):
                mod.load_arm_manifest(path)

    def test_manifest_rejects_empty_arms_list(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_manifest(td, [])
            with self.assertRaises(ValueError):
                mod.load_arm_manifest(path)

    def test_register_manifest_records_an_extension_group(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_manifest(td, [{"model": "x9", "padding": "left",
                                        "path": "e.json", "key": "k"}],
                                  group="X9 run")
            mod.register_manifest(path)
        self.assertEqual([g for g, _s in mod.EXTENSION_GROUPS], ["X9 run"])
        self.assertIn("x9/left", [s[0] for s in mod.ARM_SPECS])


class ExtensionReportTests(unittest.TestCase):
    """End-to-end: manifest -> register -> load -> join -> section 10."""

    def tearDown(self):
        mod.reset_arms()

    @staticmethod
    def _fixture_dir(td, ext_details):
        """Synthetic base JSONs + one two-sided extension adapter."""
        images = ["a.jpg", "b.jpg"]
        base_details = [rec(image=i) for i in images]
        files = {}
        for _label, _m, _p, fname, key in mod.BASE_ARM_SPECS:
            files.setdefault(fname, {})[key] = {
                b: _bench(list(base_details)) for b in mod.BENCHMARKS}
        for fname, payload in files.items():
            with open(os.path.join(td, fname), "w") as fh:
                json.dump(payload, fh)
        ext_dir = os.path.join(td, "ext-run")
        os.makedirs(ext_dir)
        for side, details in ext_details.items():
            with open(os.path.join(ext_dir, f"ext_{side}.json"), "w") as fh:
                json.dump({"ext_generic": {b: _bench(list(details))
                                           for b in mod.BENCHMARKS}}, fh)
        return write_manifest(
            ext_dir,
            [{"model": "ext", "padding": side, "path": f"ext_{side}.json",
              "key": "ext_generic"} for side in ("left", "right")],
            group="EXT group")

    def test_section_10_renders_extension_arms_and_reference_rows(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = self._fixture_dir(td, {
                "left": [rec(image="a.jpg"), rec(image="b.jpg")],
                # right-pad: one empty prediction => one strict-keep lost
                "right": [rec(image="a.jpg"),
                          rec(image="b.jpg", pred="", edit=5)],
            })
            mod.register_manifest(manifest)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.extension_report(td)
        out = buf.getvalue()
        self.assertIn("10. Registered extension arms", out)
        self.assertIn("### EXT group", out)
        # keep table rows carry the bare filenames of the manifest's directory
        self.assertIn("| ext | right | ext_right.json |", out)
        # X2 delta row: 2 items, one lost right-padded => -50.0 pp everywhere
        self.assertIn("| ext | -50.0 | -50.0 | -50.0 | 1 (50.0%) |", out)
        # the base adapters appear as reference rows (all arms identical here)
        self.assertIn("| exp1b | +0.0 | +0.0 | +0.0 |", out)

    def test_no_extension_groups_prints_nothing(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.report_extension_arms("/nonexistent", {}, {})
        self.assertEqual(buf.getvalue(), "")


class X3ManifestTests(unittest.TestCase):
    """The committed X3 manifest is the extension path's real consumer."""

    MANIFEST = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "2026-08-02-exp2-x3-olmocr2-lora", "x3_arms.json")

    def tearDown(self):
        mod.reset_arms()

    def test_manifest_declares_four_two_sided_adapters(self):
        if not os.path.exists(self.MANIFEST):
            self.skipTest("x3_arms.json not present")
        _group, specs = mod.load_arm_manifest(self.MANIFEST)
        self.assertEqual(len(specs), 8)
        self.assertEqual(mod.paired_models(specs),
                         ["x3-ckpt2000", "x3-ckpt4000", "x3-best", "x3-last"])

    def test_manifest_arm_files_exist_and_hold_their_key(self):
        if not os.path.exists(self.MANIFEST):
            self.skipTest("x3_arms.json not present")
        _group, specs = mod.load_arm_manifest(self.MANIFEST)
        for label, _model, _pad, path, key in specs:
            self.assertTrue(os.path.exists(path), f"{label}: missing {path}")
            with open(path) as fh:
                data = json.load(fh)
            self.assertIn(key, data, f"{label}: {key} not in {path}")

    def test_manifest_registers_without_colliding_with_base_labels(self):
        if not os.path.exists(self.MANIFEST):
            self.skipTest("x3_arms.json not present")
        mod.register_manifest(self.MANIFEST)
        labels = [s[0] for s in mod.ARM_SPECS]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(len(labels), len(mod.BASE_ARM_SPECS) + 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
