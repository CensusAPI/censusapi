#!/usr/bin/env python3
"""Offline unit tests for scripts/train_hwr_lora.py.

Stdlib ``unittest`` only — ``transformers``/``peft``/``torch`` live only on
remote GPU instances (censusapi#61), so these tests cover the dependency-free
config-assembly surface: TrainingArguments kwargs (best-checkpoint retention),
the save/eval step-compatibility constraint, explicit best-vs-last output
naming, and the adapters manifest.

    python3 scripts/test_train_hwr_lora.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_hwr_lora as mod  # noqa: E402


class TrainingKwargsTests(unittest.TestCase):
    def test_best_checkpoint_retention_contract(self):
        # The censusapi#61 fix: best checkpoint tracked, reloaded at end, and
        # exempt from rotation; rotation depth raised above the as-run 2.
        kw = mod.build_training_kwargs("/runs/x")
        self.assertTrue(kw["load_best_model_at_end"])
        self.assertEqual(kw["metric_for_best_model"], "eval_loss")
        self.assertFalse(kw["greater_is_better"])
        self.assertGreater(kw["save_total_limit"], 2)
        self.assertEqual(kw["save_total_limit"], mod.DEFAULT_SAVE_TOTAL_LIMIT)

    def test_save_eval_compatibility_defaults(self):
        # load_best_model_at_end hard-requires save_strategy == eval_strategy
        # and save_steps a multiple of eval_steps.
        kw = mod.build_training_kwargs("/runs/x")
        self.assertEqual(kw["save_strategy"], kw["eval_strategy"])
        self.assertEqual(kw["eval_strategy"], "steps")
        self.assertGreater(kw["save_steps"], 0)
        self.assertEqual(kw["save_steps"] % kw["eval_steps"], 0)
        self.assertEqual(kw["output_dir"], "/runs/x")

    def test_save_steps_multiple_of_eval_steps_enforced(self):
        # exact multiple: fine
        kw = mod.build_training_kwargs("/runs/x", eval_steps=500, save_steps=1000)
        self.assertEqual(kw["save_steps"], 1000)
        # non-multiple: rejected up front, not at Trainer construction on GPU
        with self.assertRaises(ValueError):
            mod.build_training_kwargs("/runs/x", eval_steps=500, save_steps=750)
        # non-positive: rejected
        with self.assertRaises(ValueError):
            mod.build_training_kwargs("/runs/x", eval_steps=0, save_steps=500)
        with self.assertRaises(ValueError):
            mod.build_training_kwargs("/runs/x", eval_steps=500, save_steps=0)

    def test_save_total_limit_configurable_but_floored(self):
        self.assertEqual(
            mod.build_training_kwargs("/runs/x", save_total_limit=3)["save_total_limit"],
            3)
        for too_low in (1, 0, -1):
            with self.assertRaises(ValueError):
                mod.build_training_kwargs("/runs/x", save_total_limit=too_low)

    def test_mismatched_strategies_rejected(self):
        with self.assertRaises(ValueError):
            mod.build_training_kwargs("/runs/x", save_strategy="epoch")
        with self.assertRaises(ValueError):
            mod.build_training_kwargs("/runs/x", eval_strategy="epoch")

    def test_overrides_pass_through(self):
        kw = mod.build_training_kwargs("/runs/x", num_train_epochs=1,
                                       learning_rate=5e-5)
        self.assertEqual(kw["num_train_epochs"], 1)
        self.assertEqual(kw["learning_rate"], 5e-5)


class LoraKwargsTests(unittest.TestCase):
    def test_defaults_match_exp1b_recipe(self):
        kw = mod.build_lora_kwargs()
        self.assertEqual(kw["r"], 32)
        self.assertEqual(kw["lora_alpha"], 64)
        self.assertEqual(kw["task_type"], "CAUSAL_LM")
        # LoRA targets exist only in the LLM half (vision tower stays frozen)
        self.assertIn("q_proj", kw["target_modules"])
        self.assertIn("down_proj", kw["target_modules"])

    def test_overrides(self):
        self.assertEqual(mod.build_lora_kwargs(r=16)["r"], 16)


class OutputNamingTests(unittest.TestCase):
    def test_explicit_distinct_names_no_final_alias(self):
        out = mod.output_dirs("/runs/x")
        self.assertEqual(out["best"], "/runs/x/best")
        self.assertEqual(out["last"], "/runs/x/last")
        self.assertEqual(out["manifest"], "/runs/x/adapters_manifest.json")
        self.assertEqual(out["sha256_manifest"], "/runs/x/artifacts.sha256")
        self.assertNotEqual(out["best"], out["last"])
        self.assertNotIn("final", json.dumps(out))

    def test_checkpoint_step_parsing(self):
        self.assertEqual(mod.checkpoint_step("/runs/x/checkpoint-4500"), 4500)
        self.assertEqual(mod.checkpoint_step("checkpoint-500"), 500)
        self.assertIsNone(mod.checkpoint_step("/runs/x/best"))
        self.assertIsNone(mod.checkpoint_step("checkpoint-"))
        self.assertIsNone(mod.checkpoint_step("checkpoint-4500-old"))
        self.assertIsNone(mod.checkpoint_step(None))

    def test_latest_checkpoint_numeric_not_lexicographic(self):
        with tempfile.TemporaryDirectory() as tmp:
            for step in (500, 1000, 4500, 950):
                (Path(tmp) / f"checkpoint-{step}").mkdir()
            (Path(tmp) / "checkpoint-junk").mkdir()  # ignored: no step number
            Path(tmp, "checkpoint-9999").touch()  # ignored: not a directory
            # lexicographic max would be checkpoint-junk or checkpoint-950
            self.assertEqual(
                mod.latest_checkpoint(tmp), str(Path(tmp) / "checkpoint-4500"))

    def test_latest_checkpoint_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(mod.latest_checkpoint(tmp))

    def test_select_adapter_files_drops_training_state(self):
        names = ["adapter_model.safetensors", "adapter_config.json",
                 "optimizer.pt", "scheduler.pt", "scaler.pt",
                 "rng_state.pth", "rng_state_0.pth",
                 "trainer_state.json", "README.md"]
        kept = mod.select_adapter_files(names)
        self.assertIn("adapter_model.safetensors", kept)
        self.assertIn("adapter_config.json", kept)
        self.assertIn("trainer_state.json", kept)
        self.assertNotIn("optimizer.pt", kept)
        self.assertNotIn("scheduler.pt", kept)
        self.assertNotIn("scaler.pt", kept)
        self.assertNotIn("rng_state.pth", kept)
        self.assertNotIn("rng_state_0.pth", kept)


class ManifestTests(unittest.TestCase):
    def make_manifest(self, best="/runs/x/checkpoint-4500",
                      last="/runs/x/checkpoint-7750"):
        return mod.build_manifest(
            metric_for_best_model="eval_loss",
            best_metric=0.0207,
            best_model_checkpoint=best,
            trainer_final_step=7750,
            last_checkpoint=last,
            outputs=mod.output_dirs("/runs/x"))

    def test_manifest_names_steps_not_aliases(self):
        m = self.make_manifest()
        self.assertEqual(m["outputs"]["best"]["global_step"], 4500)
        self.assertEqual(m["outputs"]["best"]["metric_value"], 0.0207)
        self.assertEqual(m["outputs"]["best"]["source_checkpoint"],
                         "/runs/x/checkpoint-4500")
        self.assertEqual(m["outputs"]["last"]["global_step"], 7750)
        self.assertEqual(m["trainer_final_step"], 7750)
        self.assertIs(m["best_is_last"], False)
        self.assertEqual(m["metric_for_best_model"], "eval_loss")

    def test_manifest_best_is_last_when_steps_match(self):
        m = self.make_manifest(best="/runs/x/checkpoint-7750")
        self.assertIs(m["best_is_last"], True)

    def test_manifest_handles_missing_checkpoints(self):
        m = self.make_manifest(best=None, last=None)
        self.assertIsNone(m["outputs"]["best"]["global_step"])
        self.assertIsNone(m["outputs"]["last"]["global_step"])
        self.assertIsNone(m["best_is_last"])

    def test_manifest_carries_issue62_caveat(self):
        m = self.make_manifest()
        self.assertEqual(m["caveat"], mod.EVAL_LOSS_CAVEAT)
        self.assertIn("censusapi#62", m["caveat"])
        self.assertIn("distribution-relative", m["caveat"])

    def test_manifest_references_sha256_manifest_path(self):
        # censusapi#86: adapters_manifest.json must name the SHA-256 manifest
        # so run records and downstream tooling can discover it from the
        # manifest they already read.
        m = self.make_manifest()
        self.assertEqual(m["sha256_manifest"], "artifacts.sha256")

    def test_write_manifest_round_trips(self):
        m = self.make_manifest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapters_manifest.json"
            mod.write_manifest(path, m)
            with open(path) as f:
                self.assertEqual(json.load(f), m)


class SnapshotLastAdapterTests(unittest.TestCase):
    def test_copies_adapter_files_from_newest_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            for step, tag in ((500, "old"), (4500, "new")):
                ckpt = Path(tmp) / f"checkpoint-{step}"
                ckpt.mkdir()
                (ckpt / "adapter_model.safetensors").write_text(tag)
                (ckpt / "adapter_config.json").write_text("{}")
                (ckpt / "optimizer.pt").write_text("state")
                (ckpt / "rng_state.pth").write_text("rng")
            last_dir = Path(tmp) / "last"
            src = mod.snapshot_last_adapter(tmp, last_dir)
            self.assertEqual(src, str(Path(tmp) / "checkpoint-4500"))
            self.assertEqual(
                (last_dir / "adapter_model.safetensors").read_text(), "new")
            self.assertTrue((last_dir / "adapter_config.json").exists())
            self.assertFalse((last_dir / "optimizer.pt").exists())
            self.assertFalse((last_dir / "rng_state.pth").exists())

    def test_no_checkpoints_is_graceful(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(
                mod.snapshot_last_adapter(tmp, Path(tmp) / "last"))
            self.assertFalse((Path(tmp) / "last").exists())


class ArtifactHashesTests(unittest.TestCase):
    """censusapi#86: artifacts.sha256 must cover every artifact class the
    sync-before-terminate checklist (docs/lessons-learned.md #1, step 2)
    names, with no class silently excluded.
    """

    def _make_fixture(self, tmp, *, keep_checkpoints=(2000, 4000),
                      top_level_trainer_state=False):
        out = Path(tmp)
        (out / "best").mkdir()
        (out / "best" / "adapter_model.safetensors").write_bytes(b"best-weights")
        (out / "best" / "adapter_config.json").write_text('{"r": 32}')
        (out / "last").mkdir()
        (out / "last" / "adapter_model.safetensors").write_bytes(b"last-weights")
        (out / "last" / "trainer_state.json").write_text('{"global_step": 7750}')
        for step in keep_checkpoints:
            ckpt = out / f"KEEP-checkpoint-{step}"
            ckpt.mkdir()
            (ckpt / "adapter_model.safetensors").write_bytes(f"keep-{step}".encode())
        if top_level_trainer_state:
            (out / "trainer_state.json").write_text('{"global_step": 7750}')
        return out

    def test_known_fixture_digests_match_hashlib(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_fixture(tmp, keep_checkpoints=())
            entries = dict(
                (rel, digest) for digest, rel in mod.build_artifact_hashes(tmp))
            expected = mod._sha256_file(Path(tmp) / "best" / "adapter_model.safetensors")
            self.assertEqual(entries["best/adapter_model.safetensors"], expected)
            self.assertEqual(
                expected,
                hashlib.sha256(b"best-weights").hexdigest())

    def test_covers_best_last_keep_checkpoints_and_trainer_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_fixture(tmp, top_level_trainer_state=True)
            rels = {rel for _, rel in mod.build_artifact_hashes(tmp)}
            self.assertIn("best/adapter_model.safetensors", rels)
            self.assertIn("best/adapter_config.json", rels)
            self.assertIn("last/adapter_model.safetensors", rels)
            self.assertIn("last/trainer_state.json", rels)
            self.assertIn("KEEP-checkpoint-2000/adapter_model.safetensors", rels)
            self.assertIn("KEEP-checkpoint-4000/adapter_model.safetensors", rels)
            self.assertIn("trainer_state.json", rels)

    def test_skip_safe_when_keep_checkpoints_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_fixture(tmp, keep_checkpoints=())
            # must not raise despite no KEEP-checkpoint-* dirs existing
            entries = mod.build_artifact_hashes(tmp)
            rels = {rel for _, rel in entries}
            self.assertTrue(any(r.startswith("best/") for r in rels))
            self.assertTrue(any(r.startswith("last/") for r in rels))
            self.assertFalse(any("KEEP-checkpoint" in r for r in rels))

    def test_skip_safe_when_best_or_last_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "last").mkdir()
            (out / "last" / "adapter_model.safetensors").write_bytes(b"x")
            # best/ never existed (e.g. training crashed before save) — must
            # not raise.
            entries = mod.build_artifact_hashes(tmp)
            rels = {rel for _, rel in entries}
            self.assertIn("last/adapter_model.safetensors", rels)
            self.assertFalse(any(r.startswith("best/") for r in rels))

    def test_output_is_sorted_by_path_and_stable_across_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_fixture(tmp)
            first = mod.build_artifact_hashes(tmp)
            second = mod.build_artifact_hashes(tmp)
            self.assertEqual(first, second)
            rels = [rel for _, rel in first]
            self.assertEqual(rels, sorted(rels))

    def test_write_artifact_hashes_is_sha256sum_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_fixture(tmp)
            sha_path = Path(tmp) / "artifacts.sha256"
            entries = mod.write_artifact_hashes(tmp, sha_path)
            lines = sha_path.read_text().splitlines()
            self.assertEqual(len(lines), len(entries))
            for line, (digest, rel) in zip(lines, entries):
                self.assertEqual(line, f"{digest}  {rel}")
                self.assertEqual(len(digest), 64)  # sha256 hex digest length

    def test_manifest_entry_deleted_after_write_is_detectable(self):
        # sha256sum -c is expected to report a missing/failed file when an
        # artifact listed in the manifest is later deleted or renamed — this
        # is the whole point of the checklist (verify it is not silently
        # treated as passing at the point the manifest is consumed).
        with tempfile.TemporaryDirectory() as tmp:
            self._make_fixture(tmp, keep_checkpoints=())
            sha_path = Path(tmp) / "artifacts.sha256"
            mod.write_artifact_hashes(tmp, sha_path)
            (Path(tmp) / "best" / "adapter_config.json").unlink()
            recorded = {rel for _, rel in mod.build_artifact_hashes(tmp)}
            self.assertNotIn("best/adapter_config.json", recorded)
            # the stale manifest on disk still lists it — a `sha256sum -c`
            # run against the on-disk file would report it missing/FAILED.
            self.assertIn("best/adapter_config.json", sha_path.read_text())


class OfflineImportTests(unittest.TestCase):
    def test_module_imports_without_gpu_deps_and_does_not_train(self):
        # Importing the module (already done at the top of this file) must not
        # require transformers/peft/torch and must not start training. The
        # guard flag is a bool either way; on the local dev machine the
        # heavyweight deps are absent by design (censusapi#61).
        self.assertIsInstance(mod.HAVE_TRAINING_DEPS, bool)

    def test_main_refuses_cleanly_without_deps(self):
        if mod.HAVE_TRAINING_DEPS:
            self.skipTest("GPU training deps installed; guard not applicable")
        with self.assertRaises(SystemExit) as ctx:
            mod.main()
        self.assertIn("transformers", str(ctx.exception.code))

    def test_docstring_states_eval_loss_caveat(self):
        self.assertIn("censusapi#62", mod.__doc__)
        self.assertIn("distribution", mod.__doc__)
        self.assertIn("eval_loss", mod.__doc__)

    def test_env_setting_prefers_hwr_over_exp1(self):
        old = {k: os.environ.get(k) for k in ("HWR_MODEL", "EXP1_MODEL")}
        try:
            os.environ.pop("HWR_MODEL", None)
            os.environ.pop("EXP1_MODEL", None)
            self.assertEqual(mod.env_setting("MODEL", "dflt"), "dflt")
            os.environ["EXP1_MODEL"] = "legacy"
            self.assertEqual(mod.env_setting("MODEL", "dflt"), "legacy")
            os.environ["HWR_MODEL"] = "canonical"
            self.assertEqual(mod.env_setting("MODEL", "dflt"), "canonical")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
