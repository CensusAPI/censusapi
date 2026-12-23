#!/usr/bin/env python3
"""Offline unit tests for scripts/convert_lora_mlx.py.

Stdlib ``unittest`` only, and deliberately no mlx/safetensors: the module keeps
those imports inside main() precisely so the key-mapping logic — the part a
silent bug in would misdirect LoRA weights to the wrong linear layer — can be
tested in CI without an mlx install (censusapi#92).

    python3 scripts/test_convert_lora_mlx.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import convert_lora_mlx as mod


class TestBlockOf(unittest.TestCase):

    def test_covers_the_x3_adapter_target_modules(self):
        # From ~/models/exp2-x3-olmocr2-census-lora/last/adapter_config.json —
        # if this adapter ever adds a target this script doesn't map, it must
        # fail loudly (main() raises SystemExit on an unknown module), not
        # silently drop weights. This test pins the known-good set.
        x3_targets = {"k_proj", "gate_proj", "q_proj", "o_proj",
                      "up_proj", "v_proj", "down_proj"}
        self.assertEqual(x3_targets - set(mod.BLOCK_OF), set())

    def test_attention_vs_mlp_split(self):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            self.assertEqual(mod.BLOCK_OF[proj], "self_attn")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            self.assertEqual(mod.BLOCK_OF[proj], "mlp")


class TestPeftKeyToLayerProj(unittest.TestCase):

    def test_parses_self_attn_key(self):
        key = ("base_model.model.model.language_model.layers.5"
               ".self_attn.q_proj.lora_A.weight")
        self.assertEqual(mod.peft_key_to_layer_proj(key), (5, "q_proj"))

    def test_parses_mlp_key(self):
        key = ("base_model.model.model.language_model.layers.27"
               ".mlp.down_proj.lora_B.weight")
        self.assertEqual(mod.peft_key_to_layer_proj(key), (27, "down_proj"))

    def test_layer_zero_is_not_falsy_none(self):
        # layer_idx=0 must not be confused with "no match" (None) by a caller
        # doing `if not loc:` instead of `if loc is None:` — this repo's
        # converter does the latter, but a regression here would be silent.
        key = ("base_model.model.model.language_model.layers.0"
               ".self_attn.o_proj.lora_A.weight")
        loc = mod.peft_key_to_layer_proj(key)
        self.assertIsNotNone(loc)
        self.assertEqual(loc[0], 0)

    def test_ignores_non_lora_weights(self):
        # A hypothetical modules_to_save / base weight entry, or any key
        # without "layers" (e.g. an embedding-level LoRA) must be skipped,
        # not mis-parsed into a bogus (layer, proj) pair.
        self.assertIsNone(mod.peft_key_to_layer_proj(
            "base_model.model.model.language_model.embed_tokens.weight"))

    def test_ignores_non_weight_suffix(self):
        self.assertIsNone(mod.peft_key_to_layer_proj(
            "base_model.model.model.language_model.layers.0"
            ".self_attn.q_proj.lora_A.something_else"))

    def test_mlx_key_reconstruction_matches_documented_scheme(self):
        # This is the load-bearing assertion the whole converter depends on:
        # the mlx module path is rebuilt as
        # f"language_model.model.layers.{i}.{block}.{proj}", independent of
        # PEFT's own (differently-ordered) wrapper prefix — see the module
        # docstring for why the two libraries' outer naming differs but the
        # tail "layers.{i}.{block}.{proj}" is common to both.
        key = ("base_model.model.model.language_model.layers.12"
               ".self_attn.k_proj.lora_A.weight")
        layer_idx, proj = mod.peft_key_to_layer_proj(key)
        mlx_key = f"language_model.model.layers.{layer_idx}.{mod.BLOCK_OF[proj]}.{proj}"
        self.assertEqual(mlx_key, "language_model.model.layers.12.self_attn.k_proj")


if __name__ == "__main__":
    unittest.main()
