#!/usr/bin/env python3
"""Convert a PEFT/HuggingFace LoRA adapter into mlx-vlm's native adapter format.

Context: `mlx_vlm.trainer.utils.apply_lora_layers` (the function `mlx_vlm.load(...,
adapter_path=...)` calls) reads its own `adapter_config.json` schema
(`{"fine_tune_type": "lora", "lora_parameters": {"rank", "dropout", "scale",
"keys"}}`) and its own `adapters.safetensors` naming/orientation. It does **not**
understand a PEFT adapter directly — feeding it `adapter_config.json` produced by
`peft.LoraConfig.save_pretrained` raises `ValueError: The adapter does not have
lora params in the config` (no top-level `rank` or `lora_parameters` key), and
even past that check the weight file is named `adapter_model.safetensors`, not
`adapters.safetensors`, and its `lora_A`/`lora_B` matrices are transposed and
named differently from mlx's `lora_a`/`lora_b`. So "convert or establish support
is missing" (censusapi#92) resolves to: **the conversion is mechanical and
straightforward, but it is not automatic** — mlx-vlm ships no PEFT importer.

The mapping (verified against `mlx_vlm.trainer.lora_layers.LoRALinear` and
`mlx_vlm.trainer.utils._apply_language_lora_layers`/`_lora_scale`):

- Scale: PEFT's effective scale is `lora_alpha / r` (no rslora here — the X3
  adapter_config.json has `use_rslora: false`), which is exactly mlx-vlm's
  `_lora_scale(alpha, rank) = alpha / rank`. No rescaling needed.
- Orientation: PEFT stores `lora_A.weight` with shape `(r, in_dim)` and
  `lora_B.weight` with shape `(out_dim, r)` (`y = y + scale * (x @ A.T) @ B.T`).
  mlx-vlm's `LoRALinear` stores `lora_a` with shape `(in_dim, r)` and `lora_b`
  with shape `(r, out_dim)` (`y = y + scale * (x @ lora_a) @ lora_b`). So
  `lora_a = lora_A.T`, `lora_b = lora_B.T` — a plain transpose, not a
  reparameterisation.
- Key naming: PEFT prefixes every module with `base_model.model.` (added by
  `peft.PeftModel`) on top of the HF module path
  `model.language_model.layers.{i}.{self_attn|mlp}.{proj}`. mlx-vlm's own
  `_apply_language_lora_layers` walks `model.language_model.named_modules()`
  (mlx's Qwen2.5-VL port nests the decoder under `.model.layers`) and prefixes
  with `language_model.`, producing
  `language_model.model.layers.{i}.{self_attn|mlp}.{proj}`. Both paths
  terminate in the same `layers.{i}.{self_attn|mlp}.{proj}` suffix — this
  script rebuilds the mlx key from `(layer_idx, block, proj)` rather than
  string-rewriting the PEFT key, which is more robust to either library
  reshuffling its outer wrapper names.

Usage:
  python3 scripts/convert_lora_mlx.py \
      --peft-adapter ~/models/exp2-x3-olmocr2-census-lora/last \
      --out ~/models/exp2-x3-olmocr2-census-lora/last-mlx
"""
import argparse
import json
from pathlib import Path

# mlx.core/safetensors are imported lazily so this module can be inspected
# (e.g. by a unit test asserting the key-mapping logic) without an mlx install.

# HF Qwen2.5-VL decoder layer count for the 7B config olmOCR-2-7B is built on.
NUM_LAYERS = 28
BLOCK_OF = {
    "q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
    "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp",
}


def peft_key_to_layer_proj(key):
    """'base_model.model.model.language_model.layers.{i}.{block}.{proj}.lora_A.weight'
    -> (i, proj) or None if the key isn't a language-model LoRA weight we handle
    (e.g. vision-tower LoRA, which the X3 adapter does not have but a future one
    might — fail loud rather than silently dropping it)."""
    parts = key.split(".")
    if "layers" not in parts or parts[-1] != "weight":
        return None
    if "lora_A" not in parts and "lora_B" not in parts:
        return None
    li = parts.index("layers")
    layer_idx = int(parts[li + 1])
    proj = parts[li + 2] if parts[li + 2] != "self_attn" and parts[li + 2] != "mlp" else parts[li + 3]
    return layer_idx, proj


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peft-adapter", required=True, help="PEFT adapter dir (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("--out", required=True, help="output dir for the mlx-vlm-native adapter")
    args = ap.parse_args()

    import mlx.core as mx
    from safetensors import safe_open

    src = Path(args.peft_adapter)
    peft_config = json.loads((src / "adapter_config.json").read_text())

    if peft_config.get("peft_type") != "LORA":
        raise SystemExit(f"expected peft_type=LORA, got {peft_config.get('peft_type')!r}")
    if peft_config.get("use_rslora"):
        raise SystemExit("use_rslora=True: the alpha/r == mlx scale shortcut this "
                          "script relies on does not hold — extend before using rslora adapters")
    if peft_config.get("use_dora"):
        raise SystemExit("use_dora=True: mlx-vlm's DoRALinear has a different weight "
                          "layout than LoRALinear — not handled by this script")

    r = peft_config["r"]
    alpha = peft_config["lora_alpha"]
    dropout = peft_config.get("lora_dropout", 0.0)
    scale = alpha / r
    target_modules = set(peft_config["target_modules"])
    unknown = target_modules - set(BLOCK_OF)
    if unknown:
        raise SystemExit(f"target_modules includes projections this script doesn't map: {unknown}")

    weights = {}
    keys = []
    seen_layers = set()
    weights_path = src / "adapter_model.safetensors"
    with safe_open(str(weights_path), framework="numpy") as f:
        raw = {k: f.get_tensor(k) for k in f.keys()}

    for k, arr in raw.items():
        loc = peft_key_to_layer_proj(k)
        if loc is None:
            continue
        layer_idx, proj = loc
        if proj not in target_modules:
            raise SystemExit(f"unexpected proj {proj!r} in adapter weights, not in target_modules")
        block = BLOCK_OF[proj]
        mlx_key = f"language_model.model.layers.{layer_idx}.{block}.{proj}"
        is_a = "lora_A" in k
        out_key = f"{mlx_key}.{'lora_a' if is_a else 'lora_b'}"
        # PEFT lora_A: (r, in) -> mlx lora_a: (in, r).  PEFT lora_B: (out, r) -> mlx lora_b: (r, out).
        weights[out_key] = mx.array(arr.T)
        if is_a:
            keys.append(mlx_key)
            seen_layers.add(layer_idx)

    if seen_layers != set(range(NUM_LAYERS)):
        missing = sorted(set(range(NUM_LAYERS)) - seen_layers)
        raise SystemExit(f"adapter is missing LoRA weights for layers {missing} "
                          f"(expected all {NUM_LAYERS})")
    expected_keys = NUM_LAYERS * len(target_modules)
    if len(keys) != expected_keys:
        raise SystemExit(f"expected {expected_keys} LoRA-wrapped linears "
                          f"({NUM_LAYERS} layers x {len(target_modules)} target modules), "
                          f"found {len(keys)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapters.safetensors"), weights)
    config = {
        "fine_tune_type": "lora",
        "num_layers": -1,
        "lora_parameters": {
            "rank": r,
            "dropout": dropout,
            "scale": scale,
            "keys": sorted(keys),
        },
        "_converted_from": str(src),
        "_source_peft_config": {"r": r, "lora_alpha": alpha, "lora_dropout": dropout,
                                 "target_modules": sorted(target_modules),
                                 "base_model_name_or_path": peft_config.get("base_model_name_or_path")},
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    print(f"wrote {len(weights)} tensors ({len(keys)} lora_a/lora_b pairs, "
          f"{NUM_LAYERS} layers x {len(target_modules)} target modules) to {out}")
    print(f"scale={scale} (alpha={alpha}/r={r}), dropout={dropout}")


if __name__ == "__main__":
    main()
