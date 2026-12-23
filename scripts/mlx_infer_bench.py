#!/usr/bin/env python3
"""Measure local Apple-silicon inference throughput for the Tier-2 bulk engine
on mlx-vlm — the MLX-backend counterpart to `scripts/local_infer_bench.py`
(censusapi#91's PyTorch-MPS floor), built for censusapi#92.

Same workload, same frozen exp1 generic-arm protocol (prompt / max_new_tokens /
min-px upscale floor), same crop directory, so the two scripts' `crops/s`
numbers are directly comparable. What differs, necessarily:

- **Batching strategy.** `transformers.generate` pads every image in a batch to
  the tallest/widest shape present (left-padded — #66). mlx-vlm's
  `batch_generate` instead *groups* same-shaped images and runs each group
  padding-free (`group_by_shape=True`, the default) — a different batching
  algorithm, not a reimplementation of the padded one. This is disclosed, not
  hidden: comparing the two numbers still answers "how fast does this
  workload go end to end", it just isn't an apples-to-apples kernel-level
  comparison of the *padding* strategy the way batch-size alone is.
- **LoRA adapter.** mlx-vlm has no PEFT importer; `--adapter` here must point
  at an mlx-native adapter dir produced by `scripts/convert_lora_mlx.py`, not
  the original `peft`-format `last/` dir `local_infer_bench.py` takes.

Usage:
  python3 scripts/mlx_infer_bench.py --crops <dir>/images \
      --adapter ~/models/exp2-x3-olmocr2-census-lora/last-mlx \
      --batches 1,8,16,32,64 --n 128 --out bench_mlx.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

MODEL_ID = "allenai/olmOCR-2-7B-1025"

# Frozen from exp1 (eval_exp1b_v2.py generic arm) — identical to
# local_infer_bench.py; changing any of these three breaks comparability.
PROMPT = ("Transcribe the handwritten text in this image. "
          "Respond with only the transcription, nothing else.")
MAX_NEW = 32
MIN_PX = 56

CELLS_PER_PAGE = 1012
PAGES_IL = 219_590
PAGES_1940 = 3_700_000


def prep(path):
    """Identical to local_infer_bench.prep — exp1's generic-arm image prep."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if min(w, h) < MIN_PX:
        s = float(MIN_PX) / min(w, h)
        img = img.resize((max(MIN_PX, int(w * s)), max(MIN_PX, int(h * s))))
    return img


def timed_run(model, processor, images, batch):
    """Return (seconds, preds), timing processor+generate+decode end to end —
    the same boundary local_infer_bench.py times.

    NOTE (found while building this harness): `mlx_vlm.generate()` (single-image,
    batch==1 path below) expects a pre-formatted prompt from
    `apply_chat_template()`. `mlx_vlm.generate.batch_generate()` (batch>1 path)
    expects the *raw*, un-templated prompt and applies the chat template itself
    internally. Passing a pre-formatted prompt to `batch_generate` double-applies
    the template, doubling the `<|image_pad|>` placeholder count per sample and
    crashing with `IndexError: index N is out of bounds for axis 0 with size N`
    in `Qwen2_5_VLProcessor.__call__` — reproducible even with 2 identical images
    (`mlx-vlm` 0.6.9). This is confirmed against `mlx_vlm/evals/ocrbench.py`,
    the one place in the mlx-vlm source tree that calls `batch_generate` with
    real data, which passes raw question text, not `apply_chat_template` output."""
    from mlx_vlm.generate import batch_generate, generate as mlx_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    preps = [prep(p) for p in images]

    t0 = time.perf_counter()
    preds = []
    if batch == 1:
        formatted = apply_chat_template(processor, model.config, PROMPT, num_images=1)
        for img in preps:
            out = mlx_generate(model, processor, formatted, image=[img],
                                max_tokens=MAX_NEW, verbose=False)
            preds.append(out.text)
    else:
        for i in range(0, len(preps), batch):
            chunk = preps[i:i + batch]
            resp = batch_generate(model, processor, images=chunk,
                                   prompts=[PROMPT] * len(chunk),
                                   max_tokens=MAX_NEW, verbose=False)
            preds.extend(resp.texts)
    return time.perf_counter() - t0, preds


def project(rate, watts, price_kwh):
    if rate <= 0:
        return {}
    page_s = CELLS_PER_PAGE / rate
    page_cost = page_s * (watts / 1000.0) * price_kwh / 3600.0
    return {
        "crops_per_s": round(rate, 3),
        "seconds_per_page": round(page_s, 1),
        "usd_per_page": round(page_cost, 6),
        "illinois_pilot_usd": round(page_cost * PAGES_IL, 2),
        "illinois_pilot_days": round(page_s * PAGES_IL / 86400.0, 1),
        "national_1940_usd": round(page_cost * PAGES_1940, 2),
        "national_1940_days": round(page_s * PAGES_1940 / 86400.0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--model", default=MODEL_ID,
                    help="HF repo id or local mlx-converted model dir (e.g. a "
                         "quantized model from `mlx_vlm.convert -q`). Default: "
                         "unquantized bf16 " + MODEL_ID)
    ap.add_argument("--adapter", default=None,
                    help="mlx-native adapter dir (from scripts/convert_lora_mlx.py), "
                         "NOT the original peft `last/` dir")
    ap.add_argument("--batches", default="1,8,16,32")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--watts", type=float, default=102.0)
    ap.add_argument("--price-kwh", type=float, default=0.20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-preds", default=None,
                    help="write {filename: prediction} for the FIRST batch-size "
                         "trial — for cross-engine output-equivalence checks")
    args = ap.parse_args()

    images = sorted(Path(args.crops).glob("*.png")) + sorted(Path(args.crops).glob("*.jpg"))
    if not images:
        sys.exit(f"no crops under {args.crops}")

    from mlx_vlm import load

    print(f"loading {args.model} on mlx …", flush=True)
    t0 = time.perf_counter()
    model, processor = load(args.model, adapter_path=args.adapter)
    load_s = time.perf_counter() - t0
    print(f"loaded in {load_s:.1f}s", flush=True)

    if args.warmup:
        timed_run(model, processor, images[:args.warmup], min(args.warmup, 4))
        print(f"warmup done ({args.warmup} crops)", flush=True)

    results = []
    for trial_i, b in enumerate([int(x) for x in args.batches.split(",")]):
        sample = images[:args.n]
        secs, preds = timed_run(model, processor, sample, b)
        rate = len(sample) / secs
        empty = sum(1 for p in preds if not p.strip())
        row = {"batch": b, "n": len(sample), "seconds": round(secs, 2),
               "empty_preds": empty, **project(rate, args.watts, args.price_kwh)}
        results.append(row)
        if args.dump_preds and trial_i == 0:
            Path(args.dump_preds).write_text(json.dumps(
                {"batch": b, "adapter": args.adapter,
                 "preds": {p.name: pred for p, pred in zip(sample, preds)}},
                indent=2))
        print(f"batch {b:>3}: {rate:6.2f} crops/s | {row['seconds_per_page']:>7.1f} s/page "
              f"| ${row['usd_per_page']:.5f}/page | IL {row['illinois_pilot_days']:.0f}d "
              f"| empty {empty}/{len(preds)}", flush=True)

    best = max(results, key=lambda r: r["crops_per_s"])
    out = {
        "model": args.model, "adapter": args.adapter, "backend": "mlx-vlm",
        "load_seconds": round(load_s, 1),
        "protocol": "exp1-generic (frozen)", "batching": "shape-grouped (mlx-vlm batch_generate)",
        "crops_dir": str(args.crops), "n_available": len(images),
        "power_assumption": {"watts": args.watts, "price_kwh": args.price_kwh,
                             "note": "assumed, not metered"},
        "workload": {"cells_per_page": CELLS_PER_PAGE, "source": "docs/phase0.md §7.4"},
        "trials": results, "best": best,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.out}")
    print(f"\nbest: batch {best['batch']} at {best['crops_per_s']} crops/s "
          f"→ ${best['usd_per_page']:.5f}/page, Illinois pilot "
          f"${best['illinois_pilot_usd']:,.0f} / {best['illinois_pilot_days']:.0f} days")


if __name__ == "__main__":
    main()
