#!/usr/bin/env python3
"""Measure local (Apple-silicon) inference throughput for the Tier-2 bulk engine.

The economics in `docs/phase0.md` §7.4 price the API path from a measured
escalation volume. The *local* path has never had the equivalent number: nothing
in this repo records how fast the fine-tuned model actually reads a crop, and
without it "run it on our own GPU" is a hope, not a plan. On rented A100s cost
is what binds; on hardware we already own, electricity is nearly free and
**wall-clock is what binds instead** — so throughput is the whole question.

What this measures: end-to-end crops/second on real bordered cell crops (the
escalated Tier-2 workload), under exp1's frozen generic protocol so any accuracy
printed alongside stays comparable to the exp1/exp1b/X3 register.

What it does NOT measure: a vLLM/continuous-batching serving stack. This is
`transformers.generate`, the same harness the register used. Treat the result as
the floor a naive deployment achieves, not the ceiling.

Batch-1 timings are reported separately from batched ones because they answer
different questions (latency vs throughput) and averaging them hides both.

Usage:
  python3 scripts/local_infer_bench.py --crops <dir>/images \
      --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
      --batches 1,8,16,32 --n 128 --out bench.json
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from PIL import Image

# torch/transformers/peft are imported inside the functions that need them, not
# at module scope: CI installs Pillow/numpy/pyarrow but not a 2 GB torch, and
# `unittest discover` imports every module it can reach. Keeping the heavy
# imports lazy is what lets project()/prep() be unit-tested offline.

MODEL_ID = "allenai/olmOCR-2-7B-1025"

# Frozen from exp1 (eval_exp1b_v2.py generic arm). Changing any of these three
# breaks comparability with the published register numbers.
PROMPT = ("Transcribe the handwritten text in this image. "
          "Respond with only the transcription, nothing else.")
MAX_NEW = 32
MIN_PX = 56

# Escalated cells per page, measured on ED 53-51 (docs/phase0.md §7.4). The whole
# point of a throughput number is to turn it into a $/page and a wall-clock, and
# that conversion needs the measured workload, not a guess.
CELLS_PER_PAGE = 1012
PAGES_IL = 219_590      # Illinois pilot, derived from the §7.4 cost table
PAGES_1940 = 3_700_000  # DESIGN.md §7


def prep(path):
    """exp1's generic-arm image prep, verbatim: upscale only if the short side is
    under the floor, no other normalisation."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if min(w, h) < MIN_PX:
        s = float(MIN_PX) / min(w, h)
        img = img.resize((max(MIN_PX, int(w * s)), max(MIN_PX, int(h * s))))
    return img


def timed_run(model, processor, images, batch):
    """Return (seconds, preds). Timing covers processor + generate + decode: the
    per-crop cost a deployment actually pays, not just the GPU kernel.

    MPS dispatches asynchronously, so both synchronize() calls are load-bearing —
    without them the timer would close before the GPU finished and report a rate
    that is wrong in the flattering direction."""
    import torch

    preds = []
    with torch.inference_mode():
        if model.device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(images), batch):
            chunk = images[i:i + batch]
            msgs = [[{"role": "user", "content": [{"type": "image"},
                                                  {"type": "text", "text": PROMPT}]}]
                    for _ in chunk]
            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                     for m in msgs]
            enc = processor(text=texts, images=[prep(p) for p in chunk],
                            return_tensors="pt", padding=True).to(model.device)
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                 pad_token_id=processor.tokenizer.pad_token_id)
            preds.extend(processor.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                                skip_special_tokens=True))
        if model.device.type == "mps":
            torch.mps.synchronize()
        return time.perf_counter() - t0, preds


def project(rate, watts, price_kwh):
    """Throughput -> the two numbers a scale-up decision needs."""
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
    ap.add_argument("--crops", required=True, help="dir of crop images")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for base)")
    ap.add_argument("--batches", default="1,8,16,32")
    ap.add_argument("--n", type=int, default=128, help="crops per batch-size trial")
    ap.add_argument("--warmup", type=int, default=4, help="crops burned before timing")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--watts", type=float, default=102.0,
                    help="power draw under load. Default is the MEASURED mean package "
                         "power (CPU+GPU+ANE) on an M3 Ultra Mac Studio via powermetrics: "
                         "101.8 W mean / 122.7 W peak over 40 s of batch-64 inference, "
                         "against ~9 W idle. Package power excludes RAM/SSD/fans/PSU loss, "
                         "so true wall draw is higher — pass --watts 200 for a conservative "
                         "upper bound. Either way electricity is not the binding constraint.")
    ap.add_argument("--price-kwh", type=float, default=0.20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-preds", default=None,
                    help="write {filename: prediction} for the FIRST batch-size "
                         "trial to this JSON path — for cross-engine output-"
                         "equivalence checks (censusapi#92), not accuracy grading "
                         "(no ground truth here; see #64)")
    args = ap.parse_args()

    images = sorted(Path(args.crops).glob("*.png")) + sorted(Path(args.crops).glob("*.jpg"))
    if not images:
        sys.exit(f"no crops under {args.crops}")

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "gpu"))
    from padding_guard import enforce_left_padding

    if args.device == "mps" and not torch.backends.mps.is_available():
        # A silent CPU fallback would still produce a number, roughly an order of
        # magnitude low, and nothing downstream would flag it as bogus.
        sys.exit("MPS requested but unavailable — refusing to report a CPU rate "
                 "as if it were GPU throughput. Pass --device cpu to force it.")

    dtype = getattr(torch, args.dtype)
    print(f"loading {MODEL_ID} ({args.dtype}) on {args.device} …", flush=True)
    t0 = time.perf_counter()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=dtype).to(args.device).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    enforce_left_padding(processor)   # censusapi#66 — never optional
    load_s = time.perf_counter() - t0
    print(f"loaded in {load_s:.1f}s", flush=True)

    # Warmup is not optional on MPS: the first pass pays kernel/graph setup that
    # would otherwise be charged to the first batch size measured.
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
            # First trial only: predictions are the same regardless of batch
            # size in principle (batching should not change results), but we
            # pin to one trial rather than overwrite-per-batch so the dump is
            # unambiguous about which run produced it.
            Path(args.dump_preds).write_text(json.dumps(
                {"batch": b, "adapter": args.adapter,
                 "preds": {p.name: pred for p, pred in zip(sample, preds)}},
                indent=2))
        print(f"batch {b:>3}: {rate:6.2f} crops/s | {row['seconds_per_page']:>7.1f} s/page "
              f"| ${row['usd_per_page']:.5f}/page | IL {row['illinois_pilot_days']:.0f}d "
              f"| empty {empty}/{len(preds)}", flush=True)

    best = max(results, key=lambda r: r["crops_per_s"])
    out = {
        "model": MODEL_ID, "adapter": args.adapter, "device": args.device,
        "dtype": args.dtype, "load_seconds": round(load_s, 1),
        "protocol": "exp1-generic (frozen)", "padding_side": "left",
        "crops_dir": str(args.crops), "n_available": len(images),
        "power_assumption": {"watts": args.watts, "price_kwh": args.price_kwh,
                             "note": "assumed, not metered — see --watts"},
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
