#!/usr/bin/env python3
"""Run the frozen exp1 protocol over a fixed crop set and dump raw predictions.

Filed as part of #94: `docs/local-inference.md` (#91) pinned `transformers==
4.57.6` and reused exp1's frozen generic protocol so the *software* stays
comparable to the exp1/exp1b/X3 register — but every register number was
produced on A100/H100 **CUDA**, and PR #91's throughput run was PyTorch **MPS**
on Apple silicon. Nothing had verified the two backends produce the same
predictions on the same crops. This script is the measurement half of that
verification: it runs once per backend and writes per-crop predictions to
JSON, so `scripts/backend_parity_diff.py` can compare them string-by-string.

Deliberately reuses `local_infer_bench.prep()` and the frozen `PROMPT`/
`MAX_NEW`/`MIN_PX` constants rather than redefining them — a parity check that
silently drifted from the harness it is supposed to validate would be worse
than useless.

Usage (run once on each backend, same --crops directory, same --adapter):
  python3 scripts/backend_parity_check.py --crops eval/gpu/benchmarks/parity \
      --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
      --device mps --out parity-mps.json

  python3 scripts/backend_parity_check.py --crops eval/gpu/benchmarks/parity \
      --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
      --device cuda --out parity-cuda.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODEL_ID = "allenai/olmOCR-2-7B-1025"


def run(model, processor, images, batch):
    """Deterministic, ordered pass over `images`. Not timed — this script
    checks correctness, not throughput; `local_infer_bench.py` owns timing."""
    import torch
    from local_infer_bench import PROMPT, MAX_NEW, prep

    preds = {}
    with torch.inference_mode():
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
            decoded = processor.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                             skip_special_tokens=True)
            for p, text in zip(chunk, decoded):
                preds[p.name] = text
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True, help="dir of crop images (fixed set)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for base)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", required=True, choices=["mps", "cuda", "cpu"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    images = sorted(Path(args.crops).glob("*.png")) + sorted(Path(args.crops).glob("*.jpg"))
    if not images:
        sys.exit(f"no crops under {args.crops}")

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "gpu"))
    from padding_guard import enforce_left_padding

    if args.device == "mps" and not torch.backends.mps.is_available():
        sys.exit("MPS requested but unavailable — refusing to silently fall back to CPU.")
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA requested but unavailable.")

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
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    preds = run(model, processor, images, args.batch)

    torch_version = torch.__version__
    import transformers as tf
    out = {
        "model": MODEL_ID,
        "adapter": args.adapter,
        "device": args.device,
        "dtype": args.dtype,
        "batch": args.batch,
        "protocol": "exp1-generic (frozen)",
        "padding_side": "left",
        "torch_version": torch_version,
        "transformers_version": tf.__version__,
        "crops_dir": str(args.crops),
        "n": len(images),
        "predictions": preds,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True))
    empty = sum(1 for v in preds.values() if not v.strip())
    print(f"wrote {len(preds)} predictions to {args.out} ({empty} empty)")


if __name__ == "__main__":
    main()
