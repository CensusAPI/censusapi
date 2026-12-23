"""Experiment 1 harvest eval (censusapi#58).

Scores base olmOCR-2-7B vs the CENSUS-HWR LoRA on:
  1. bench/snippets  (30 surname word snippets — CENSUS-HWR domain; BYU CRNN bar: 93% edit<=1)
  2. bench/cells     (13 raw bordered censusapi cell crops — BYU CRNN scored 0/13 here)
  3. a 2,000-row sample of CENSUS-HWR test.tsv (never seen in training)

Normalization matches eval/gpu/run_eval.py's norm().
"""
import json, os, random, sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

MODEL_ID = "allenai/olmOCR-2-7B-1025"
ADAPTER = os.path.expanduser("~/exp1/runs/olmocr2-census-lora/final")
BENCH = Path(os.path.expanduser("~/exp1/bench"))
DATA = Path(os.path.expanduser("~/exp1/data"))
PROMPT = ("Transcribe the handwritten text in this image. "
          "Respond with only the transcription, nothing else.")
BATCH = 32

def norm(s):
    return " ".join(str(s).replace(",", " ").replace("(X)", "").split()).lower().rstrip(".!,)")

def edit(a, b):
    if a == b: return 0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[lb]

def load_bench(name):
    truth = json.load(open(BENCH / f"{name}_truth.json"))
    items = []
    for key, label in truth.items():
        p = BENCH / name / key
        if not p.exists():
            cands = list((BENCH / name).glob(key + "*")) or list(BENCH.glob(f"**/{key}*"))
            if not cands:
                print(f"WARNING missing bench image {key}"); continue
            p = cands[0]
        items.append((str(p), label))
    return items

def load_test_sample(n=2000, seed=41):
    rows = []
    for line in open(DATA / "test.tsv"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 2 and (DATA / parts[0]).exists():
            rows.append((str(DATA / parts[0]), parts[1]))
    random.Random(seed).shuffle(rows)
    return rows[:n]

@torch.inference_mode()
def run_model(model, processor, items, tag):
    preds = []
    for i in range(0, len(items), BATCH):
        chunk = items[i : i + BATCH]
        msgs = [[{"role": "user", "content": [{"type": "image"},
                                              {"type": "text", "text": PROMPT}]}] for _ in chunk]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        images = []
        for p, _ in chunk:
            img = Image.open(p).convert("RGB")
            w, h = img.size
            if min(w, h) < 56:
                s = 56.0 / min(w, h)
                img = img.resize((max(56, int(w * s)), max(56, int(h * s))))
            images.append(img)
        enc = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=32, do_sample=False,
                             pad_token_id=processor.tokenizer.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        preds.extend(processor.batch_decode(gen, skip_special_tokens=True))
        if i % (BATCH * 10) == 0:
            print(f"  {tag}: {i+len(chunk)}/{len(items)}", flush=True)
    exact = near = 0
    details = []
    for (p, label), pred in zip(items, preds):
        d = edit(norm(label), norm(pred))
        exact += d == 0
        near += d <= 1
        details.append({"image": os.path.basename(p), "truth": label, "pred": pred.strip(), "edit": d})
    n = len(items)
    print(f"{tag}: exact {exact}/{n} ({100*exact/n:.1f}%)  edit<=1 {near}/{n} ({100*near/n:.1f}%)")
    return {"n": n, "exact": exact, "near": near, "details": details}

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"  # base | lora | both
    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=56*56, max_pixels=1024*1024)
    snippets, cells, test = load_bench("snippets"), load_bench("cells"), load_test_sample()
    print(f"benchmarks: snippets={len(snippets)} cells={len(cells)} test_sample={len(test)}")
    results = {}
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    if which in ("base", "both"):
        results["base"] = {
            "snippets": run_model(base, processor, snippets, "base/snippets"),
            "cells": run_model(base, processor, cells, "base/cells"),
            "census_hwr_test": run_model(base, processor, test, "base/test"),
        }
    if which in ("lora", "both"):
        model = PeftModel.from_pretrained(base, ADAPTER)
        model.eval()
        results["lora"] = {
            "snippets": run_model(model, processor, snippets, "lora/snippets"),
            "cells": run_model(model, processor, cells, "lora/cells"),
            "census_hwr_test": run_model(model, processor, test, "lora/test"),
        }
    out = os.path.expanduser("~/exp1/eval_results.json")
    json.dump(results, open(out, "w"), indent=1)
    print("WROTE", out)

if __name__ == "__main__":
    main()
