"""Experiment 1b harvest eval (censusapi#59).

Superset of exp1's eval_exp1.py (#58). Scores, on three benchmarks:
  1. bench/snippets  (30 surname word snippets — CENSUS-HWR domain; BYU CRNN bar: 93% edit<=1)
  2. bench/cells     (13 raw bordered censusapi cell crops — BYU CRNN scored 0/13 here)
  3. a 2,000-row sample of CENSUS-HWR test.tsv (never seen in training)

Two additions over #58:

  (a) NATIVE-PROTOCOL BASE ARM (promised in #59, feeds paper 5.3).
      exp1 scored zero-shot base under the *generic* transcription prompt the
      LoRA was trained on, where olmOCR-2 emits empty strings / <tool_call>
      fragments. That is a same-protocol control, not a fair capability
      measurement. This arm runs base under olmOCR-2's OWN document-OCR
      protocol -- exact prompt from allenai/olmocr
      olmocr/prompts/prompts.py::build_no_anchoring_v4_yaml_prompt(), plus its
      native image sizing (1288px longest side) and a token budget large enough
      for the YAML front matter the protocol mandates.

      That front matter is why this needs its own postprocessor: the model is
      INSTRUCTED to emit
          ---
          primary_language: en
          is_rotation_valid: True
          ...
          ---
          <the actual text>
      Scoring that raw yields ~0% and reads as "native prompt is worse", which
      would be an artifact, not a result. strip_front_matter() below removes it.

  (b) ARBITRARY CHECKPOINT ARM. exp1b has no load_best_model_at_end and no
      metric_for_best_model, so <run_dir>/final is the LAST step (7750), not the
      best. Pass any checkpoint via --adapter to score mid-training weights and
      test whether benchmark scores actually track eval_loss. (They may not:
      val.jsonl carries the same 0.95 confidence floor and 69/31 machine-label
      mix as train.jsonl, so eval_loss measures the easy filtered distribution.)

IMPORTANT -- comparability: the generic arm is byte-for-byte exp1's protocol
(same PROMPT, same 56px floor, same max_new_tokens=32, same norm(), no
postprocessing). Do not "improve" it; exp1's published numbers depend on it.
Only the native arm gets front-matter/fence stripping, and that asymmetry is
deliberate and must be stated in the run record.

Usage:
  python3 eval_exp1b.py base_generic,base_native,lora_generic,lora_native \
      --adapter ~/exp1/runs/olmocr2-census-lora-1b/final \
      --out ~/exp1/eval_results_1b.json
"""
import argparse, json, os, random, re, sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

MODEL_ID = "allenai/olmOCR-2-7B-1025"
BENCH = Path(os.path.expanduser("~/exp1/bench"))
DATA = Path(os.path.expanduser("~/exp1/data"))

# --- exp1's protocol (frozen; changing this breaks comparability with #58) ---
GENERIC_PROMPT = ("Transcribe the handwritten text in this image. "
                  "Respond with only the transcription, nothing else.")
GENERIC_MAX_NEW = 32
GENERIC_MIN_PX = 56

# --- olmOCR-2's own protocol ---
# Verbatim from allenai/olmocr :: olmocr/prompts/prompts.py
# build_no_anchoring_v4_yaml_prompt(), the builder named by the model card.
NATIVE_PROMPT = (
    "Attached is one page of a document that you must process. "
    "Just return the plain text representation of this document as if you were reading it naturally. "
    "Convert equations to LateX and tables to HTML.\n"
    "If there are any figures or charts, label them with the following markdown syntax "
    "![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n"
    "Return your output as markdown, with a front matter section on top specifying values for the "
    "primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters."
)
NATIVE_LONGEST_SIDE = 1288   # model card: "rendered to 1288 pixels on longest dimension"
NATIVE_MAX_NEW = 192         # front matter is ~50-60 tokens on its own; 32 would truncate it

BATCH = 32


def norm(s):
    """Unchanged from exp1 / eval/gpu/run_eval.py."""
    return " ".join(str(s).replace(",", " ").replace("(X)", "").split()).lower().rstrip(".!,)")


def edit(a, b):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[lb]


_FM = re.compile(r"\A\s*---\s*\n.*?\n\s*---\s*\n?", re.S)
_FENCE = re.compile(r"\A\s*```[a-zA-Z]*\s*\n?|\n?\s*```\s*\Z", re.S)


def strip_front_matter(text):
    """Remove the YAML front matter the native protocol mandates, then fences.

    Native output looks like:
        ---
        primary_language: en
        is_rotation_valid: True
        rotation_correction: 0
        is_table: False
        is_diagram: False
        ---
        Dickerson

    Falls back to a key-line filter if generation truncated before the closing
    '---' (otherwise a truncated response scores as the metadata block).
    """
    out = _FM.sub("", text, count=1)
    if out is text or not out.strip():
        # no closing delimiter (truncation) -> drop known front-matter key lines
        keys = ("primary_language:", "is_rotation_valid:", "rotation_correction:",
                "is_table:", "is_diagram:")
        lines = [ln for ln in text.splitlines()
                 if ln.strip() != "---" and not ln.strip().startswith(keys)]
        out = "\n".join(lines)
    out = _FENCE.sub("", out)
    return out.strip()


def load_bench(name):
    truth = json.load(open(BENCH / f"{name}_truth.json"))
    items = []
    for key, label in truth.items():
        p = BENCH / name / key
        if not p.exists():
            cands = list((BENCH / name).glob(key + "*")) or list(BENCH.glob(f"**/{key}*"))
            if not cands:
                print(f"WARNING missing bench image {key}")
                continue
            p = cands[0]
        items.append((str(p), label))
    return items


def load_test_sample(n=2000, seed=41):
    """seed=41 and n=2000 match exp1 exactly -- same 2k rows, so the test-sample
    column is directly comparable across exp1 / exp1b.

    --limit K truncates to the FIRST K of this same shuffle, so a limited run is a
    strict prefix-subset of the full 2000. That keeps a cheap native-protocol run
    comparable against the generic run's own first-K rows (recomputable from the
    details array) rather than against a differently-drawn sample."""
    rows = []
    for line in open(DATA / "test.tsv"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 2 and (DATA / parts[0]).exists():
            rows.append((str(DATA / parts[0]), parts[1]))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def prep_image(path, protocol):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if protocol == "native":
        # match olmOCR-2's page-rendering scale; these crops are far smaller
        # than the full pages it expects, so this is a large upscale by design.
        s = NATIVE_LONGEST_SIDE / max(w, h)
        return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    if min(w, h) < GENERIC_MIN_PX:
        s = float(GENERIC_MIN_PX) / min(w, h)
        img = img.resize((max(GENERIC_MIN_PX, int(w * s)), max(GENERIC_MIN_PX, int(h * s))))
    return img


@torch.inference_mode()
def run_model(model, processor, items, tag, protocol):
    prompt = NATIVE_PROMPT if protocol == "native" else GENERIC_PROMPT
    max_new = NATIVE_MAX_NEW if protocol == "native" else GENERIC_MAX_NEW
    batch = 8 if protocol == "native" else BATCH   # 1288px tiles are much heavier
    preds = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        msgs = [[{"role": "user", "content": [{"type": "image"},
                                              {"type": "text", "text": prompt}]}] for _ in chunk]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs]
        images = [prep_image(p, protocol) for p, _ in chunk]
        enc = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=processor.tokenizer.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        preds.extend(processor.batch_decode(gen, skip_special_tokens=True))
        if i % (batch * 10) == 0:
            print(f"  {tag}: {i + len(chunk)}/{len(items)}", flush=True)

    exact = near = 0
    details = []
    for (p, label), raw in zip(items, preds):
        pred = strip_front_matter(raw) if protocol == "native" else raw
        d = edit(norm(label), norm(pred))
        exact += d == 0
        near += d <= 1
        rec = {"image": os.path.basename(p), "truth": label, "pred": pred.strip(), "edit": d}
        if protocol == "native":
            rec["raw"] = raw.strip()[:400]   # keep raw so a 0% can be diagnosed, not guessed at
        details.append(rec)
    n = len(items)
    print(f"{tag}: exact {exact}/{n} ({100*exact/n:.1f}%)  edit<=1 {near}/{n} ({100*near/n:.1f}%)",
          flush=True)
    return {"n": n, "exact": exact, "near": near, "protocol": protocol, "details": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", help="comma list: base_generic,base_native,lora_generic,lora_native")
    ap.add_argument("--adapter", default=os.path.expanduser("~/exp1/runs/olmocr2-census-lora-1b/final"))
    ap.add_argument("--out", default=os.path.expanduser("~/exp1/eval_results_1b.json"))
    ap.add_argument("--label", default="lora", help="key to file the adapter results under")
    ap.add_argument("--limit", type=int, default=0,
                    help="truncate census_hwr_test to the first K rows of the seed-41 "
                         "shuffle (0 = full 2000). Use to bound native-protocol cost.")
    ap.add_argument("--benches", default="snippets,cells,census_hwr_test",
                    help="comma list of benchmarks to run")
    ap.add_argument("--padding-side", default="", choices=["", "left", "right"],
                    help="override tokenizer padding_side. EMPTY = leave as the model "
                         "ships it, which is what exp1 did -- required for "
                         "comparability with exp1's published numbers. 'left' is the "
                         "CORRECT setting for batched decoder-only generation; use it "
                         "only for an explicitly-labelled control arm.")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    want = [b.strip() for b in args.benches.split(",") if b.strip()]

    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=56 * 56, max_pixels=1024 * 1024)
    if args.padding_side:
        processor.tokenizer.padding_side = args.padding_side
        print(f"NOTE: padding_side forced to {args.padding_side!r} -- this is a CONTROL "
              f"arm and is NOT protocol-comparable with exp1.", flush=True)
    print("padding_side in effect:", processor.tokenizer.padding_side, flush=True)

    all_benches = {
        "snippets": lambda: load_bench("snippets"),
        "cells": lambda: load_bench("cells"),
        "census_hwr_test": lambda: load_test_sample(args.limit or 2000),
    }
    benches = {k: all_benches[k]() for k in want if k in all_benches}
    print("benchmarks: " + " ".join(f"{k}={len(v)}" for k, v in benches.items()), flush=True)
    print("adapter:", args.adapter, flush=True)

    results = {}
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")

    for arm in arms:
        if arm.startswith("base"):
            model, key = base, "base"
        else:
            if not hasattr(main, "_peft"):
                main._peft = PeftModel.from_pretrained(base, args.adapter)
                main._peft.eval()
            model, key = main._peft, args.label
        protocol = "native" if arm.endswith("native") else "generic"
        slot = results.setdefault(f"{key}_{protocol}", {})
        for bname, items in benches.items():
            slot[bname] = run_model(model, processor, items, f"{arm}/{bname}", protocol)
        # checkpoint partial results after each arm -- a crash in arm 4 must not
        # discard arms 1-3 on a box we are about to terminate.
        json.dump(results, open(args.out, "w"), indent=1)
        print("checkpointed ->", args.out, flush=True)

    json.dump(results, open(args.out, "w"), indent=1)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
