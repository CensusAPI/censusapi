"""SOTA OCR/VLM eval on the CensusAPI benchmarks — run on a GPU instance.

Usage (on a Lambda A100/H100 box, Ubuntu + CUDA):
    pip install -q torch transformers accelerate qwen-vl-utils editdistance pillow
    python run_eval.py qwen        # Qwen2.5-VL-7B-Instruct
    python run_eval.py got         # GOT-OCR 2.0
    python run_eval.py all

Benchmarks (bundled):
    snippets/ + snippets_truth.json — 30 CENSUS-HWR surname word snippets
    cells/    + cells_truth.json    — 13 cell-level crops, hand-verified truth

Emits results.json: {model: {benchmark: {exact, near, n, preds}}}
"""
import json, os, sys
import editdistance

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHES = {
    "snippets": ("snippets", "snippets_truth.json"),
    "cells": ("cells", "cells_truth.json"),
}


def norm(s):
    return " ".join(str(s).replace(",", " ").replace("(X)", "").split()).lower().rstrip(".!,)")


def score(preds, truth):
    exact = near = 0
    for k, t in truth.items():
        d = editdistance.eval(norm(t), norm(preds.get(k, "")))
        exact += d == 0
        near += d <= 1
    return {"exact": exact, "near": near, "n": len(truth), "preds": preds}


def eval_qwen():
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    name = "Qwen/Qwen2.5-VL-7B-Instruct"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map="auto")
    from padding_guard import enforce_left_padding
    processor = enforce_left_padding(AutoProcessor.from_pretrained(name))
    out = {}
    for bench, (d, tf) in BENCHES.items():
        truth = json.load(open(os.path.join(HERE, tf)))
        preds = {}
        for k in truth:
            img = os.path.join(HERE, d, k if k.endswith(".jpg") else k + ".jpg")
            if not os.path.exists(img):
                img = os.path.join(HERE, d, k + ".png")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text":
                 "This is a cropped handwritten cell from a 1930s/1940s US census "
                 "microfilm. Transcribe exactly what is written, nothing else. "
                 "If empty, reply with an empty string."}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            imgs, vids = process_vision_info(messages)
            inputs = processor(text=[text], images=imgs, videos=vids,
                               padding=True, return_tensors="pt").to(model.device)
            ids = model.generate(**inputs, max_new_tokens=32)
            ids = ids[:, inputs.input_ids.shape[1]:]
            preds[k] = processor.batch_decode(ids, skip_special_tokens=True)[0]
        out[bench] = score(preds, truth)
    return out


def eval_got():
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = "stepfun-ai/GOT-OCR-2.0-hf"
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModel.from_pretrained(name, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16, device_map="auto").eval()
    out = {}
    for bench, (d, tf) in BENCHES.items():
        truth = json.load(open(os.path.join(HERE, tf)))
        preds = {}
        for k in truth:
            img = os.path.join(HERE, d, k if k.endswith(".jpg") else k + ".jpg")
            try:
                preds[k] = model.chat(tok, img, ocr_type="ocr")
            except Exception as e:  # keep going; report the miss
                preds[k] = f"<error: {e}>"
        out[bench] = score(preds, truth)
    return out


RUNNERS = {"qwen": eval_qwen, "got": eval_got}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = list(RUNNERS) if which == "all" else [which]
    results = {}
    if os.path.exists(os.path.join(HERE, "results.json")):
        results = json.load(open(os.path.join(HERE, "results.json")))
    for n in names:
        print(f"== {n}", flush=True)
        results[n] = RUNNERS[n]()
        for bench, r in results[n].items():
            print(f"   {bench}: exact {r['exact']}/{r['n']}, edit<=1 {r['near']}/{r['n']}")
        json.dump(results, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print("results.json written")
