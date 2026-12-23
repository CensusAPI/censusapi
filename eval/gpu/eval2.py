"""SOTA OCR-specialist sweep v2 — CensusAPI benchmarks.

Each runner is defensive: a model that fails to load or infer records a DNF
with the reason instead of a fake zero. Results merge into results2.json.

Env A (transformers >= 4.57): qwen3vl, olmocr2, nanonets, got, hunyuan, paddle
Env B (transformers == 4.46.3): deepseek

Usage: python3 eval2.py qwen3vl olmocr2 ...
"""
import gc, json, os, sys, traceback
import editdistance

from padding_guard import check_empty_rate, enforce_left_padding

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHES = {"snippets": ("snippets", "snippets_truth.json"),
           "cells": ("cells", "cells_truth.json")}

PROMPT = ("This is a cropped handwritten cell from a 1930s/1940s US census "
          "microfilm. Transcribe exactly what is written, nothing else — no "
          "commentary, no markdown. If empty, reply with an empty string.")


def norm(s):
    s = str(s).strip()
    for tok in ("```", "**", "<|im_end|>"):
        s = s.replace(tok, "")
    return " ".join(s.replace(",", " ").replace("(X)", "").split()).lower().rstrip(".!,)")


def img_paths():
    out = {}
    for bench, (d, tf) in BENCHES.items():
        truth = json.load(open(os.path.join(HERE, tf)))
        items = []
        for k in truth:
            p = os.path.join(HERE, d, k if k.endswith((".jpg", ".png")) else k + ".jpg")
            if not os.path.exists(p):
                p = os.path.join(HERE, d, k + ".png")
            items.append((k, p))
        out[bench] = (items, truth)
    return out


def score_all(predict):
    """predict(path) -> text. Returns {bench: {exact, near, n, preds}}."""
    out = {}
    for bench, (items, truth) in img_paths().items():
        preds = {}
        for k, p in items:
            try:
                preds[k] = predict(p)
            except Exception as e:
                preds[k] = f"<error: {type(e).__name__}: {e}>"[:120]
        check_empty_rate(preds, label=bench)
        exact = near = 0
        for k, t in truth.items():
            d = editdistance.eval(norm(t), norm(preds.get(k, "")))
            exact += d == 0
            near += d <= 1
        out[bench] = {"exact": exact, "near": near, "n": len(truth), "preds": preds}
    return out


def qwen_family(name, min_pixels=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map="auto")
    kw = {}
    if min_pixels:
        kw = {"min_pixels": min_pixels, "max_pixels": 1280 * 28 * 28}
    processor = enforce_left_padding(AutoProcessor.from_pretrained(name, **kw))

    def predict(path):
        from qwen_vl_utils import process_vision_info
        messages = [{"role": "user", "content": [
            {"type": "image", "image": path},
            {"type": "text", "text": PROMPT}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(messages)
        inputs = processor(text=[text], images=imgs, videos=vids,
                           padding=True, return_tensors="pt").to(model.device)
        ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        ids = ids[:, inputs.input_ids.shape[1]:]
        return processor.batch_decode(ids, skip_special_tokens=True)[0]
    return predict


def run_qwen3vl():
    return score_all(qwen_family("Qwen/Qwen3-VL-8B-Instruct"))


def run_olmocr2():
    return score_all(qwen_family("allenai/olmOCR-2-7B-1025"))


def run_nanonets():
    return score_all(qwen_family("nanonets/Nanonets-OCR2-3B"))


def run_got():
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    name = "stepfun-ai/GOT-OCR-2.0-hf"
    model = AutoModelForImageTextToText.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(name)

    def predict(path):
        inputs = processor(path, return_tensors="pt").to(model.device)
        ids = model.generate(**inputs, do_sample=False,
                             tokenizer=processor.tokenizer,
                             stop_strings="<|im_end|>", max_new_tokens=48)
        return processor.decode(ids[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)
    return score_all(predict)


def run_hunyuan():
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    name = "tencent/HunyuanOCR"
    processor = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

    def predict(path):
        from PIL import Image
        messages = [{"role": "user", "content": [
            {"type": "image", "image": path},
            {"type": "text", "text": PROMPT}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[Image.open(path).convert("RGB")],
                           return_tensors="pt").to(model.device)
        ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        return processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0]
    return score_all(predict)


def run_paddle():
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    name = "PaddlePaddle/PaddleOCR-VL"
    processor = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

    def predict(path):
        from PIL import Image
        messages = [{"role": "user", "content": [
            {"type": "image", "image": path},
            {"type": "text", "text": "OCR:"}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[Image.open(path).convert("RGB")],
                           return_tensors="pt").to(model.device)
        ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        return processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0]
    return score_all(predict)


def run_deepseek():
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = "deepseek-ai/DeepSeek-OCR"
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModel.from_pretrained(name, trust_remote_code=True,
                                      _attn_implementation="eager",
                                      torch_dtype=torch.bfloat16).cuda().eval()

    def predict(path):
        res = model.infer(tok, prompt="<image>\nFree OCR.", image_file=path,
                          output_path="/tmp/dsocr", base_size=640, image_size=640,
                          crop_mode=False, save_results=False)
        return res if isinstance(res, str) else str(res)
    return score_all(predict)


RUNNERS = {"qwen3vl": run_qwen3vl, "olmocr2": run_olmocr2, "nanonets": run_nanonets,
           "got": run_got, "hunyuan": run_hunyuan, "paddle": run_paddle,
           "deepseek": run_deepseek}

if __name__ == "__main__":
    results = {}
    rp = os.path.join(HERE, "results2.json")
    if os.path.exists(rp):
        results = json.load(open(rp))
    for n in sys.argv[1:]:
        print(f"== {n}", flush=True)
        try:
            results[n] = RUNNERS[n]()
            for bench, r in results[n].items():
                print(f"   {bench}: exact {r['exact']}/{r['n']}, edit<=1 {r['near']}/{r['n']}", flush=True)
        except Exception as e:
            results[n] = {"dnf": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
            print(f"   DNF: {type(e).__name__}: {e}", flush=True)
        json.dump(results, open(rp, "w"), indent=1)
        try:
            import torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
    print("results2.json written", flush=True)
