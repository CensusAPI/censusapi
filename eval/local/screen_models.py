#!/usr/bin/env python3
"""Zero-shot screen of open OCR models on the committed census crops.

One model per process, batched and left-padded (#66). Three crop sets:

  snippets  30 surname snippets, human-index labels      -> accuracy
  cells     13 raw bordered cells, hand-verified          -> accuracy
  parity    100 raw bordered cells, NO ground truth       -> *agreement* with the
            pipeline's earlier Tier-2 API read, on cells it read as non-blank

Never quote the parity number as accuracy: the reference is itself a model.

Two prompts: ``shared`` is eval/gpu/eval2.py's prompt verbatim (comparable with
docs/tier2-model-matrix.md); ``field`` also names the census column being read.
Snippets have no column, so they only run under ``shared``.

  python eval/local/screen_models.py zai-org/GLM-OCR --out glm.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GPU = ROOT / "eval" / "gpu"
sys.path.insert(0, str(GPU))
from padding_guard import enforce_left_padding  # noqa: E402

SHARED = ("This is a cropped handwritten cell from a 1930s/1940s US census "
          "microfilm. Transcribe exactly what is written, nothing else — no "
          "commentary, no markdown. If empty, reply with an empty string.")
FIELD = ("This is one handwritten cell cropped from the \"{column}\" column of a "
         "1940 US census form. Transcribe exactly what is written, nothing else — "
         "no commentary, no markdown. If empty, reply with an empty string.")


def norm(s):
    """Same normalization as eval/gpu/eval2.py."""
    s = str(s).strip()
    for tok in ("```", "**", "<|im_end|>"):
        s = s.replace(tok, "")
    return " ".join(s.replace(",", " ").replace("(X)", "").split()).lower().rstrip(".!,)")


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def load_items():
    items = []
    for bench in ("snippets", "cells"):
        truth = json.loads((GPU / f"{bench}_truth.json").read_text())
        for key, t in truth.items():
            base = GPU / "benchmarks" / bench
            hits = [p for p in (base / key, base / f"{key}.jpg", base / f"{key}.png")
                    if p.is_file()]
            if not hits:
                raise SystemExit(f"missing crop for {bench}/{key}")
            col = key.split("_", 1)[1].replace("_", " ") if bench == "cells" else None
            items.append(dict(bench=bench, key=key, path=hits[0], truth=t, column=col,
                              kind=bench))
    parity = GPU / "benchmarks" / "parity-crops"
    for c in json.loads((parity / "manifest.json").read_text())["cells"]:
        items.append(dict(bench="parity", key=c["image"], path=parity / "images" / c["image"],
                          truth=c["pipeline_text"], kind=c["column_type"],
                          column=c["column_name"].replace("_", " ")))
    return items


def summarize(rows):
    out = {}
    for r in rows:
        if r["bench"] == "parity" and not norm(r["truth"]):
            s = out.setdefault("parity/blank-ref", dict(n=0, empty=0))
            s["n"] += 1
            s["empty"] += not norm(r["pred"])
            continue
        d = edit(norm(r["truth"]), norm(r["pred"]))
        names = [r["bench"]] + ([f"parity/{r['kind']}"] if r["bench"] == "parity" else [])
        for name in names:
            s = out.setdefault(name, dict(n=0, exact=0, near=0, empty=0))
            s["n"] += 1
            s["exact"] += d == 0
            s["near"] += d <= 1
            s["empty"] += not norm(r["pred"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min-side", type=int, default=56, help="upscale short side to this")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int, help="smoke test: first N items per arm")
    a = ap.parse_args()

    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dev = "mps" if torch.backends.mps.is_available() else "cuda"
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    proc = enforce_left_padding(AutoProcessor.from_pretrained(a.model))
    load_s = time.time() - t0

    def image(p):
        im = Image.open(p).convert("RGB")
        k = a.min_side / min(im.size)
        return im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS) if k > 1 else im

    items = load_items()
    result = dict(model=a.model, transformers=transformers.__version__, torch=torch.__version__,
                  device=dev, batch=a.batch, min_side=a.min_side, load_s=round(load_s, 1), arms={})
    for arm in ("shared", "field"):
        todo = [i for i in items if arm == "shared" or i["column"]][: a.limit]
        rows, t0 = [], time.time()
        for s in range(0, len(todo), a.batch):
            chunk = todo[s:s + a.batch]
            convs = [[{"role": "user", "content": [
                {"type": "image", "image": image(i["path"])},
                {"type": "text", "text": SHARED if arm == "shared"
                 else FIELD.format(column=i["column"])}]}] for i in chunk]
            kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True,
                      return_tensors="pt", enable_thinking=False)
            enc = proc.apply_chat_template(convs, processor_kwargs={"padding": True}, **kw)
            enc.pop("token_type_ids", None)
            enc = {k: (v.to(dev, torch.bfloat16) if v.is_floating_point() else v.to(dev))
                   for k, v in enc.items() if hasattr(v, "to")}
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False)
            texts = proc.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            rows += [dict(bench=i["bench"], kind=i["kind"], key=i["key"], truth=i["truth"], pred=t)
                     for i, t in zip(chunk, texts)]
        sec = time.time() - t0
        result["arms"][arm] = dict(seconds=round(sec, 1), crops_per_s=round(len(rows) / sec, 2),
                                   scores=summarize(rows), rows=rows)
        print(a.model, arm, f"{len(rows) / sec:.1f} crops/s", json.dumps(summarize(rows)), flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
