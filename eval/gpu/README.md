# GPU model-eval harness (2026-07-30 SOTA OCR sweep)

Everything behind the "SOTA open models on rented GPU" rows in
`docs/tier2-model-matrix.md`. Runs on a Lambda A10/A100 instance.

- `run_eval.py` — v1 harness (Qwen2.5-VL, GOT via legacy API)
- `eval2.py` — v2 harness: qwen3vl, olmocr2, nanonets, got, hunyuan, paddle,
  deepseek; defensive runners (DNF-with-reason, never fake zeros)
- `benchmarks/snippets/` + `snippets_truth.json` — 30 CENSUS-HWR surname
  word snippets (not included here: the dataset has no licence that allows redistribution), FamilySearch-index labels
- `benchmarks/cells/` + `cells_truth.json` — 13 cell crops from ED 53-51
  frame 01077 (NARA, public domain), hand-verified truth
- `results-run1.json` / `results-run2.json` — raw predictions per model
- `padding_guard.py` — harness guards from the #66 postmortem: forces
  `padding_side='left'` (right-padded batched decoder-only generation
  silently empties every short sequence) and fails any benchmark whose
  empty-prediction rate exceeds a third (`CENSUS_EVAL_ALLOW_EMPTY=1`
  overrides, only after reading raw predictions). Wire both into every new
  harness before trusting a single number.

## Lambda environment recipe (the part that cost hours)

The stock image has: user-site transformers 5.x whose lazy imports mask real
errors as `ModuleNotFoundError: AutoProcessor`; a pre-9.1 system Pillow
(no `Image.Resampling`); numpy-1-built system torch that breaks if pip drags
in numpy 2. Working setup:

    python3 -m venv ~/venvA --system-site-packages   # reuse system torch/CUDA
    ~/venvA/bin/pip install "transformers==4.57.6" accelerate qwen-vl-utils \
        editdistance "jinja2>=3.1" "pillow>=10" "numpy<2" sentencepiece einops

Run: `~/venvA/bin/python eval2.py qwen3vl olmocr2 nanonets got hunyuan paddle`
DeepSeek-OCR needs `transformers==4.46.3` in a second venv and still DNFs on
the eager-attention path (wants its vllm/flash-attn deployment). HunyuanOCR
needs transformers 5.x (third venv) + AutoModelForImageTextToText.

Instance hygiene: launch via API, ALWAYS terminate after pulling results —
creds at `~/.lambda/credentials.env`, ssh key name `mac-studio`.
