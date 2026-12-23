# Local inference — Tier-2 on owned Apple silicon

DESIGN.md §7 has always carried the line that a 1940-fine-tuned open model on
our own GPU costs "electricity scale," and `docs/phase0.md` §7.4 prices the API
path from a measured escalation volume. The local path had no equivalent number:
nothing recorded how fast the fine-tuned model actually reads a crop. Without it,
"run it on our own hardware" was a hope with a plausible shape, not a plan.

This is that measurement.

**Headline: on hardware we already own, dollars stop being the constraint and
wall-clock becomes it.** Transcribing the entire Phase-0 ED locally costs about
1.4 cents and takes about 42 minutes. Transcribing Illinois costs about $173 and
takes about a year.

## What ran

| | |
|---|---|
| Hardware | Mac Studio, **M3 Ultra**, 28 cores (20P/8E), 96 GB unified memory |
| Backend | PyTorch **2.13.0** MPS, bf16, `transformers` **4.57.6** (pinned to the X3 eval version for comparability) |
| Model | `allenai/olmOCR-2-7B-1025` + **X3 `last/`** LoRA adapter (r=16, step 7750) |
| Protocol | exp1 **generic arm, frozen** — same prompt, 56 px short-side floor, `max_new_tokens=32` |
| Padding | left, enforced via `eval/gpu/padding_guard.py` (#66) |
| Workload | 1,000 real bordered cell crops from ED 53-51, stratified across all 7 `column_type`s, cut from the raw frames at the pipeline's own recorded crop boxes (`scripts/extract_cells.py`) |
| Harness | `scripts/local_infer_bench.py` |
| Model load | 5.9 s from local cache |

The crops matter. These are the actual escalated Tier-2 workload — bordered,
un-segmented cells straight off the microfilm frame — not the pre-segmented,
de-bordered word snippets the CRNN benchmark uses. Mean crop area 16,621 px,
matching `docs/phase0.md` §7.4 exactly, which confirms the extractor reproduces
the pipeline's geometry rather than approximating it.

## Throughput

| Batch | n | Seconds | **Crops/s** | s/page | Empty preds |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 38.13 | 3.36 | 301.5 | 0 |
| 8 | 128 | 27.70 | 4.62 | 219.0 | 0 |
| 16 | 128 | 21.18 | 6.04 | 167.5 | 0 |
| 32 | 128 | 19.20 | 6.67 | 151.8 | 0 |
| **64** | **128** | **17.82** | **7.18** | **140.9** | **0** |
| **64** | **512** | **70.34** | **7.28** | **139.0** | **0** |

Two things worth reading off this table.

**Batching barely helps.** 1 → 64 buys only 2.1×, and the curve is plainly
flattening by 32. On CUDA this workload would scale far better; MPS has no
continuous batching and the M3 Ultra is memory-bandwidth-bound on a 7B bf16
model, so larger batches mostly buy back per-call Python and processor overhead
rather than real parallelism. **Do not budget for a batching win here** — that
lever is close to spent, the same way it is on the API side (§7.4).

**Zero empty predictions at every batch size**, which is the #66 failure mode
not recurring. The left-padding guard is doing its job; the number is reported
per-trial precisely so a regression would be visible rather than silent.

The batch-64 rate reproduced across two independent trials at different sample
sizes (7.18 at n=128, 7.28 at n=512), so **~7.3 crops/s** is a stable figure
rather than a lucky run.

## Power — measured, not assumed

Sampled with `powermetrics` over 40 s of continuous batch-64 inference:

| | Package power (CPU+GPU+ANE) |
|---|---:|
| Idle baseline | ~9 W |
| **Under load, mean** | **101.8 W** |
| Under load, peak | 122.7 W |

Package power excludes RAM, SSD, fans and PSU conversion loss, so true wall draw
is higher — call it 140–160 W. Projections below are given at the measured
101.8 W and at a deliberately conservative 200 W. The gap between them is
financially irrelevant, which is itself the finding.

## What it costs and how long it takes

At 7.28 crops/s, 1,012 escalated cells/page (measured, §7.4), $0.20/kWh:

| Scope | Config | Wall clock | @102 W | @200 W |
|---|---|---:|---:|---:|
| **One ED (18 pp)** | all columns | **42 min** | **$0.014** | $0.028 |
| Illinois (219,590 pp) | all columns | 353 days | $173 | $339 |
| Illinois | column-selective (~25%) | **88 days** | **$43** | $85 |
| 1940 national (3.7M pp) | all columns | 16.3 years | $2,915 | $5,716 |
| 1940 national | column-selective | 4.1 years | $729 | $1,429 |

Compare the API path from `docs/phase0.md` §7.4: $0.5748/page baseline, or
$0.0294/page with all three levers (two of which are now implemented, not just
priced -- issue #93), i.e. **~$6,460 for the Illinois pilot**.

So local inference is **roughly 35× cheaper in dollars** than even the
fully-levered API path — and between 88 and 353 days slower for the same pilot.

## What this changes

**1. Model iteration is now effectively free.** A full re-transcription of the
Phase-0 ED is 42 minutes and 1.4 cents. That converts the expensive, gated loop
in #64/#87 — change the model, re-read the ED, re-grade — into something that
can run several times a day at no cost and with no operator authorization. This
is the most immediately useful consequence and it does not depend on any of the
projections above being right.

**2. For the pilot, the constraint flips.** DESIGN.md §7's first funding lever is
"falling compute costs — patience is a funding source." That argument now has a
concrete shape: an Illinois pilot on owned hardware is a ~3-month background job
at $43 (column-selective), against ~$6,460 on the API. If the pilot is not
time-critical, patience is worth about $6,417.

**3. National is out of reach on one machine**, at 4–16 years. Any national run
is either rented GPUs, many machines, or a much faster serving stack — not this
configuration.

## Backend parity — does MPS match the CUDA register?

Pinning `transformers==4.57.6` and exp1's frozen generic protocol (above)
only guarantees the *software* matches the exp1/exp1b/X3 register. It says
nothing about the *backend*: every register number (91.1% / 86.7% / 53.8%,
`docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/`) was produced on A100/H100
**CUDA**; this benchmark's throughput run was PyTorch **MPS** on Apple
silicon. bf16 accumulation order, attention kernel selection, and image
preprocessing can all differ between backends, and nothing had verified the
same adapter on the same crops produces the same predictions on both (#94).

That gap is now measured, not assumed. Same X3 `last/` adapter, same frozen
protocol, same 100-crop fixed set (`eval/gpu/benchmarks/parity-crops/`,
stratified across all 7 `column_type`s), one run each on the Mac Studio (MPS)
and a Lambda `gpu_1x_a100_sxm4` (CUDA), diffed prediction-by-prediction:

| | |
|---|---|
| **Exact-match rate** | **99/100 (99.0%)** |
| Mismatches | 1 — a low-confidence (`0.66`), genuinely ambiguous `relationship_to_head` cell; MPS read `sonne`, CUDA read `sonth`, and the pipeline's own live read of the same cell (not ground truth) was `Son` — neither backend matched it either |

Full methodology, raw predictions, and the diff report:
[`eval/local/parity/README.md`](../eval/local/parity/README.md).

**Read this as:** local accuracy numbers on this adapter and protocol can be
read against the CUDA register with a documented, measured ~1% backend
disagreement rate on ambiguous items — not as an unverified assumption. This
is a correctness check on a 100-crop sample, not a re-run of the 1,000-crop
throughput benchmark, and not a re-verification of the register's own
accuracy numbers (which still rest solely on the CUDA runs that produced
them). A future MLX backend (#92) is a much larger change than MPS→CUDA and
should run the same parity check before its numbers are read against the
register either.

## Caveats — read before quoting these numbers

- **This is `transformers.generate`, not a serving stack.** No vLLM, no
  continuous batching. Treat 7.3 crops/s as the floor a naive PyTorch
  deployment achieves. **MLX was tested (#92, below) and does not beat this
  floor** on this workload — the intuition that MLX is "typically well ahead
  of PyTorch MPS" did not hold here; see §"MLX (censusapi#92)" for the
  measured numbers and why.
- **No accuracy was measured in this run.** These 1,000 crops have no ground
  truth — the manifest's `pipeline_text` is the pipeline's own Tier-2 read, not
  truth, and grading against it would measure self-consistency. The X3 adapter's
  in-domain accuracy is still the open n=13 question (#64): 53.8% edit≤1 on raw
  bordered cells, against 83.3% for the live API pipeline. **Throughput being
  good does not make the local model good enough**, and nothing here should be
  read as saying it is.
- The two constants (1,012 cells/page; 219,590 Illinois pages) come from
  `docs/phase0.md` §7.4. Column-selective rows scale the cell count linearly,
  the same assumption §7.4 makes.
- Electricity at $0.20/kWh is a placeholder; substitute the real tariff.

## MLX (censusapi#92)

Raw measurement artifacts for everything in this section — both passes of every
throughput sweep, all four prediction dumps, and the per-crop equivalence
reports — are committed under [`eval/local/mlx/`](../eval/local/mlx/README.md),
same convention as [`eval/local/parity/`](../eval/local/parity/README.md) (#105)
and [`eval/local/`](../eval/local/README.md) (#91).

The hypothesis going in: MLX is Apple's own array framework, built around
unified memory, and is typically well ahead of PyTorch MPS for LLM/VLM
inference on Apple silicon. `mlx-vlm` (0.6.9) supports Qwen2.5-VL, and
olmOCR-2 is a Qwen2.5-VL fine-tune, so a 3–5× win looked plausible.

**Headline: it isn't there, at least not with `mlx-vlm` 0.6.9 out of the box.**
mlx-vlm wins decisively at batch 1 (~2.7× PyTorch), but it converts batch into
throughput far worse than PyTorch does (1.8× from batch 1 to 64, against
PyTorch's 6.6× from batch 1 to 128), so its best number lands *below* the
PyTorch-MPS floor measured in the same session. Getting there also required
writing an adapter converter mlx-vlm doesn't ship, and working around one
crashing bug and one throughput-limiting behavior in `mlx_vlm.generate.batch_generate`
— documented below because the next person hitting either will otherwise lose
the same hour we did. And once the two backends' outputs were actually
compared crop-for-crop (not just timed), they disagree far more often with the
X3 adapter loaded than without it — so this is not a validated drop-in
replacement for the PyTorch path, independent of speed.

### Adapter conversion: mlx-vlm has no PEFT importer

`mlx_vlm.load(model_id, adapter_path=...)` calls
`mlx_vlm.trainer.utils.apply_lora_layers`, which reads its **own**
`adapter_config.json` schema (`{"fine_tune_type": "lora", "lora_parameters":
{"rank", "dropout", "scale", "keys"}}`) and its own `adapters.safetensors`
naming — not `peft`'s. Pointing it straight at the X3 `last/` adapter fails
immediately: `ValueError: The adapter does not have lora params in the config`
(no top-level `rank`/`lora_parameters` key in a PEFT `LoraConfig` dump), and
even past that the weights file is named `adapter_model.safetensors`, not
`adapters.safetensors`, with transposed, differently-named tensors. **This is
the "establish that adapter support is missing" branch the issue allowed for
— except the fix turned out to be mechanical, not fundamental**, so
`scripts/convert_lora_mlx.py` does the conversion:

- **Scale**: PEFT's effective scale is `lora_alpha / r` (the X3 adapter has
  `use_rslora: false`, so no extra rescaling), which is exactly mlx-vlm's
  `_lora_scale(alpha, rank) = alpha / rank`. For X3 (`r=16, alpha=32`) that's
  `2.0` on both sides — no adjustment needed.
- **Orientation**: PEFT stores `lora_A.weight` as `(r, in_dim)` and
  `lora_B.weight` as `(out_dim, r)`. mlx-vlm's `LoRALinear` stores `lora_a` as
  `(in_dim, r)` and `lora_b` as `(r, out_dim)`. It's a plain transpose of each
  matrix, not a reparameterisation.
- **Key naming**: PEFT wraps every module in `base_model.model.` on top of the
  HF path `model.language_model.layers.{i}.{block}.{proj}`. mlx-vlm's own
  loader walks `model.language_model.named_modules()` (nested under
  `.model.layers` in its Qwen2.5-VL port) and prefixes with `language_model.`,
  landing on `language_model.model.layers.{i}.{block}.{proj}`. Both paths
  share the same `layers.{i}.{block}.{proj}` tail; the converter rebuilds the
  mlx key from `(layer_idx, block, proj)` rather than string-rewriting the PEFT
  key, so it isn't fragile to either library's outer wrapper naming.

```bash
python3 scripts/convert_lora_mlx.py \
    --peft-adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --out ~/models/exp2-x3-olmocr2-census-lora/last-mlx
```

**Verified bit-exact**, not just "loads without error": for a random input
vector, computing the LoRA delta both ways (PEFT's `scale*(x@A.T)@B.T` in
numpy vs. the converted `scale*(x@lora_a)@lora_b`) agrees to `2e-7` absolute
on values of magnitude `~0.1` — float32 rounding, nothing more. Whatever the
two backends' predictions disagree about below, it is not this conversion.

### Two mlx-vlm 0.6.9 issues found building the benchmark harness

1. **`batch_generate()` crashes on the canonical single-image-per-prompt
   calling convention.** Passing a pre-templated prompt (the output of
   `apply_chat_template(..., num_images=1)`, which is what `mlx_vlm.generate()`
   — the single-image path — expects) to `batch_generate()` double-applies the
   chat template, doubling the `<|image_pad|>` placeholder count per sample
   and crashing with `IndexError: index N is out of bounds for axis 0 with
   size N` in `Qwen2_5_VLProcessor.__call__`. Reproducible with as few as 2
   identical images. `batch_generate()` wants the **raw**, un-templated
   prompt and applies the template itself — confirmed against
   `mlx_vlm/evals/ocrbench.py`, the one place in the mlx-vlm source tree that
   calls `batch_generate` with real data, which passes raw question text.
   `scripts/mlx_infer_bench.py` does the same; the module docstring on
   `timed_run()` records this so it isn't rediscovered.
2. **Shape-grouped batching fragments on real crops.** `batch_generate`'s
   default `group_by_shape=True` groups same-shaped images together to avoid
   padding — a reasonable strategy for a dataset of mostly-uniform images. Real
   bordered census cell crops are the opposite: a name field is ~680 px wide,
   a single-digit code field is ~90 px wide, and no two crops in a batch of 64
   reliably share a shape. Every "group" collapses toward size 1, so the
   batch buys none of the parallelism it's meant to, while still paying the
   per-group Python/dispatch overhead — which is the likely explanation for
   mlx-vlm's near-flat batching curve in the table below (1.8× from batch 1 to
   batch 64, against PyTorch's 6.6× from batch 1 to batch 128).

### Throughput — same session, same crop set, both backends

Raw artifacts: [`eval/local/mlx/`](../eval/local/mlx/README.md) — every number
in this section comes from a committed `bench-*.json` in that directory.

Both engines were run on the **same 1,000-crop set PR #91 itself measured**
(so the PyTorch arm is directly comparable to the published 7.28 crops/s),
back-to-back in one session, and **every point was measured twice**; the table
reports best-of-2. That repetition is not ceremony: this session shared the
machine with other agents (load average 9–18 throughout), and a single
contended trial can be wildly wrong — the pass-A batch-64 PyTorch trial came
in at **1.37 crops/s**, sitting between 4.79 at batch 32 and 5.05 at batch
128, and is preserved in `bench-torch-x3-passA.json` rather than quietly
dropped.

**So read this table as a comparison, not as absolutes.** Contention can only
ever make a trial slower, which is why best-of-2 is the right estimator here
and why both arms were interleaved — but it also means the PyTorch column
sits below #91's uncontended 7.28 crops/s on the *identical crops with the
identical script*. That gap is the busy machine, not a regression. The
batch-1 PyTorch point is the most contention-sensitive of all (0.86 vs #91's
3.36) because per-call Python and processor overhead dominates there.

| Backend | Batch | Crops/s (best of 2) | vs same-backend batch-1 | vs PyTorch batch-64 (5.30) |
|---|---:|---:|---:|---:|
| PyTorch MPS, bf16 (+X3 adapter) | 1 | 0.86 | baseline | 0.16× |
| PyTorch MPS, bf16 (+X3 adapter) | 8 | 3.30 | 3.8× | 0.62× |
| PyTorch MPS, bf16 (+X3 adapter) | 16 | 4.36 | 5.1× | 0.82× |
| PyTorch MPS, bf16 (+X3 adapter) | 32 | 4.79 | 5.6× | 0.90× |
| **PyTorch MPS, bf16 (+X3 adapter)** | **64** | **5.30** | 6.2× | **1.00×** |
| PyTorch MPS, bf16 (+X3 adapter) | 128 | 5.71 | 6.6× | 1.08× (best overall) |
| mlx-vlm, bf16 (+X3 adapter, converted) | 1 | 2.36 | baseline | 0.45× |
| mlx-vlm, bf16 (+X3 adapter, converted) | 8 | 2.88 | 1.22× | 0.54× |
| mlx-vlm, bf16 (+X3 adapter, converted) | 16 | 3.29 | 1.39× | 0.62× |
| mlx-vlm, bf16 (+X3 adapter, converted) | 32 | 3.58 | 1.52× | 0.68× |
| mlx-vlm, bf16 (+X3 adapter, converted) | 64 | 4.21 | 1.78× | 0.79× (mlx-vlm's best) |
| mlx-vlm, bf16 (base model, no adapter) | 1 | 3.53 | baseline | 0.67× |
| mlx-vlm, bf16 (base model, no adapter) | 64 | 4.33 | 1.23× | 0.82× |
| mlx-vlm, 4-bit quant (base model, no adapter) | 1 | 4.21 | baseline | 0.79× |
| mlx-vlm, 4-bit quant (base model, no adapter) | 64 | 4.84 | 1.15× | 0.91× |

Reading this straight: **mlx-vlm's batch-1 crops/s is ~2.7× PyTorch's
batch-1** (fits the "MLX is fast for single-request latency" reputation),
**but mlx-vlm loses at every batch size from 8 up** — its own best number
(4.21 at batch 64) is 21% below PyTorch's batch-64 and 26% below PyTorch's
best, because the workload's own shape heterogeneity defeats mlx-vlm's
batching strategy (previous section). The two engines' *scaling* is the real
story: PyTorch converts batch into 6.6× throughput, mlx-vlm into 1.8×.
**Do not budget for an MLX throughput win on this workload without either a
different mlx-vlm batching mode or crops resized to a common shape before
batching** — which would itself change the workload being measured (see the
padding caveat on #66).

### Output equivalence — checked, and it does not hold with the adapter

Per the issue's own requirement, throughput is not the only question:
predictions from both backends on the *same crops* were diffed
(`--dump-preds` on both `scripts/local_infer_bench.py` and
`scripts/mlx_infer_bench.py`, then `scripts/preds_equivalence.py` —
normalized-lowercase exact-match plus `difflib` character-level ratio).

This check deliberately runs on the **100 crops already checked into the repo**
for #105's MPS-vs-CUDA parity run (`eval/gpu/benchmarks/parity-crops/images`),
batch 1 on both engines. Raw dumps and per-crop diffs:
[`eval/local/mlx/`](../eval/local/mlx/README.md).

| Model | n | Exact match | Mean similarity ratio | Report |
|---|---:|---:|---:|---|
| Base olmOCR-2-7B, no adapter | 100 | 77/100 (77%) | 0.921 | `equivalence-base.json` |
| **+ X3 adapter (converted)** | **100** | **56/100 (56%)** | **0.686** | `equivalence-x3.json` |

Reusing #105's crop set buys a control the numbers above would otherwise lack:
the PyTorch arm of this run agrees with #105's *committed* `parity-mps.json`
on **99/100** crops — different day, different batch size (1 vs 8), same
adapter and same crops. So the 56/100 MLX divergence is measured against a
PyTorch reference the repo has already accepted, not against a one-off run
that might itself have been the anomaly. For scale: MPS-vs-CUDA on these exact
crops agreed 99/100; MPS-vs-MLX agrees 56/100.

The base model already isn't a perfect cross-backend match (bf16 kernel
rounding differences on MPS vs Metal, amplified by 32-token greedy decoding —
a well-known effect, not a bug: at a close top-1/top-2 logit tie, a rounding
difference in the billionth place can flip the argmax, and the flip
compounds over the rest of the autoregressive rollout). What's notable is that
adding the X3 adapter makes it **worse**, not neutral — agreement drops 77% →
56% and mean similarity 0.92 → 0.69 on identical inputs, and **33 of the 100
crops match exactly on the base model but diverge once the adapter is
loaded** (e.g. `01078_L09.main_10_color_or_race.png`: both engines say `'w'`
un-adapted; with the adapter PyTorch says `'w'` and mlx-vlm says `'h'`). The
most likely explanation, given the adapter math is independently verified
bit-exact (previous section): the LoRA fine-tune pushes the model into a
regime with more closely-tied next-token candidates on ambiguous handwriting
— consistent with the X3 adapter's already-known middling accuracy (53.8%
edit≤1, #64) — which is exactly where cross-backend numeric noise does the
most damage to greedy decoding.

**Conclusion for anyone tempted to swap backends for speed: don't, not without
re-running accuracy eval on the MLX path specifically.** A "faster" backend
that agrees with the validated one only half the time is not interchangeable
with it, regardless of the crops/s number, and #92's own throughput numbers
above say this trade isn't even a speed win yet.

### Quantization — checked separately, not a throughput lever here

The issue asked for 4/8-bit quantization to be checked as its own lever,
distinct from and not bundled into the MLX-vs-PyTorch number above (it trades
accuracy — untested here, out of scope per the non-goals). One data point:
`mlx_vlm.convert -q --q-bits 4 --q-group-size 64` quantized the base model
from ~15 GB to 5.3 GB in under a minute. Throughput was then measured on the
**base model with and without quantization** — no adapter on either side, so
quantization is the only variable: **4.21 vs 3.53 crops/s at batch 1, 4.84 vs
4.33 at batch 64** (best-of-2, `bench-mlx-4bit-*.json` vs
`bench-mlx-base-*.json`). That is a modest gain of roughly the same size as
this session's own run-to-run spread — the two 4-bit batch-64 trials
themselves came in at 3.65 and 4.84 — and it still lands below the PyTorch
column. This is
consistent with the batching bottleneck being per-group dispatch overhead
(previous section), not memory bandwidth — quantization mainly buys back
memory footprint and load time here, not decode throughput, for this
short-generation (32 tokens), small-batch, heterogeneous-shape workload.
**4-bit accuracy was not evaluated** (no ground truth on these crops, #64) —
this is a throughput note only, not a recommendation.

### Cheap PyTorch levers (the issue's "also worth a look" list)

- **SDPA is already the default attention implementation** —
  `model.config._attn_implementation == "sdpa"` out of the box for
  `Qwen2_5_VLForConditionalGeneration` on this `transformers` version. No lever
  available here; it's already engaged.
- **`torch.compile` did not produce a usable number.** Wrapping
  `model.forward` in `torch.compile()` and calling `generate()` did not
  complete a single batch within a 100s budget, isolated (no concurrent GPU
  load). The likely cause: `generate()`'s autoregressive loop grows the
  KV-cache sequence length by one every step, and without a static cache
  configuration each new (batch, seq_len) shape triggers a fresh
  Dynamo/Inductor trace on the MPS backend — up to 32 recompiles for
  `max_new_tokens=32`. Making this viable needs `cache_implementation="static"`
  (and possibly `mode="reduce-overhead"` tuning), which is real engineering
  work, not a cheap look — left for a follow-up if `torch.compile` on MPS
  becomes worth the investment.
- **Batch 128 buys almost nothing over batch 64**: 5.71 crops/s vs 5.30 (see
  the main table above; the earlier draft of this section reported the pair
  the other way round, 5.25 vs 5.39, from an unretained run — the honest read
  across both is that the two points sit within a few percent of each other
  and of the session's run-to-run spread). Either way the conclusion is PR
  #91's: the batching lever is essentially spent by 32–64, and doubling the
  batch again is not where the next 2× comes from.

### Bottom line for #92

Given all of the above, the recommendation is: **stay on the PyTorch-MPS
floor from #91 for now.** MLX is not a drop-in win on this specific workload
(bordered, variable-aspect-ratio census cell crops, short 32-token
generations, LoRA-adapted 7B model) with `mlx-vlm` 0.6.9's out-of-the-box
`batch_generate`. It might still be worth revisiting if: mlx-vlm ships a
batching mode that tolerates heterogeneous image shapes without fragmenting
into singleton groups, or if the crops are resized/padded to a common shape
before batching (a workload change, not a backend swap) and the equivalence
gap is closed on the adapter model specifically — but that's meaningfully
more work than this issue's "try MLX" framing implied, and the throughput
case for doing that work doesn't currently exist.

## Reproducing

```bash
# 1. Extract real bordered crops from a transcribed ED (also serves #64)
python3 scripts/extract_cells.py \
    --ed data/derived/1940/il/livingston-county/53-51 \
    --raw data/raw/1940/il/livingston-county/53-51 \
    --out /tmp/bench --n 1000

# 2. Sweep batch sizes against the X3 adapter
python3 scripts/local_infer_bench.py --crops /tmp/bench/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --batches 1,8,16,32,64 --n 128 --out bench.json
# --dump-preds PATH additionally writes {filename: prediction} for the first
# batch-size trial, for cross-engine output-equivalence checks (censusapi#92)

# 3. Backend parity check (MPS vs CUDA) — see eval/local/parity/README.md
python3 scripts/backend_parity_check.py --crops eval/gpu/benchmarks/parity-crops/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --device mps --out parity-mps.json    # repeat with --device cuda on a GPU box
python3 scripts/backend_parity_diff.py parity-mps.json parity-cuda.json
```

Environment: a `--system-site-packages` venv with `transformers==4.57.6`, `peft`,
`torchvision`, `pyarrow`. Note that installing `torchvision` upgrades torch into
the venv (2.10 → 2.13 here); verify `torch.backends.mps.is_available()` after,
because a silently CPU-bound run would report a throughput number that looks
plausible and is wrong by an order of magnitude.

### Reproducing the MLX numbers (censusapi#92)

```bash
# 1. Convert the peft adapter to mlx-vlm's native format (one-time)
python3 scripts/convert_lora_mlx.py \
    --peft-adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --out ~/models/exp2-x3-olmocr2-census-lora/last-mlx

# 2. Sweep batch sizes, same crops/protocol as local_infer_bench.py
python3 scripts/mlx_infer_bench.py --crops /tmp/bench/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last-mlx \
    --batches 1,8,16,32,64 --n 128 --dump-preds mlx_preds.json --out mlx_bench.json

# 3. Cross-engine output equivalence, on the checked-in 100-crop parity set
python3 scripts/local_infer_bench.py --crops eval/gpu/benchmarks/parity-crops/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --batches 1 --n 100 --dump-preds preds-torch-x3.json
python3 scripts/mlx_infer_bench.py --crops eval/gpu/benchmarks/parity-crops/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last-mlx \
    --batches 1 --n 100 --dump-preds preds-mlx-x3.json
python3 scripts/preds_equivalence.py preds-torch-x3.json preds-mlx-x3.json \
    --label-a pytorch-mps --label-b mlx-vlm --out equivalence-x3.json
# (drop --adapter from both benchmark commands for the base-model row)

# 4. Optional: quantize the base model as a separate lever (no adapter — see
#    "Quantization" above for why the adapter is deliberately left out)
python3 -m mlx_vlm convert --hf-path allenai/olmOCR-2-7B-1025 \
    --mlx-path ~/models/olmocr2-mlx-4bit -q --q-bits 4 --q-group-size 64
python3 scripts/mlx_infer_bench.py --crops /tmp/bench/images \
    --model ~/models/olmocr2-mlx-4bit --batches 1,64 --n 128
```

Raw outputs of every run quoted above are committed under
[`eval/local/mlx/`](../eval/local/mlx/README.md) — including both passes of
each throughput sweep (the section reports best-of-2), the four `--dump-preds`
dumps, and the per-crop equivalence reports. Run each throughput sweep twice
and prefer the faster trial: contention from anything else on the machine can
only ever make a trial slower, and this session caught one contended trial
reporting 1.37 crops/s where its repeat gave 5.30.

Environment: a separate `pip install mlx-vlm` venv (kept apart from the
PyTorch venv above — installing it does not touch torch, but keeping the two
GPU-heavy stacks isolated avoids a repeat of the torchvision-upgrades-torch
trap). `mlx_vlm.load(model_id, adapter_path=...)` downloads/loads the
unquantized bf16 weights straight from the HF cache — no separate
`mlx-community` conversion is needed for the *base* model, only for
quantization (step 3) or the LoRA adapter (step 1).
