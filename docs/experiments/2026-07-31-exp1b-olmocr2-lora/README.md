# Experiment 1b — scaled LoRA rematch of olmOCR-2-7B on CENSUS-HWR (2026-07-31)

Operator-authorized run (#59), the rematch specced by exp1's levers: more
capacity (r=32), more data (248k rows), 2 epochs, plus the native-protocol base
arm #59 asked for. Question: does scaling close exp1's gap to the census-trained
BYU CRNN (93% edit≤1 on the snippet benchmark)?

**Headline: an eval-harness defect found during this run invalidated exp1's
published numbers** (#66). Every figure below is a corrected re-measurement of
base, exp1, and exp1b under one protocol. Instance terminated 2026-08-01
04:17:51Z, verified 0 running; spend ≈ $48 of a $100 authorization.

## Run

| | |
|---|---|
| Base model | `allenai/olmOCR-2-7B-1025` (Apache-2.0; base Qwen2.5-VL-7B-Instruct, Apache-2.0) |
| Method | LoRA **r=32, α=64**, LLM q/k/v/o/gate/up/down_proj only, vision tower frozen, bf16, grad ckpt |
| Data | **248,000** crops (`train.jsonl`), 2,000 held-out val, confidence floor **0.95**, 69% machine-labelled |
| Field mix | surname 30.9% (**1930** census) / occupation 30.9% / education 30.9% / industry 7.4% (1940) |
| Schedule | 2 epochs, 7,750 steps, ~12h25m on Lambda 1×H100 PCIe |
| Final eval_loss | 0.0161 @ step 7500 (from 0.1048 @ 500), monotonic after a single blip at 5000 |
| Adapter | `~/models/exp1b-olmocr2-census-lora/final` (Mac Studio, 383 MB, SHA-256 verified against remote; not in git) |
| Cost | ≈ $48 (within the $100 authorization) |

**Four things changed vs exp1** (r 16→32, α 32→64, epochs 1→2, data 198k→248k),
so no single-factor attribution is possible for the exp1→exp1b deltas.

## Protocol (stated in full — the defect below is why)

**Generic arm** (byte-for-byte exp1's protocol except padding): prompt
*"Transcribe the handwritten text in this image. Respond with only the
transcription, nothing else."*; `max_new_tokens=32`; greedy decode; images
upscaled so min side ≥ 56px; batch 32; predictions scored raw (no
postprocessing) after `norm()` (lowercase, comma/whitespace collapse);
`tokenizer.padding_side='left'` — the corrected setting. exp1's published run
used the model's shipped default (right), which is the defect.

**Native arm**: olmOCR-2's own document-OCR protocol — prompt verbatim from
`allenai/olmocr :: prompts.py::build_no_anchoring_v4_yaml_prompt()`, images
resized to 1288px on the longest side (a large upscale of word crops, by
design — it is the model card's page-rendering scale), `max_new_tokens=192`
(the mandated YAML front matter alone is ~50–60 tokens), batch 8, left-pad.
The front matter is stripped before scoring (`strip_front_matter()`,
unit-tested against well-formed / truncated / fenced / absent cases; raw output
retained in the JSON). **The postprocessing asymmetry is deliberate**: only the
native arm is instructed to emit front matter, and scoring it raw would
misread the protocol as ~0%.

**Test sample**: the same seed-41 shuffle of CENSUS-HWR `test.tsv` as exp1
(same 2,000 rows, never seen in training). The native arm's test column is the
**first 300 rows of that same shuffle** — a strict prefix, so it nests inside
the 2,000-row generic runs rather than being a differently-drawn sample.

## The harness defect

`eval_exp1.py` never set `padding_side`. Batched decoder-only generation with
right-padding makes `generate()` resume from pad positions, so every sequence
shorter than the batch max emits an **empty string**. Even with identical
prompts, image-token counts vary per item, so nearly every batch is affected.
Transformers warns about exactly this on every call. exp1's published numbers
**reproduce exactly** under the old right-padded protocol (16/30 snippets,
2/13 cells, 725/2000 test exact — `eval_exp1_rightpad.json`): a protocol
defect, not a data error, and reproducibility confirmed determinism, not
validity. Full writeup: **#66**.

## Results — corrected matrix (left-pad, generic prompt)

exp1b/base from `eval_results_1b_leftpad.json`; exp1 from `eval_exp1_leftpad.json`.

| benchmark | base | exp1 LoRA | exp1b LoRA | BYU CRNN |
|---|---|---|---|---|
| snippets (30) exact | 23.3% (7) | 56.7% (17) | **70.0%** (21) | ~77% |
| snippets edit≤1 | 70.0% (21) | 73.3% (22) | **86.7%** (26) | **93%** (28) |
| cells (13, raw bordered) exact | 30.8% (4) | 46.2% (6) | 46.2% (6) | 0% |
| cells edit≤1 | 53.8% (7) | **69.2%** (9) | 61.5% (8) | 0% |
| CENSUS-HWR test (2k) exact | 32.8% (655) | 71.2% (1423) | **75.9%** (1518) | — |
| test edit≤1 | 67.3% (1346) | 89.3% (1786) | **90.9%** (1818) | —* |

\* The CENSUS-HWR paper reports CER only (mean 4.65%, 10-fold CV); no
word-level test-set bar exists. The CRNN's verified word-level bar is our own
28/30 measurement on in-domain snippets.

- exp1's "+60pts edit≤1 over base" becomes **+3.3** for exp1, **+16.7** for
  exp1b — corrected base is a far stronger control (70.0%, consistent with the
  model matrix's zero-shot figure; the old "base emits empty strings" reading
  was the padding artifact).
- exp1b's remaining snippet misses are near-miss letterform confusions
  (`hannon`←harmon, `buckt`←becket, `waller`←walls, `stevena`←sterens), not junk.

### Native protocol — exp1's §5.3 lever is REFUTED

| arm | native edit≤1 | generic edit≤1 |
|---|---|---|
| base, snippets | 10.0% (3/30) | 70.0% |
| base, cells | 38.5% (5/13) | 53.8% |
| base, test (n=300 prefix) | 43.0% (129) | 67.3% |
| exp1b, snippets | 23.3% (7/30) | 86.7% |
| exp1b, cells | 38.5% (5/13) | 61.5% |
| exp1b, test (n=300 prefix) | 57.0% (171) | 90.9% |

The hypothesis that base was handicapped by a non-native prompt is not merely
unverified — it is backwards. Under its own protocol the base model is **much
worse** on isolated word crops, and the failures are **confident
hallucinations**, not parse errors: base emits `Lunch`, `Chandler`,
`Flanigan`, `Canada` for `thom`, `ausley`, `harmon`, `combs`. Raw outputs were
inspected; the front-matter stripper is not the cause.

### eval_loss is not a quality signal here

`val.jsonl` carries the same 0.95 confidence floor and 69% machine-labelled
mix as training, so it measures the easy filtered distribution. eval_loss
halved vs exp1 (0.0321 → 0.0161) while right-padded benchmark scores
collapsed — the two are uncoupled. Do not compare eval_loss across runs whose
sampled pools differ. See #62.

### Padding robustness differs by adapter

exp1 scores 73.3% snippets edit≤1 under **both** padding sides; exp1b scores
20.0% right / 86.7% left. Intermediate checkpoints (4500, 6000) were also
~16.7% right-padded, so the brittleness appears well before end of training,
ruling out end-state overfitting as the cause. See **#69**.
Full offline per-item analysis (morphology, field breakdown, hypothesis
register): [`padding-robustness-analysis.md`](padding-robustness-analysis.md).

### Label provenance and selection effects (#63)

Carried here from the start rather than as an afterthought: **~69% of the
training signal is CRNN-distilled** (CENSUS-HWR §5 — only names and dates
were human-transcribed; education/occupation/industry labels came from BYU's
own model), so on those fields the student trains against the teacher's
answer key. **The surname slice is the easiest ~15% of the pool** (the 0.95
global floor against a surname confidence median of 0.879 selects a thin easy
tail). And the **era mix is split**: surname crops are 1930 census, the other
~69% of training mass is 1940 fields. These bound what the corpus can teach
regardless of capacity — the same conclusion the eval_loss caveat above
points to — and are the deeper case for the FamilySearch weak-label lever.

## Verdict

**Bar still not met, but the thesis is stronger than exp1 suggested — and the
protocol finding dominates the run.**

1. **exp1b closes most of the snippet gap**: 86.7% vs the CRNN's 93% is
   **6.3 points** — 26/30 vs 28/30, two items on this small benchmark — not
   the 19.7-point gap exp1's contaminated record implied. On the 2k test
   sample it reaches 90.9% edit≤1 / 75.9% exact.
2. **The native-prompt lever (exp1's lever #2) is refuted**, with the failure
   mode identified (confident hallucination on sub-page crops).
3. **Scaling helped snippets/test but not cells**: 61.5% edit≤1 vs exp1's
   69.2% (8 vs 9 of 13). With four config changes at once and n=13, this is
   not attributable — expanding the cells benchmark is #64.
4. **The run's most valuable output is the protocol correction itself**:
   corrected baselines for all three models, and the padding-robustness
   asymmetry (#69).

## Next levers (for any rematch)

1. **Digit/age + given-name weak labels** from the FamilySearch index — still
   the top lever; blocked on the operator's index extract (#4).
2. **Expand the cells benchmark** (#64) before optimizing against it — n=13
   cannot distinguish 61.5% from 69.2%.
3. **Single-change ablation** if attribution matters: exp1b moved four knobs
   at once.
4. **Two-tier architecture stands** (docs/architecture-v2.md): CRNN remains
   the bulk engine on covered word fields; exp1b is the strongest
   open-weights engine measured on our distribution.

## Files

| file | what |
|---|---|
| `eval_results_1b_leftpad.json` | exp1b + base, **left-pad**, generic, all 3 benchmarks — the corrected numbers |
| `eval_results_1b.json` | exp1b + base, right-pad, generic (contaminated; kept for audit) |
| `eval_results_1b_native.json` | base + exp1b, left-pad, **native** protocol (test n=300 prefix) |
| `eval_exp1_rightpad.json` | exp1 adapter under the old protocol — reproduces published exactly |
| `eval_exp1_leftpad.json` | exp1 adapter, corrected |
| `diag_leftpad.json` | base + exp1b padding control on snippets+cells |
| `diag_KEEP-checkpoint-{4500,6000}.json` | mid-training checkpoints, right-pad (ruled out overfitting) |
| `eval_exp1b_v2.py` | eval harness: protocol arms, `--padding-side`, `--limit`, `--benches` |
| `train_lora.py`, `prepare_data.py` | training + data prep as run |
| `trainer_state.json`, `train.log` | full loss history |
| `*.log` | raw eval logs |

## Open issues from this run

#66 (padding defect), #68 (paper correction), #69 (robustness asymmetry),
#61 (checkpoint retention), #62 (confidence floor), #63 (exp1 provenance
addendum), #64 (expand cells benchmark), #65 (CENSUS-HWR license).
