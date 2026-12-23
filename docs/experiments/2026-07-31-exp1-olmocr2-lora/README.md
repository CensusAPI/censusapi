# Experiment 1 — LoRA fine-tune of olmOCR-2-7B on CENSUS-HWR (2026-07-31)

Operator-authorized run (#58; specced in #24). Question: can a fine-tuned
modern open VLM outperform the census-trained BYU CRNN (93% edit≤1 on our
snippet benchmark), while also working on raw bordered cell crops where the
CRNN scores 0/13?

> **⚠️ Correction (2026-08-01).** The original results in this record were
> contaminated by an eval-harness defect: `eval_exp1.py` never set
> `tokenizer.padding_side`, and right-padded batched decoder-only generation
> makes every sequence shorter than the batch max emit an empty string (#66).
> The published numbers reproduce exactly under the defective protocol
> (`../2026-07-31-exp1b-olmocr2-lora/eval_exp1_rightpad.json`) — a protocol
> defect, not a data error. All arms were re-measured with
> `padding_side='left'` during exp1b; the corrected results below replace the
> originals, which are retained further down for the audit trail.

## Run

| | |
|---|---|
| Base model | `allenai/olmOCR-2-7B-1025` (Qwen2.5-VL-7B arch) |
| Method | LoRA r=16 α=32, LLM q/k/v/o/gate/up/down_proj only (47.6M params, 0.57%), vision tower frozen, bf16, grad ckpt |
| Data | 200k CENSUS-HWR crops, **train split only** (metadata.tsv ⋈ train.tsv), confidence-filtered (787k pool), stratified: education 60,477 / surname 60,476 / occupation 60,476 / industry 18,571; 2k held-out val |
| Augmentation | 35% of samples wrapped in synthetic cell borders/margins/grid lines/contrast/rotation (the #24 "our crop distribution" requirement) |
| Hardware | Lambda 1×H100 PCIe (us-west-3), 4h35m train + ~1h setup/eval |
| Cost | ≈ $18 (within the $15–25 authorization) |
| Loss | train 1.13 → 0.035; eval 0.097 → 0.032 (steps 500→3000, monotonic — but see the eval_loss caveat in the exp1b record) |
| Artifacts | adapter at `~/models/exp1-olmocr2-census-lora/final` (Mac Studio, 208 MB — not in git); scripts + eval results + trainer state in this directory |

## Results — corrected (left-pad; `../2026-07-31-exp1b-olmocr2-lora/eval_exp1_leftpad.json`)

| Benchmark | base olmOCR-2* | LoRA | BYU CRNN bar |
|---|---|---|---|
| snippets (30) exact | 23.3% (7) | **56.7%** (17) | ~77% |
| snippets edit≤1 | 70.0% (21) | **73.3%** (22) | **93%** ← not met |
| cells (13, raw bordered) exact | 30.8% (4) | **46.2%** (6) | 0% |
| cells edit≤1 | 53.8% (7) | **69.2%** (9) | 0% ← met |
| CENSUS-HWR test 2k sample exact | 32.8% (655) | **71.2%** (1423) | — |
| CENSUS-HWR test 2k edit≤1 | 67.3% (1346) | **89.3%** (1786) | n/a** |

\* Same generic transcription prompt as the LoRA, left-padded. The original
record claimed zero-shot olmOCR-2 "emits empty strings / `<tool_call>`
fragments" under this prompt and treated the model matrix's 70% zero-shot
figure as protocol-incomparable — both observations were the padding artifact.
Corrected base scores 70.0% edit≤1, consistent with the matrix.

\** The CENSUS-HWR paper reports character error rate only (mean 4.65% CER,
10-fold CV) — no word-level edit-distance metric exists for the full test set;
the CRNN's verified word-level bar is our own 28/30 = 93% edit≤1 measurement
on in-domain snippets.

### Original (contaminated) results — retained for audit only

From `eval_results.json` in this directory (right-padded; do not cite):

| Benchmark | base olmOCR-2 | LoRA |
|---|---|---|
| snippets exact / edit≤1 | 3.3% / 13.3% | 53.3% / 73.3% |
| cells exact / edit≤1 | 7.7% / 30.8% | 15.4% / 53.8% |
| test 2k exact / edit≤1 | 13.2% / 40.5% | 36.2% / 79.7% |

The contamination suppresses arms unevenly (exp1's snippets edit≤1 happens to
be identical under both padding sides; base collapses), which is what made
"+60pts over base" look real. See #69 for the padding-robustness asymmetry.

## Verdict (corrected)

**Success bar half-met; the headline gain was mostly a harness artifact.**

1. **Fine-tuning gains are real but modest where it matters**: +3.3pts edit≤1
   over base on snippets (not the +60 originally claimed) and +22.0 on the 2k
   test. The large, genuine gains are in **exact match** (23.3→56.7 snippets,
   32.8→71.2 test): the LoRA mostly converts near-misses into exact reads
   rather than rescuing failures.
2. **The CRNN was not beaten on its home domain** (73.3% vs 93% on snippets).
   Misses are near-misses (d=2 letterform confusions: `thorn`←thom,
   `hannon`←harmon), not junk. (These examples survive the correction.)
3. **Functional on raw bordered cells** (69.2% edit≤1 — better than
   originally reported) where the CRNN is structurally 0%: the augmentation
   transferred. The original explanation that "every digit/age and
   single-character cell returns an empty string" was the padding artifact —
   corrected, digit/age cells mostly read exactly (`57`✓, `24`✓); the
   remaining misses are multi-word name/occupation fields
   (`Zollinger, Lee W`→`robbins`, `Hired man`→`freedman`) and one
   single-char (`F`→`0`). The #24 corpus-coverage gap is narrower than first
   claimed; #64 (bigger cells benchmark) is needed before drawing conclusions
   at n=13.

## Addendum (2026-08-01): label provenance and selection effects (#63)

Three factors measured after this run bear on the CRNN gap and belong in the
record alongside the letterform near-misses:

1. **~69% of the training signal is CRNN-distilled.** Per CENSUS-HWR §5,
   human transcription covered names and dates; the education, occupation,
   and industry labels were generated by BYU's own model. Our training mix is
   education/occupation/industry-heavy, so on those fields the student is
   trained against the teacher's answer key — it cannot meaningfully beat
   the CRNN where the CRNN wrote the labels.
2. **The surname slice is the easiest ~15% of the pool.** The global 0.95
   confidence floor interacts with per-field confidence distributions
   (surname median 0.879, only ~10.8% above 0.99), so the floor selects a
   thin, easy tail of the 1.18M surname pool. The snippet benchmark draws
   from the broader distribution; the training data does not represent it.
3. **Era mix.** CENSUS-HWR's surname crops are 1930 census; only
   education/occupation/industry are 1940. So ~69% of the training mass is
   1940 fields while the surname benchmark is 1930 material, and the
   deployment target (raw 1940 cells) sits opposite the human-labelled
   surname slice.

Together with the eval_loss caveat (`val.jsonl` shares the same floor and
machine-label mix as training — see the exp1b record and #62), these mean the
gap analysis above should be read as: near-miss letterforms are the visible
failure mode, but label provenance and the easy-slice selection effect bound
what this corpus can teach at all. The FamilySearch-index weak-label lever
(#4) addresses all three.

## Next levers — status after exp1b (see `../2026-07-31-exp1b-olmocr2-lora/`)

1. **Digit/age + given-name weak labels** from the FamilySearch index — still
   open and still the top lever; blocked on the operator's index extract (#4).
2. ~~Train in olmOCR-2's native prompt format~~ — **REFUTED by exp1b**: base
   under its own protocol scores far *worse* on word crops (10.0% vs 70.0%
   edit≤1 on snippets), failing as confident hallucinations.
3. ~~More capacity/epochs (r=32, 2 epochs)~~ — **run as exp1b**: snippets
   86.7% edit≤1 (6.3pts off the CRNN bar), test 90.9%, but cells dropped to
   61.5%; four config changes at once, so unattributed.
4. **Keep the two-tier architecture as-is** (docs/architecture-v2.md): CRNN
   remains the bulk engine on covered word fields; the exp1b adapter is now
   the strongest open-weights engine measured on our distribution.
