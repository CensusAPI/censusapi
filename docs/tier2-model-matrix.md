# Tier-2 live model matrix — ED 53-51, frame 01077 (2026-07-30)

> **Retested 2026-12-22.** The tables further down are the July 2026 runs.

## December 2026 retest

Same three check sets for every model, 12 cells per request, `lines` replies, low effort
unless noted. Current models ran twice and show both scores; older ones ran once.

- **Check cells:** 103 cells in six fixed-answer columns, corrected crops, answers written by
  Claude Opus 5.6, not a person. That may favour Opus 5.6 and models that read like it.
- **Surnames:** 30 single-word snippets with human index labels, exact and within one letter.
- **Verified:** the 13 person-verified cells of the anchor household, exact.

| Model | Check /103 | Surnames exact /30 | Within 1 letter | Verified /13 | List $/page | Batch $/page |
|---|---:|---:|---:|---:|---:|---:|
| Haiku 5.5 | 72, 78 | 5, 4 | 15, 15 | 10, 10 | $0.04 | $0.02 |
| Haiku 5.5, high effort | 78, 84 | 6, 7 | 20, 18 | 10, 8 | $0.07 | $0.03 |
| **Sonnet 5.6** | 95, 97 | 10, 10 | 23, 23 | 12, 12 | $0.63 | $0.32 |
| Sonnet 5.6, high effort | 96 | 11 | 23 | 12 | $0.89 | $0.44 |
| Opus 5.6 | 96, 95 | 12, 13 | 24, 25 | 12, 13 | $1.22 | $0.61 |
| Fable 5.2 | 88, 90 | 9, 10 | 23, 23 | 11, 12 | $2.43 | $1.22 |
| *Haiku 4.5, default effort* | 77 | 2 | 6 | 10 | $2.94 | $1.47 |
| *Sonnet 5* | 72 | 10 | 24 | 11 | $0.63 | $0.31 |
| *Opus 5* | 87 | 14 | 25 | 12 | $1.53 | $0.77 |
| *Fable 5* | 88 | 11 | 24 | 12 | $3.07 | $1.53 |

$/page is tokens per cell measured on the check cells, at 960 cells a page and December 2026
list prices. Batch is half of list and has not been run.

What moved:

- **Sonnet 5.6 costs the same as Sonnet 5** and reads the fixed-answer columns far better.
- **Opus and Fable list prices fell 20%** between the generations shown.
- **Haiku 5.5 is about 15 times cheaper than Sonnet 5.6**, but weaker everywhere and much
  weaker on names. Haiku 4.5 looks expensive because it spent about 575 output tokens a cell.
- **Names did not improve.** No current model beats its predecessor on the 30 surnames.
  Differences of two or three words are noise at this size.
- In July, Fable 5 at low effort led. It no longer does.

**Haiku first, Sonnet for disagreements.** Reading each cell with Haiku at high and at low
effort and sending the 23% that differ to Sonnet scored 89 and 87 of 103, against 95 for Sonnet
alone, for about 60% less at list price. Scored from the saved replies, not run as a pipeline.

**Names: show ten rows at once.** A crop of one name cell cuts through tall letters and
includes the bottom of the row above. `--tier2-name-rows 10` sends ten consecutive rows of the
name column, with relationship and sex alongside, as one image. Every name keeps its own cell
id, confidence and provenance (prompt version `1940-name-rows/v1`). It is off by default.

On the anchor household, Sonnet 5.6 and Opus 5.6 both misread "Zollinger" from the single-cell
crop and both read it correctly from ten rows. On 100 names, their exact agreement with each
other rose from 66-68 to 79. Agreement is not accuracy. Re-reading all 654 names of ED 53-51
with Sonnet 5.6 cost $0.84 through the CLI, about the same as reading them one crop at a time.

**Open models, run locally on an M5 Max.** Best of the prompts and image sizes tried:

| Model | Check /103 | Surnames exact, within 1 | Verified /13 |
|---|---:|---:|---:|
| GLM-OCR (0.9B) | 54 | 6, 9 | 4 |
| LightOnOCR-2-1B | 20 | 0, 0 | 0 |

GLM-OCR scores mostly by returning blank for most cells. LightOnOCR-2 invented text on nearly
every crop; we did not confirm the setup on clean print, so treat its result as unproven.

The first scoring marked literal `""` replies as wrong. The prompt uses `""` to mean an empty
cell, so those are now read as blank, in the scores above and in `pipeline/tier2.py`.

---

The first live (non-stub) Tier-2 runs, answering the question `docs/phase0.md`
§7 left open: what accuracy does a vision model actually deliver on 1940
microfilm cursive, and at what price. All runs transcribe the same single
frame (01077, the calibration frame carrying the hand-verified Zollinger
household), grade against the same 18 ground-truth cells
(`pipeline/ground_truth/il-53-51.json`), and use isolated cell caches so no
run inherits another model's readings.

## Results

| Config | Exact | Edit≤1 | Tier-2 $/page | Notes |
|---|---|---|---|---|
| tesseract (Tier-1 baseline) | 0/18 | 0/18 | ~$0 | settles blanks only (§7.5) |
| TrOCR large-handwritten, zero-shot | 0/13 | 0/13 | ~$0 (local) | close misses; see #24 |
| Sonnet 5, unlabeled batching | 8/18 (44%) | 10/18 (56%) | $0.99 | superseded — see below |
| Sonnet 5, labeled batching | 12/18 (67%) | 16/18 (89%) | $1.03 | |
| Sonnet 5, labeled, effort=low | 11/18 (61%) | 14/18 (78%) | $0.89 | |
| Opus 5, labeled | 12/18 (67%) | 13/18 (72%) | $3.08 | |
| Fable 5, labeled | 13/18 (72%) | 16/18 (89%) | $1.95 | thinking always on |
| **Fable 5, labeled, effort=low** | **14/18 (78%)** | **18/18 (100%)** | **$1.38** | best on both metrics |

Model pricing at run time: Sonnet 5 $2/$10 per MTok (launched as intro
pricing through 2026-08-31, since made the standard price; the planned $3/$15
increase did not happen), Opus 5 $5/$25, Fable 5 $10/$50. Effort is
`output_config.effort` (`--tier2-effort`). "Labeled batching" is the
attribution fix described below. Raw logs and per-run outputs:
`data/derived/experiments/<name>/` (gitignored; reproducible via the commands
in each `run.json`).

## Finding 1 — attribution, not reading, was the biggest error source

The first live run sent each batch as 12 bare images followed by one text
prompt listing the cell ids ("cells, in the order attached"). The model had
to count images against that trailing list, and off-by-one misattribution
dominated: line 42 came back with its *relationship* under `name`, its *sex*
under `relationship`, and a neighbor's age under `age`. Interleaving a text
label before each image ("Next image = cell id …") anchored the mapping and
moved Sonnet 5 from 44% → 67% exact at unchanged cost — the largest single
improvement of the day, worth more than any model upgrade tested.

## Finding 2 — Fable 5 at low effort leads on accuracy *and* beats Opus on price

Fable 5 with `effort=low` scored highest on both metrics (78% exact, 100%
edit≤1 — every graded cell within one character) while costing 30% less than
Fable at default effort and 55% less than Opus 5. Two mechanics explain the
price: thinking is always on for Fable and bills as output tokens, so effort
(which throttles thinking depth) is the dominant cost lever; and per-token
price differences matter less than thinking volume at this workload shape.
This matches Anthropic's published guidance that Fable's low effort often
exceeds prior-generation models' maximum settings.

## Finding 3 — sample-size honesty

18 graded cells means adjacent rows in the table differ by 1–2 cells; the
ordering is consistent with expectations but not statistically settled. The
decisions this table supports are directional (which models to carry into a
full-ED run, that labeled batching is mandatory, that effort=low is safe to
prefer); per-column accuracy claims need the full-ED run with FamilySearch
grading (§7's original plan) before being quoted.

## Benchmark B — in-domain word snippets (added later on 2026-07-30)

The 0% scores initially reported for TrOCR and the BYU CENSUS-HWR model on
Benchmark A above turned out to mean two different things, disentangled by a
second benchmark: 30 labeled surname snippets drawn from CENSUS-HWR's own
training distribution (word-level crops, 1930 census microfilm, labels from
the human index — the same protocol that scores the BYU release weights).
Same normalization and edit-distance scoring as Benchmark A.

| Engine | Exact | Edit≤1 | Marginal cost |
|---|---|---|---|
| **BYU CENSUS-HWR (Flor CRNN, census-trained)** | **23/30 (77%)** | **28/30 (93%)** | ~$0, 12+ crops/s CPU |
| Fable 5, effort=low, labeled batch | 11/30 (37%) | 25/30 (83%) | API |
| Sonnet 5, labeled batch | 8/30 (27%) | 25/30 (83%) | API |
| TrOCR large-handwritten (zero-shot) | 1/30 (3%) | 4/30 (13%) | ~$0 local |
| TrOCR base-handwritten (zero-shot) | 0/30 | 0/30 | ~$0 local |

Several BYU "misses" out-read the index label itself (`williams` vs label
`willioms`, `merrill` vs `merill`), so its true accuracy is higher than
measured; the same label noise caps every row.

Three corrections this benchmark forces on the earlier findings:

1. **The BYU model's 0/13 on Benchmark A was our evaluation error, not model
   failure.** CENSUS-HWR contains exactly four field types (surnames,
   education, occupation, industry) — Benchmark A's cells (full name cells,
   ages, sex, relationships) are outside its label universe, and a CTC model
   snaps OOD input onto its trained vocabulary (`Wife` → `labor`,
   `57` → `c-1`). On its own distribution it is the best engine tested.
2. **TrOCR's 0/13 was genuine.** On the same fair snippets it manages 3%
   exact — IAM-trained handwriting models pull microfilm-era cursive toward
   modern dictionary words (`willioms` → `millions`). Census-specific
   training beats architecture, decisively.
3. **Frontier VLMs are not the accuracy ceiling on isolated words.** With no
   surrounding context, both Claude models plateau at 83% edit≤1 and well
   below the specialized model on exact match. Their Benchmark-A advantage
   (89–100% edit≤1) comes from richer cell content and context, not superior
   letterform reading. The production ladder should route covered fields to
   the specialized model and reserve VLMs for uncovered fields, context-dependent
   cells, and disagreement arbitration.

**SOTA open models on rented GPU** (two Lambda A10 sessions, ~$3.50 total —
the full 2025–26 OCR-specialist wave, not just general VLMs; harness, benchmark
images, truth files, and raw predictions in [`eval/gpu/`](../eval/gpu/README.md)):

| Engine | Params | Snippets exact | Snippets edit≤1 | Cells exact | Cells edit≤1 |
|---|---|---|---|---|---|
| **olmOCR-2-7B-1025** | 7B | 8/30 (27%) | **21/30 (70%)** | 4/13 | 8/13 (62%) |
| Nanonets-OCR2-3B | 3B | 6/30 (20%) | 18/30 (60%) | 5/13 | 6/13 (46%) |
| Qwen2.5-VL-7B-Instruct | 7B | 6/30 (20%) | 16/30 (53%) | 4/13 | 7/13 (54%) |
| Qwen3-VL-8B-Instruct | 8B | 3/30 (10%) | 9/30 (30%) | 4/13 | 7/13 (54%) |
| GOT-OCR 2.0 | 0.6B | 4/30 (13%) | 6/30 (20%) | 3/13 | 6/13 (46%) |
| HunyuanOCR | 1B | 0/30 | 0/30 | 0/13 | 2/13 | 
| PaddleOCR-VL | 0.9B | *DNF* — remote code incompatible with transformers 4.57 mask API | | | |
| DeepSeek-OCR | 3B | *DNF* — `infer()` yields no output on the eager-attention path; needs its vllm/flash-attn deployment | | | |

Notes on honesty: HunyuanOCR's zero is *real* (verified against its raw
predictions — it produces genuine but hopeless readings of cursive; it is a
printed-document specialist). The two DNFs are recorded as harness/runtime
incompatibilities, not zeros. Qwen3-VL underperforms its 2.5 predecessor on
degraded microfilm — newer general models are not monotonically better on
this domain.

The ranking answers the architectural question decisively. The best open
model (olmOCR-2 — itself a *document-OCR fine-tune* of Qwen2.5-VL) reaches
70% edit≤1 on snippets where its own base model gets 53% and the
census-trained 24 MB CRNN gets **93%**. Fine-tuning toward the domain is
worth more than parameters at every scale tested, and none of the OCR
specialists — tuned for printed documents, tables, and formulas — transfer
to 1930s enumerator cursive. **Architecture v2 stage 1 (#26) is confirmed:
the bulk engine must be census-fine-tuned; general VLMs are reserved for
context-dependent repair, where the frontier models still lead.**

## Implications for the ladder (DESIGN.md §4)

Revised for Benchmark B (the census-trained specialized model changes the
shape of the ladder — see #24 for the full plan):

- **Covered fields go specialized, not API**: occupation, industry, education
  (and surnames, once name cells are split word-level) route to the BYU
  census-trained model at ~$0 and 77–93% measured accuracy. The API tiers
  only ever see fields the specialized model does not cover, plus
  low-confidence and disagreement cells.
- **Tier-2 default for uncovered fields: Sonnet 5 with labeled batching**
  (89% edit≤1 on cell-level content at $1.03/page unoptimized, before the
  §7.4 levers: batch API −50%, column-selective escalation, terser replies).
- **Tier-3: Fable 5 at effort=low** on disagreements — the accuracy ceiling
  at only ~1.3× Sonnet's price.
- **Fine-tuning path**: CENSUS-HWR (1.8M labeled crops, **no dataset license
  — see #65**; the CC BY 4.0 on the arXiv abs page covers the *paper text*
  under arXiv's submission licence, not a dataset hosted on a separate BYU
  server, and the labels are FamilySearch/Ancestry-derived) plus Tier-2 API
  labels from our own runs extend the specialized model to uncovered fields
  (given names, ages, birthplaces) — converting API spend from a per-cell
  cost into a one-time training-data cost. Training on it and publishing
  *results* is unblocked; redistributing derived weights is not. GPU training
  and bulk inference on rented instances (Lambda-class) or on local Apple
  silicon (see `docs/local-inference.md`).
- **Single-character columns (sex, checkboxes)** were weak for every engine
  tested and are candidates for a dedicated classifier rather than any OCR/VLM
  path.
- The pipeline changes that enabled these runs (labeled batching, reply
  salvage, `--tier2-effort`, current price table) are in `pipeline/tier2.py`,
  `run.py`, `cost.py`.
