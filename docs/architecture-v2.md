# Architecture v2 — GPU bulk OCR → programmatic page grading → frontier patch-repair

*2026-07-30. Supersedes the top-level pipeline shape of [DESIGN.md](../DESIGN.md) §4.
Every number below is either cited to a measured source — [`docs/phase0.md`](phase0.md) §7
(the auto-generated pipeline report) and [`docs/tier2-model-matrix.md`](tier2-model-matrix.md)
(the live model matrix, PR #25) — or
explicitly marked **provisional**. Nothing here is a fresh, unmoored estimate.*

**Status of dependencies at time of writing**: stage 1's engine is
#24 (open), its single-character
route is #28 (open), and its training
labels are #29 (open). This document
records the plan and marks the pending numbers; it does not wait on them.

---

## 1. Why v2

DESIGN.md §4's tiered ladder rested on one load-bearing assumption: that Tier-1
conventional OCR "reads every cell" and settles ~95% of them, leaving only names and
places for the API tiers. Two measurements taken since have falsified that assumption
and replaced it with a better shape.

**Measurement 1 — Tier-1 settles blanks, not handwriting.** phase0.md §7.9 finding 2:
`tesseract` scored **0.0% exact** on the hand-verified household, and sweeping
page-segmentation modes and 3×–5× upscaling on the *easiest* cells changed nothing.
What Tier-1 is actually worth is the ink gate (**27.3% of readable cells** resolved as
genuinely empty with no OCR call at all, phase0.md §7.2), registration, and household
structure. Because only blanks settle, essentially every written cell escalates —
**1,013 cells per page** (phase0.md §7.4), which projects to **$2,128,113** for the 1940
national corpus at the pipeline's actual batch size, an order of magnitude above
DESIGN.md §7's $20–75k envelope.

**Measurement 2 — a census-trained specialist beats frontier VLMs on letterforms, at
~$0.** tier2-model-matrix.md Benchmark B, on 30 in-domain surname snippets:

| Engine | Exact | Edit≤1 | Marginal cost |
|---|---|---|---|
| BYU CENSUS-HWR (Flor CRNN, census-trained) | 77% | **93%** | ~$0, 12+ crops/s CPU |
| Fable 5, effort=low | 37% | 83% | API |
| Sonnet 5, labeled batch | 27% | 83% | API |
| olmOCR-2-7B (best of 8 open models on rented GPU) | 27% | 70% | GPU rental |
| Qwen2.5-VL-7B-Instruct | 20% | 53% | GPU rental |

The frontier VLMs' advantage on Benchmark A (89–100% edit≤1) "comes from richer cell
content and context, not superior letterform reading" (tier2-model-matrix.md, correction
3). And the SOTA-open sweep settled the engine question: the best open model is *itself*
a fine-tune and still lands 23 points under the 24 MB census-trained CRNN, so
**fine-tuning toward the domain beats parameters at every scale tested**.

**Measurement 3 — errors are sparse and output tokens dominate.** Frontier VLM errors are
83–100% edit≤1 (tier2-model-matrix.md Benchmarks A and B) — mostly near-misses, not
wholesale failures. And **66% of $/page is output tokens** (phase0.md §7.4), not the
prompt or the images.

Put together, these say the ladder was escalating the wrong axis. Cell-by-cell
escalation pays frontier prices for letterform reading, which is exactly where the
specialist wins and the VLM does not; and it pays full retranscription output-token
prices to fix errors that are sparse. **v2 escalates pages, not cells**: read everything
cheaply on rented GPUs, decide *programmatically* which pages are bad, and spend frontier
money only on repairing the bad ones — where full-page context, the VLM's actual
advantage, is available and the reply is a handful of patches rather than a thousand cells.

---

## 2. Stage 1 — Bulk OCR on rented GPUs

### Contract

| | |
|---|---|
| **In** | ED manifest (`censusapi/ed-image-manifest/v1`, phase0.md §5) + layout template version |
| **Out** | `cells.parquet` (`censusapi/ed-transcription/v1`, `pipeline/parquet.py`) — one row per addressable cell: `text`, `confidence`, `alternates`, `tier`, `method`, `ink_fraction`, crop geometry, and full provenance (`model_id`, `prompt_version`, `image_sha256`, `layout_version`, `run_id`) |
| **Where it runs** | Rented GPU (Lambda-class), whole-decade batch |
| **Marginal API cost** | $0 — no frontier API is called in this stage |

The output schema is **unchanged from v1**. That is deliberate: v2 changes which engine
fills the cells and how pages are escalated, not the work-unit contract. phase0.md §7.7's
idempotency guarantee — cells cached under `(image SHA256, layout_version, cell_id)`,
re-runs touching only unsettled cells — carries over intact, so a stage-1 re-run with a
better fine-tune is a diff, not a migration.

### Pre-stage: the free filters

Two mechanisms run before any model sees a crop, both already measured:

- **Office-use exclusion** — the `CODE (Leave blank)` boxes and pre-printed line-number
  margins (6,552 cells, phase0.md §7.2) are never sent to any engine. They were filled by
  Census Bureau coders, not the enumerator.
- **Ink gate** — 6,828 cells (**27.3% of readable cells**) resolve as empty with no OCR
  call. The margin is wide: 0.000–0.002 interior ink for blanks against 0.02–0.55 for
  written cells (phase0.md §7.9). This alone removes more than a quarter of stage-1's
  workload at ~$0.

What remains is the measured **1,013 crops per page** that stage 1 must actually read.

### Per-field routing

The layout template (`templates/1940/layout.json`) already types every column, and the
routing falls out of `column_type` plus CENSUS-HWR's four covered field types (surnames,
education, occupation, industry — tier2-model-matrix.md correction 1).

| Column type / examples | Route | Basis |
|---|---|---|
| `code` (A–F office boxes), `line_number` margins | Never transcribed / registration only | phase0.md §7.2, §7.9 |
| Blank cells (any column) | Ink gate, ~$0 | phase0.md §7.2 |
| **Covered fields** — surname portion of col. 7, col. 14 highest grade, col. 28 occupation, col. 29 industry | **Census-fine-tuned CRNN** (BYU CENSUS-HWR → our fine-tune) | 77% exact / 93% edit≤1 measured, ~$0 (tier2-model-matrix.md Benchmark B); dep. #24 |
| **Single-character / closed-vocabulary** — `enum` and `yes_no` columns (9 sex, 4 owned/rented, 6 lives-on-farm, 12 marital status, 16 citizenship, 20–25 employment, 30 class of worker, 33 income-$50+) | **Dedicated classifier**, pre-route ahead of any OCR path | "weak for every engine tested … candidates for a dedicated classifier rather than any OCR/VLM path" (tier2-model-matrix.md); dep. #28 |
| **Uncovered handwriting** — given-name portion of col. 7, col. 8 relationship, `integer` cols. (11 age, 26–27, 31, 34), `currency` cols. (5, 32), `place` cols. (15, 17–19) | **Fine-tune extension** (preferred) or open VLM (fallback) | Fine-tune path per tier2-model-matrix.md's "Fine-tuning path"; labels from #29 |

**On the open-VLM fallback**: the SOTA sweep makes this a *bridge*, not a destination.
The best open model measured (olmOCR-2-7B, 70% edit≤1 on snippets) sits 23 points under
the census-trained CRNN, and OCR specialists tuned for printed documents (HunyuanOCR,
GOT-OCR 2.0) either fail on cursive or DNF'd. tier2-model-matrix.md's own conclusion —
"fine-tune on CENSUS-HWR; do not shop for a bigger off-the-shelf model" — is the standing
decision. An open VLM covers uncovered fields only until #24 and #29 extend the
specialist to them.

### GPU cost — provisional

The only GPU price anchor currently in the repo is tier2-model-matrix.md's
"two Lambda A10 sessions, ~$3.50 total" for the eight-model sweep. That is an *evaluation*
cost, not a throughput measurement, so the whole-census figure below is **provisional
pending a full GPU eval bundle** — it is stated as a *budget with a falsifiable
throughput condition* rather than a projection.

| | Value |
|---|---|
| Whole-census stage-1 budget (3.7M pages, 1940) | **$1,000–2,000 — provisional** |
| Implied $/page | $0.00027–0.00054 |
| Illinois share (219,590 pages = 5.94% of national) | **$59–119 — provisional** |

**The falsifiable condition.** At the $1,500 midpoint and Lambda's A10 list rate
(~$0.75/GPU-hr, consistent with the ~$3.50 / two-session anchor), the budget buys
**~2,000 GPU-hours**. Spread over 3.7M pages that is **0.51 pages/s**, and at the measured
1,013 crops/page that stage 1 must read (phase0.md §7.4), **~520 crops/s sustained**.
Against CENSUS-HWR's measured **12+ crops/s single-stream on CPU**
(tier2-model-matrix.md Benchmark B), the budget requires roughly a **40×** speedup from
batched GPU inference on a 24 MB CRNN. That is plausible for a model of this size but
**unmeasured**. The GPU eval bundle should report sustained batched crops/s directly; if
it lands below ~130 crops/s the $1–2k budget is wrong by 4× or more and this section must
be revised rather than the estimate defended.

---

## 3. Stage 2 — Programmatic page grading

### Contract

| | |
|---|---|
| **In** | `cells.parquet` from stage 1 + ED manifest + (1940 only) the FamilySearch index |
| **Out** | `pages.parquet` — one row per page (see schema below) |
| **Cost** | **~$0** — local CPU compute, no model call, no API |
| **Grain** | One page (= one JPEG = one sheet side = 40 printed lines, phase0.md §6) |

Proposed `pages.parquet` schema, mirroring the provenance discipline of
`censusapi/ed-transcription/v1`:

```jsonc
{
  "schema": "censusapi/page-grade/v1",
  // --- address (same join key as cells.parquet) ---
  "ed": "53-51", "state": "il", "county": "livingston-county",
  "roll": "m-t0627-00837", "frame": "01077", "side": "B",
  // --- the grade ---
  "quality_score": 0.61,            // [0,1], calibrated; see §3.2
  "signals": { "typed_column": 0.94, "household_coherence": 0.55, /* ... */ },
  "flagged_cell_ids": ["42|main_11_age_at_last_birthday", "43|main_07_name"],
  "flagged_cell_count": 17,
  "repair_requested": true,         // quality_score < calibrated threshold θ
  // --- what produced it ---
  "grader_version": "1.0.0",
  "calibration_profile": "1940-il-holdout/v1",   // which calibration set set θ
  "truth_source": "intrinsic",      // "index-diff" (1940) | "intrinsic" | "both"
  "run_id": "2d34327090d4", "graded_at": "2026-07-30T17:07:24Z"
}
```

`repair_requested` is the only field stage 3 consumes. Keeping it a persisted column
rather than a runtime predicate means a re-grade with a better grader is a diff over
`pages.parquet`, exactly as a re-read is a diff over `cells.parquet`.

### 3.1 Grading-signal catalog

Signal 1 exists only for 1940. Signals 2–9 are **intrinsic** — computable on any decade
with no external answer key — which is precisely why 1940 must be used to calibrate them.

| # | Signal | Decades | Mechanism |
|---|---|---|---|
| 1 | **Index diff** | 1940 only | Exact/edit≤1 diff of each page's cells against the FamilySearch volunteer index (DESIGN.md §3, §5). The only *direct* measurement of page error rate. |
| 2 | **Typed-column validation** | all | Every column carries a `column_type` in `templates/1940/layout.json` (`enum`, `yes_no`, `integer`, `currency`, `place`, `person_name`, `code`, `line_number`). An `enum` read outside its domain, a non-numeric `integer`, an age > 110 — each is a hard violation, no model needed. |
| 3 | **Household coherence** | all | Households are already assembled (185 on the Phase-0 ED, mean 3.54 / max 18, phase0.md §7.3). Exactly one `Head` per household; a `Wife` implies a married male head; child ages below the head's; household sizes outside the measured distribution. |
| 4 | **Surname inheritance** | all | Within a household, the surname is written once and inherited by ditto. A surname cell reading a *different* name than the head's without a fresh household-boundary mark is a likely misread — and this is the field CENSUS-HWR covers best (93% edit≤1), so disagreements are informative. |
| 5 | **Ditto-chain consistency** | all | A ditto mark must resolve to a non-empty value above it in the same column. A chain resolving to a blank, or a ditto on the first line of a page with no carry-forward, indicates a registration or read failure. |
| 6 | **Gazetteer hits** | all | `place` columns (15 birthplace, 17–19 residence-1935) resolve against state/territory/country lists. The ED-description text from `metadata/json/<state>.json` names the township/city/ward and any institution the ED covers (phase0.md §3) — a free, per-ED prior for what residence-1935 values *should* look like. |
| 7 | **Calibrated model confidence** | all | The confidence-bin table of phase0.md §7.6 ("does 0.9 confidence mean 90%?", DESIGN.md §5). Once binned against 1940 truth, a page's confidence distribution becomes a predictor rather than a self-report. |
| 8 | **Registration health** | all | phase0.md §7.9 finding 1: fitting the whole printed rule grid registers 18/18 pages in 0.4s each, and sheet side is recovered by OCR'ing the pre-printed line-number margins. Anchor-fit residual and a failed/ambiguous side determination are page-level red flags — a one-row phase error renumbers every person on the page. |
| 9 | **Line-occupancy sanity** | all | The ink gate measured 655 occupied lines of 720 (phase0.md §7.3). A page with anomalous occupancy — near-zero, or 40/40 with no margin — signals registration failure, not a full page. Related: `household_number_source` (183 of 185 households were boundary-inferred rather than read on the Phase-0 run, §7.3); a page where column 3 never settles gets less structural confidence. |

### 3.2 The 1940-calibration protocol

The grader's job is to predict page badness *without* an answer key. 1940 is where an
answer key exists, so 1940 is where the prediction gets calibrated.

**Step 1 — define page badness.** On the 1940 calibration set, a page's true label comes
from signal 1: page is **bad** if its index-comparable cell error rate exceeds a publish
threshold τ. τ is a policy choice tied to what the released dataset promises; it is not
yet set and must be fixed before Phase 1 ships.

**Step 2 — fit the threshold θ.** Signals 2–9 combine into `quality_score`; θ is the
cutoff at which `repair_requested` fires. θ is fitted on 1940 counties and evaluated on
**held-out 1940 counties** (never the fitting set), against a two-sided constraint:

- **False-negative ceiling** — bad pages that were *not* flagged. This is the quality
  constraint: an unflagged bad page ships wrong. Proposed target **FN ≤ 1% of pages**
  (proposed, not measured).
- **Flag-rate ceiling** — the fraction of pages sent to stage 3. This is the *economic*
  constraint, and §5 derives it: **flag rate ≤ ~10%** for the national budget to close
  inside DESIGN.md §7's envelope.

These pull against each other, and that tension is the design. A grader that flags
everything has FN = 0 and costs as much as v1. **Precision is a cost lever, not a nicety.**

**Step 3 — what "trusted" means on an indexless decade.** 1850–1930 and 1950 have no free
index anywhere (DESIGN.md §3; 1950's NARA AI index is a harvestable bootstrap, not an
answer key). A decade is cleared to ship without index-diff grading only when all three
hold:

1. The held-out 1940 calibration meets both ceilings above (FN ≤ 1%, flag rate ≤ 10%).
2. The decade's **intrinsic-signal distributions** (signals 2–9) fall within the range
   observed on 1940. A shifted distribution means the calibration does not transfer —
   likely, for pre-1930 grayscale microfilm (DESIGN.md §10's "accuracy tax").
3. A **hand-verified audit sample** of pages drawn from that decade reproduces the
   calibrated FN rate within tolerance. This is the same protocol phase0.md §7.5 used
   when the FamilySearch index was unavailable (`hand-verified` ground-truth source) —
   scaled up, and stratified across enumerators and image quality.

If (2) or (3) fails, the decade does not ship ungraded: it either gets a per-decade
recalibration or a raised flag rate, with the cost consequence stated openly in the
release's accuracy report.

**Sample-size honesty.** tier2-model-matrix.md's finding 3 applies here with full force.
Every accuracy number currently in the repo rests on 18 graded cells (phase0.md §7.5) or
30 snippets (Benchmark B). Calibrating θ needs the full-ED-with-FamilySearch-grading run
that phase0.md §7.9's verdict already names as the next step. **θ cannot be fitted on
what has been measured so far.**

---

## 4. Stage 3 — Frontier patch-repair

### Contract

| | |
|---|---|
| **In** | Pages where `repair_requested = true`, each with: a downscaled full-page context image, the complete draft transcription, and full-resolution crops of the flagged cells |
| **Out** | **Patches only** — a line per cell whose reading changes. Applied as new `cells.parquet` rows at `tier = 3` with their own `model_id` / `prompt_version` provenance; the page is then re-graded |
| **Model** | **Fable 5 at `effort=low`** |
| **Never** | Full-page retranscription |

### Model choice

tier2-model-matrix.md's Benchmark A ranks Fable 5 at `effort=low` first on **both**
metrics — **78% exact / 100% edit≤1 at $1.38/page** — while costing 30% less than Fable at
default effort and 55% less than Opus 5. The mechanic matters for stage 3: Fable's
thinking is always on and bills as output tokens, so `effort` is the dominant cost lever,
and stage 3 is an output-token-minimizing design by construction. Sonnet 5 with labeled
batching (89% edit≤1, $1.03/page) remains the cheaper alternative if repair volume
disappoints; the ordering is directional, not statistically settled (Benchmark A grades 18
cells — finding 3).

### The repair request format

Labeled batching is **mandatory**, not stylistic. tier2-model-matrix.md finding 1: bare
images followed by a trailing id list produced off-by-one misattribution that dominated
all other error (line 42's *relationship* came back under `name`); interleaving a text
label before each image moved Sonnet 5 from 44% → 67% exact **at unchanged cost** — the
largest single improvement of the day, worth more than any model upgrade tested.

```
PAGE  il / livingston-county / ED 53-51 / roll m-t0627-00837 / frame 01077 / side B
CONTEXT   [image: full page, downscaled to 1568 px long edge]

DRAFT  (every readable cell on the page; line|column|text|confidence)
  42|main_07_name|Zollinger, Lee W|0.91
  42|main_08_relationship_to_head|Head|0.88
  42|main_11_age_at_last_birthday|5?|0.31
  ...

FLAGGED  (full-resolution crops; label precedes each image — finding 1)
  Next image = cell 42|main_11_age_at_last_birthday
  [image]
  Next image = cell 43|main_07_name
  [image]
  ...
```

The draft transcription is what makes the context image cheap: the model does not have to
*read* the page at full resolution, it has to *check* a reading against page-level
context — households, surname inheritance, ditto chains, the enumerator's hand elsewhere
on the sheet. That is precisely the axis on which VLMs beat the specialist
(tier2-model-matrix.md correction 3), and it is unavailable to any cell-at-a-time design.

### The reply format

```
42|main_11_age_at_last_birthday|57|0.95      # corrected
43|main_07_name|Alice M|0.88                 # corrected
=44|main_08_relationship_to_head             # draft confirmed, no change
                                             # cell omitted entirely = no opinion
```

Three rules, each with a cost or correctness reason:

1. **Emit a line only for a cell whose reading changes.** Unchanged cells cost zero output
   tokens.
2. **`=` confirms the draft** — one token of confirmation raises the cell's confidence
   without re-emitting its text.
3. **An omitted flagged cell means "no opinion"** — the draft survives at its original low
   confidence and the page stays flagged for a later pass or the human correction queue.
   Silence must never be read as agreement.

### Why patches are ~10× cheaper — the arithmetic

phase0.md §7.4's measured split at batch-12: image 22,438 tok + prompt 42,701 tok +
output 25,317 tok per page, with **output at 66% of $/page**. Repair inverts both terms.
Assuming 10% of a page's 1,013 escalated cells are flagged (~101 cells):

| Term | Tokens | Basis |
|---|---:|---|
| Context image, downscaled to Anthropic's 1568 px long-edge cap | ~2,460 | 1568×1176 px ÷ 750 (phase0.md §7.4's documented image-token approximation) |
| Flagged-cell crops, full resolution | ~2,240 | 101 × 16,618 px mean crop area ÷ 750 (crop area measured, phase0.md §7.4) |
| Draft transcription, terse `line\|column\|text\|conf` | ~8,100 | 1,013 cells × ~8 tok (phase0.md §7.4's terser-reply-format assumption) |
| Prompt overhead | ~300 | phase0.md §7.4 |
| **Input total** | **~13,100** | |
| **Output — patch lines only** | **~800** | 101 × ~8 tok |

At Fable 5's $10/$50 per MTok (tier2-model-matrix.md pricing note): input **$0.131** +
output **$0.040** = **$0.171/flagged page** before thinking tokens. Adding thinking scaled
to the flagged-cell count rather than the page's cell count gives a planning number of
**~$0.20/flagged page (provisional)**, against a hard ceiling of the measured **$1.38**
full-read price — repair can never rationally cost more than retranscription.

**Reconciliation with the "~10× cheaper" framing.** The token arithmetic supports **6–8×**,
not 10×, and the difference is load-bearing: the 10× figure only holds because the context
image is sent **downscaled** while *only the flagged cells* are sent at full resolution.
Sending the whole page at crop-equivalent resolution would put input tokens back above
phase0.md §7.4's 22,438 and collapse the saving to ~2–3×. The design detail *is* the
economics. Thinking-token volume on a repair pass is the remaining uncertainty and is
unmeasured — a live repair run should report it before this number is quoted anywhere
outside this document.

---

## 5. Cost model

Three stages, priced end to end, at both scales the repo already uses: Illinois
(**219,590 pages** across 8,328 EDs, phase0.md §3) and 1940 national (**~3.7M pages**,
DESIGN.md §3, §7).

### Per-stage

| Stage | Basis | $/page | Status |
|---|---|---:|---|
| 1 — GPU bulk OCR | $1–2k whole-census ÷ 3.7M pages | $0.00027–0.00054 | **Provisional** (§2) |
| 2 — Programmatic grading | Local CPU, no model call | **$0** | Structural |
| 3 — Frontier patch-repair | flag rate × $0.20/flagged page | *see below* | **Provisional** (§4) |

Stage 3 dominates by three orders of magnitude, so **the flag rate is the cost model**.
It is the one number stage 2 controls and the one number nobody has measured yet.

### Sensitivity to the flag rate

Stage 1 held at its $1,500 midpoint; stage 3 at $0.20/flagged page.

| Flag rate | Total $/page | **Illinois** (219,590 pp) | **1940 national** (3.7M pp) | vs. DESIGN.md §7 ($20–75k) |
|---:|---:|---:|---:|---|
| 5% | $0.0104 | $2,285 | **$38,500** | inside |
| 10% | $0.0204 | $4,481 | **$75,500** | at the ceiling |
| 25% | $0.0504 | $11,069 | $186,500 | 2.5× over |
| 50% | $0.1004 | $22,048 | $371,500 | 5× over |

**Break-even flag rates** against DESIGN.md §7's envelope: **~9.9%** to stay under the
$75k ceiling, **~2.5%** to hit the $20k floor. This is the single most consequential
number in the architecture, and it converts directly into stage 2's design brief: *the
grader must flag fewer than one page in ten while keeping false negatives under 1%.*

### Reconciliation with the prior estimates

| Source | 1940 national | Relationship to v2 |
|---|---:|---|
| phase0.md §7.4 — measured baseline, batch 12, full 50-column form | $2,128,113 | v2 at 10% flag rate is **28× cheaper** |
| phase0.md §7.4 — terser reply only | $1,172,662 | v2 absorbs this lever (§4's patch format *is* a terser reply) |
| phase0.md §7.4 — all three levers composed | $97,722 | v2 at 10% ($75,500) is cheaper **and does not require dropping columns** |
| DESIGN.md §7 — original API envelope | $20,000–75,000 | v2 lands inside it for flag rates ≤ ~10% |

Two clarifications so this does not read as a silent overwrite of phase0.md §7:

**Nothing in §7 is contradicted.** §7.4's $2,128,113 remains the correct price of the
*measured v1 configuration* — every cell escalated, JSON replies, batch 12. v2 is cheaper
because it changes the workload (page-escalation instead of cell-escalation, GPU bulk
instead of API bulk), not because §7's arithmetic was wrong. §7 is auto-generated from an
actual run and is not edited by this document.

**The levers compose; they are not double-counted.** phase0.md §7.4's column-selective
escalation (read only the ~25% of columns a name index needs) is *orthogonal* to v2 and
multiplies through stage 3: applying it shrinks the flagged-cell count per page, cutting
the $0.20/flagged page further. The table above deliberately does **not** bank that
saving, so every figure is an upper bound on its row.

**What would falsify this model.** (a) Stage-1 GPU throughput below ~130 crops/s sustained
(§2), which would multiply stage 1 by 4× or more — though even $8k of GPU time stays
negligible against stage 3. (b) A calibrated flag rate above ~10%, which breaks the
envelope directly. (c) Thinking-token volume on repair passes approaching the full-read
pass, which would push $0.20 toward the $1.38 ceiling and cut the tolerable flag rate to
~1.5%. All three are measurable, and none is measured today.

---

## 6. Calibration decade vs. payoff decade

v2 makes explicit a strategic split that DESIGN.md §6 left implicit.

**1940 is the calibration instrument.** Its FamilySearch volunteer index "covers every
person — a complete, free-to-check answer key for grading and fine-tuning" (DESIGN.md §3).
That answer key is doing double duty in v2: it supplies the weak labels that train stage
1's fine-tune (#29 →
#24), *and* it is the only ground truth
against which stage 2's grader can be calibrated (§3.2). Both of v2's novel components
depend on it. 1940 is therefore not optional and not merely first — it is the decade that
makes the other decades cheap.

**1930 is the payoff decade.** DESIGN.md §6's Phase 3 already identifies 1930 as the
"biggest value-add: no free index exists anywhere," and v2 sharpens why: on 1940 the
output duplicates a free index that already exists, so the marginal value of a *correct*
1940 transcription is calibration and credibility, not novelty. On 1930 there is no
alternative source at any price, so every correctly transcribed page is genuinely new
public data. 1930 is also where stage 2 is load-bearing rather than redundant — with no
index to diff against, the intrinsic-signal grader is the *only* quality mechanism.

**Consequence for Phase 1 (DESIGN.md §6).** Phase 1 is currently specified as "one full
1940 state," silent on which state and why. Under v2 that choice acquires explicit
criteria, because Phase 1 is no longer just a scaling exercise — it is the calibration run:

1. **The state must have complete FamilySearch index coverage**, since Phase 1's real
   deliverable under v2 is a fitted θ and an FN/flag-rate measurement, not just a
   published state.
2. **It should span enumerator and image-quality variation**, so θ generalizes.
   Livingston County's ED 53-51 was chosen partly because "a single enumerator wrote the
   whole ED, so handwriting is consistent" (phase0.md §1) — an honest floor for Phase 0,
   but the *opposite* of what a calibration set needs. Phase 1 must deliberately include
   the hardest-case city wards Phase 0 avoided (Bloomington, Pontiac).
3. **Illinois remains the default** — the ED-image tooling, manifest, layout template,
   hand-verified household, and per-county scale figures (219,590 pages / 8,328 EDs) are
   all already built and measured for it (phase0.md §1–§3). The argument for switching
   states would have to beat that sunk work, and none currently does.
4. **A 1930 pilot should be scheduled inside Phase 1, not deferred to Phase 3.** The one
   thing 1940 cannot tell us is whether the calibration *transfers* — §3.2 step 3's
   distribution check needs 1930 pages to check against. A small hand-audited 1930 ED,
   run through the same three stages, converts the largest open risk in v2 from an
   assumption into a measurement, at trivial cost. It also front-loads DESIGN.md §10's
   "pre-1930 image quality" risk instead of discovering it a year later.

This does not change Phase 1's deliverable (one full 1940 state, published with an
accuracy report). It changes what Phase 1 is *for*.

*A future capability outside this document's scope — cross-census identity resolution —
is phased against this section in [`docs/person-graph.md`](person-graph.md) §3. Nothing
in it is built or scheduled.*

---

## 7. Relationship to other issues

| Issue | Role in v2 |
|---|---|
| #24 — handwriting-recognition model as a pluggable OCR engine | **Stage 1's engine.** The BYU CENSUS-HWR → our-fine-tune path. v2's stage-1 cost model assumes the specialist covers most fields at ~$0; until #24 lands, uncovered fields fall back to an open VLM at higher GPU cost. |
| #28 — dedicated classifier for single-character columns | **Stage 1's pre-route.** `enum` / `yes_no` columns bypass OCR entirely. tier2-model-matrix.md found these "weak for every engine tested," and they are also the columns where a bad read is most likely to slip past stage 2's typed-column check by landing inside the valid domain. |
| #29 — 1940 index weak-labeling at scale | **The labels that train #24**, and the same row-alignment machinery that stage 2's signal 1 (index diff) needs. Row-aligning FamilySearch values to cell crops is a prerequisite for *both* v2 novel components. |
| PR #25 — live Tier-2 hardening + model/effort matrix | **The measurement base.** Every accuracy and price figure in §1, §2 and §4 traces to `docs/tier2-model-matrix.md` as merged by #25. |
| [DESIGN.md §4](../DESIGN.md#4-architecture) | **Retained, rescoped.** The tiered ladder is now the *intra-page* mechanism stage 3 invokes on flagged pages, not the top-level pipeline shape. |
| [docs/phase0.md §7](phase0.md#7-phase-0-transcription-run-accuracy-and-costpage) | **Cited, never restated.** Auto-generated from a real run; regenerated by `python -m pipeline.run --report docs/phase0.md`. This document cites its numbers as evidence and flags its own estimates as revisions where they differ. |

---

## 8. Open questions

Recorded so they are not mistaken for settled:

1. **What flag rate does a calibrated grader actually produce?** Everything in §5 hinges
   on it. Needs the full-ED-with-FamilySearch-grading run.
2. **Sustained batched crops/s for the census CRNN on rented GPU?** Decides whether §2's
   $1–2k budget survives. Needs the GPU eval bundle.
3. **Thinking-token volume on a repair pass?** Decides whether §4's $0.20/flagged page is
   right or 3× low. Needs one live repair run.
4. **What is τ** — the cell error rate above which a page counts as bad (§3.2 step 1)? A
   policy decision about what the CC0 release promises, owed before Phase 1 ships.
5. **Do the intrinsic signals transfer to pre-1930 grayscale microfilm?** §6's proposed
   1930 pilot inside Phase 1 is the cheapest way to find out.
