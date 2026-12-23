# Padding-robustness analysis: why is exp1b brittle to right-padding while exp1 is not? (#69)

> The per-word CENSUS-HWR labels and readings this analysis used are not in the public
> repository, so the commands below cannot be re-run from it as they stand.

**Offline per-item analysis of the seven committed right/left-padding eval JSONs
in this directory.** No GPU, no model loading, no network — every number below is
printed by [`analyze_padding_robustness.py`](analyze_padding_robustness.py)
(stdlib-only; unit tests in
[`test_analyze_padding_robustness.py`](test_analyze_padding_robustness.py)):

```
python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py
python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/test_analyze_padding_robustness.py
```

Arms from later register entries in other experiment directories join the same
report through `--arms <manifest>` (the arm-extension mechanism, #84) — §12
below is the X3 instance:

```
python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py \
    --arms docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/x3_arms.json
```

Context: the eval-harness right-padding defect is #66; the uninformative
eval_loss finding is #62. "keep" throughout means the harness's `edit<=1`
criterion. Arms are joined per item by image filename; the script fails loudly
on any item-set mismatch (none exist — all arms share identical item sets per
benchmark).

## 1. Headline verification (script §1)

The original issue's table reproduces exactly. Snippets `edit<=1`:

| adapter | right-pad | left-pad |
|---|---|---|
| exp1 (r=16, α=32, 1 epoch, 198k) | **22/30 (73.3%)** | 22/30 (73.3%) |
| exp1b (r=32, α=64, 2 epochs, 248k) | **6/30 (20.0%)** | 26/30 (86.7%) |
| base (no adapter) | **4/30 (13.3%)** | 21/30 (70.0%) |
| exp1b @ step 4500 (epoch 1.16) | 5/30 (16.7%) | *(not measured)* |
| exp1b @ step 6000 (epoch 1.55) | 5/30 (16.7%) | *(not measured)* |

Full keep table (all three benchmarks, all ten base arms — plus any arms
registered with `--arms`) in script §1. The
curator-pilot keep counts (left/right) also reproduce exactly: exp1 census
1786/1594, snippets 22/22, cells 9/7; exp1b census 1818/856, snippets 26/6,
cells 8/4; base census 1346/810, snippets 21/4, cells 7/4.

**The base model is itself right-pad brittle** (21/30 → 4/30 on snippets), as
the curation flagged. exp1b and both of its measured checkpoints sit at the
base model's brittle level; exp1 alone is different. See §7 (reframing).

## 2. Error morphology: the failure is empty-string output (script §2, §3)

Classification per prediction: `empty` (empty/whitespace-only), `exact`
(edit 0), `near_miss` (edit 1), `truncated_prefix` (nonempty proper prefix of
the truth), `corrupted` (everything else). Right-pad arms, with left-pad in
parentheses:

| arm | bench | empty | exact | near_miss | trunc | corrupted |
|---|---|---|---|---|---|---|
| exp1/right (left) | snippets | 0 (0) | 16 (17) | 6 (5) | 0 (0) | 8 (8) |
| exp1b/right (left) | snippets | 24 (0) | 4 (21) | 2 (5) | 0 (0) | 0 (4) |
| base/right (left) | snippets | 18 (0) | 1 (7) | 3 (14) | 0 (0) | 8 (9) |
| exp1/right (left) | census 2k | 697 (0) | 725 (1423) | 402 (363) | 1 (1) | 175 (213) |
| exp1b/right (left) | census 2k | 1549 (0) | 367 (1518) | 65 (300) | 0 (2) | 19 (180) |
| base/right (left) | census 2k | 1171 (0) | 265 (655) | 215 (691) | 0 (1) | 349 (653) |
| exp1/right (left) | cells | 7 (0) | 2 (6) | 2 (3) | 0 (0) | 2 (4) |
| exp1b/right (left) | cells | 10 (0) | 1 (6) | 0 (2) | 1 (1) | 1 (4) |
| base/right (left) | cells | 8 (0) | 1 (4) | 1 (3) | 0 (0) | 3 (6) |

Three load-bearing observations:

1. **Zero empty predictions in every left-pad arm, on every benchmark.**
   Right-pad failure is overwhelmingly the empty-string mode: of the items
   exp1b keeps left-padded but loses right-padded, the right-pad prediction is
   empty for **20/20 (100%)** on snippets, **4/4 (100%)** on cells, and
   **964/967 (99.7%)** on census (script §3).
2. **When a right-padded exp1b prediction is nonempty, it is usually still
   correct**: 367 exact + 65 near of 451 nonempty census predictions, and only
   19 corrupted. Right-padding does not garble exp1b's text — it gates whether
   any text is produced at all. exp1, by contrast, degrades gracefully on the
   items it misses (`thom → thorn`, `chomiak → chomicak`, `walls → wallr`)
   with 0 snippet empties.
3. **Truncation is essentially absent** (≤2 items in any arm), so
   `max_new_tokens=32` is not a factor.

Representative contrast (script §2): one snippet, truth `thom` —
exp1b/right `''`, exp1/right `'thorn'`, exp1b/left `'thom'`.

### Scoring artifact: empty-but-kept single-character truths

487 of the 2,000 census truths have normalized length ≤1 (mostly education
grade `'0'`). An empty prediction is edit distance 1 from a 1-char truth, so it
**still counts as kept**. Empty-but-kept counts (script §2): exp1/right census
467, exp1b/right 424, base/right 330. Right-pad census keep percentages are
therefore inflated — e.g. exp1/right's 79.7% census keep includes 467 keeps
where the model produced *nothing*. Any future "robustness delta" metric should
exclude or separately report these — the X2 strict-keep metric (§10) excludes
them.

## 3. Per-item loss/keep cross-tabs (script §3)

2×2 keep cross-tabs over identical item sets ("A only" = kept by A, lost by B):

**snippets (n=30)**

| pair (A vs B) | both keep | A only | B only | neither |
|---|---|---|---|---|
| exp1b: left vs right | 6 | 20 | 0 | 4 |
| exp1: left vs right | 21 | 1 | 1 | 7 |
| base: left vs right | 4 | 17 | 0 | 9 |
| right-pad: exp1 vs exp1b | 6 | 16 | 0 | 8 |
| left-pad: exp1 vs exp1b | 22 | 0 | 4 | 4 |

**census_hwr_test (n=2000)**

| pair (A vs B) | both keep | A only | B only | neither |
|---|---|---|---|---|
| exp1b: left vs right | 851 | 967 | 5 | 177 |
| exp1: left vs right | 1542 | 244 | 52 | 162 |
| base: left vs right | 710 | 636 | 100 | 554 |
| right-pad: exp1 vs exp1b | 829 | 765 | 27 | 379 |
| left-pad: exp1 vs exp1b | 1733 | 53 | 85 | 129 |

**cells (n=13)**: exp1b left-vs-right 4/4/0/5; exp1 6/3/1/3; base 3/4/1/5;
right-pad exp1-vs-exp1b 4/3/0/6; left-pad 8/1/0/4.

Under right-padding exp1 keeps **16 snippet items that exp1b loses** — all 16
are exp1b empties, and **0** items go the other way (the full 16-item list with
truth/pred triples is in script §3). Under left-padding the direction reverses
(exp1b keeps 4 snippets / 85 census items exp1 misses, drops 0/53): exp1b is
the better model under correct padding, exactly as the issue states. The
asymmetry is padding robustness, not quality.

## 4. Field breakdown: brittleness is item-geometry-dependent (script §4)

The census 2k sample mixes four field types, inferable from filenames
(`004952071_00283_9.jpg` → 1930 surname; `m-t0627-…_edu_row_15.jpg` → 1940
education, etc.): surname 1345, edu 518, occ 112, ind 25. Empty-prediction
rates under **right**-padding:

| field | n | mean truth len | exp1 empty | exp1b empty | base empty |
|---|---|---|---|---|---|
| edu (tiny digit crops) | 518 | 1.09 | **94.8%** | 87.6% | 68.5% |
| surname | 1345 | 5.91 | **14.7%** | **80.7%** | 59.0% |
| occ | 112 | 5.62 | 7.1% | 5.4% | 19.6% |
| ind (widest crops) | 25 | 11.36 | 0.0% | 16.0% | 0.0% |

(Left-padded, every arm has 0.0% empties on every field.)

This substantially refines the story:

- **exp1 is NOT globally right-pad robust.** It emits empty on 94.8% of
  right-padded edu crops — *more* than base (68.5%) — and 697/2000 census
  predictions overall. Its apparent census keep survives only because of the
  empty-but-kept artifact (§2).
- **All three models are nearly immune on the widest crops** (occ/ind). Wider
  images → more image tokens → the item sits at or near its batch's max length
  → little or no trailing padding → nothing to be brittle about. The
  susceptible population is items that *receive* padding.
- **The exp1-vs-exp1b asymmetry is concentrated almost entirely on surname
  crops** (14.7% vs 80.7% empty; the 30-snippet benchmark is all surnames,
  which is why it shows the 73.3%-vs-20.0% cliff). On the padded-item
  population, exp1 mostly continues generating past pad tokens where exp1b and
  base mostly emit EOS.

## 5. Truth length vs emptiness — the statistic (script §5)

Point-biserial correlation (Pearson r of empty-flag vs normalized truth length)
plus a tie-corrected two-sided Mann-Whitney test, census right-pad arms:

| arm | scope | n | n empty | mean len empty | mean len non-empty | r_pb | MWU z (p) | rank-biserial |
|---|---|---|---|---|---|---|---|---|
| exp1b/right | all | 2000 | 1549 | 4.48 | 5.51 | **−0.167** | −6.27 (3.6e−10) | −0.190 |
| exp1b/right | surname-only | 1345 | 1085 | 5.86 | 6.13 | −0.073 | −2.38 (0.017) | −0.093 |
| base/right | all | 2000 | 1171 | 4.33 | 5.25 | −0.177 | −7.41 (1.2e−13) | −0.191 |
| base/right | surname-only | 1345 | 794 | 5.75 | 6.14 | −0.131 | −4.64 (3.4e−06) | −0.145 |
| exp1/right | all | 2000 | 697 | 2.81 | 5.73 | −0.543 | −21.47 (2.8e−102) | −0.572 |
| exp1/right | surname-only | 1345 | 198 | 6.98 | 5.72 | **+0.305** | +10.00 (1.5e−23) | +0.434 |

The curator pilot's 4.48-vs-5.51 means reproduce, and the association is
statistically unambiguous — but it is **mostly a field-mix effect**: the
short-truth pool is dominated by 1-char edu crops, which are the most-padded
items. Within surnames only, exp1b's correlation shrinks to r = −0.073
(p = 0.017): weak. And exp1's *flips sign* (+0.305): its residual surname
empties fall on *longer* truths, i.e. whatever governs exp1's rare failures is
not the pad-quantity gradient that governs exp1b/base. Truth length is a proxy
for crop width → image-token count → trailing-pad count; treat it as a
geometry correlate, not a linguistic one. (Snippets, descriptive, n=30: mean
truth len 5.88 for exp1b's 24 empties vs 6.50 for its 6 survivors — same
direction, too small to test.)

Batch-structure check (script §6, batch size 32 reconstructed from
details-array order): exp1b/right census has 63 batches, mean 24.6 empties per
batch, min 14, max 29 — **no all-empty and no zero-empty batch** in any arm.
The failure is per-item within every batch (padding-amount-dependent), not a
per-batch collapse.

## 6. Checkpoint timeline (script §7)

Right-padded snippets/cells for the two retained mid-training checkpoints,
with step→epoch mapping from `trainer_state.json` (7750 steps, 2 epochs,
~3875 steps/epoch):

| arm | epoch | snippets keep | snippets empty | cells keep | cells empty |
|---|---|---|---|---|---|
| base | — | 4/30 (13.3%) | 18 | 4/13 (30.8%) | 8 |
| ckpt-4500 | 1.16 | 5/30 (16.7%) | 25 | 5/13 (38.5%) | 10 |
| ckpt-6000 | 1.55 | 5/30 (16.7%) | 25 | 5/13 (38.5%) | 10 |
| exp1b final | 2.00 | 6/30 (20.0%) | 24 | 4/13 (30.8%) | 10 |
| *(exp1b final, left)* | 2.00 | 26/30 (86.7%) | 0 | 8/13 (61.5%) | 0 |

Brittleness is flat from epoch 1.16 through 2.0, at the base model's level.
Two caveats the original issue's "present well before the end of training"
claim needs:

1. **Both measured checkpoints are AFTER the 1-epoch boundary** (step ~3875).
   No epoch-1 checkpoint was scored, so "brittle from the start" vs
   "brittleness emerged during epoch 1" is not distinguishable offline. What
   *is* excluded is a late-epoch-2 emergence.
2. **Data asymmetry** (per the curation, stated explicitly): the checkpoints
   were scored under right-padding only. Their correct-protocol (left-pad)
   quality trajectory is unknown; only the brittleness trajectory is measured.

Replication check (script §8): `diag_leftpad.json` vs
`eval_results_1b_leftpad.json` agree on 30/30 snippet and 13/13 cell
predictions for both base and exp1b-final left-pad arms — consistent
greedy-decoding determinism across the committed files.

## 7. Train/eval padding-side check — code-reading verdict

The simplest explanation in the original issue ("training collator's padding
side mismatches the eval harness") is answerable offline, and the answer is:
**a train/eval mismatch exists, but it is identical for both adapters, so it
cannot explain the exp1-vs-exp1b asymmetry.**

- Both training collators are **byte-identical** (verified by diff):
  `docs/experiments/2026-07-31-exp1-olmocr2-lora/train_lora.py:84-85` and
  `docs/experiments/2026-07-31-exp1b-olmocr2-lora/train_lora.py:84-85` call
  `self.processor(text=..., images=..., return_tensors="pt", padding=True)`
  with no `padding_side` override — i.e. the tokenizer's shipped default,
  **right** padding. The comment at `train_lora.py:89`
  (*"mask the prompt span per sample (right-padded: prompt length = non-pad
  count)"*) shows right-padding was an explicit assumption; labels on pad
  positions are masked to −100 (`train_lora.py:86-92`).
- Right padding is the *correct* convention for training (nothing is generated
  after the sequence; pads are loss-masked). The defect is generation-side
  only: `eval_exp1b_v2.py:194-196` batches with `padding=True` and calls
  `generate()`, which with right padding resumes from pad positions (#66).
  The `--padding-side` override (`eval_exp1b_v2.py:230-235,241-245`) is how
  the left-pad control arms here were produced.
- Consequence: **no model in this family is ever trained to emit content after
  trailing pad tokens** — labels there are −100, and the assistant span ends
  in EOS before any pad. Right-padded batched generation asks for exactly that
  out-of-training-distribution behavior. Robustness to it is therefore an
  *accidental* property, not a trained one.

## 8. Hypothesis register

Evidence lines (each regenerable from the script section cited):

| id | evidence |
|---|---|
| E1 | Base is right-pad brittle: snippets 21/30 left → 4/30 right; census 1346 → 810 (§1) |
| E2 | exp1b ≈ its checkpoints ≈ base under right-pad: snippets 6/5/5 vs base 4 of 30 (§1, §6) |
| E3 | Failure morphology is empty-string (100%/100%/99.7% of exp1b pad-side losses); zero empties in any left-pad arm; nonempty right-pad preds usually still correct (§2, §3) |
| E4 | Training collators byte-identical across exp1/exp1b; both right-padded with pads loss-masked; pad-continuation is OOD for every arm (§7) |
| E5 | Brittleness is geometry-structured: all arms ~immune on wide occ/ind crops, all arms ≥68% empty on tiny edu crops (exp1 *worst* at 94.8%); the exp1-vs-exp1b gap lives on surname crops, 14.7% vs 80.7% empty (§4) |
| E6 | Length correlation is real but field-mix-driven: exp1b all-fields r=−0.167 shrinking to −0.073 within surnames; exp1's surname correlation flips positive (+0.305) (§5) |
| E7 | Both measured checkpoints fall after the epoch-1 boundary (epochs 1.16, 1.55); no epoch-1 measurement exists (§6) |
| E8 | exp1 is not globally robust: 697/2000 census empties right-padded; 467 of its right-pad census keeps are empty-but-kept artifacts (§2, §4) |
| E9 | X2 strict-keep deltas (right−left, empty-but-kept excluded; snippets/cells/census): exp1 +0.0/−38.5/−33.0 pp, base −56.7/−38.5/−43.3 pp, exp1b −66.7/−53.8/−69.3 pp; exp1b's census right-pad strict keep (432/2000) falls *below* base's (480/2000) (§10) |

Hypotheses × evidence (S = supports, C = contradicts, — = silent):

| hypothesis | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 | E9 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| H6 **reframing: exp1's (partial) robustness is the anomaly; exp1b never left the base brittle regime** | S | S | S | S | S | S | — | S | S | **Rank 1 — best supported** |
| H1 capacity (r=32 vs r=16) | — | S | — | — | — | — | C(weak) | — | — | Rank 2 — plausible cause of "failed to acquire the anomaly"; confounded |
| H3 capacity × duration interaction | — | S | — | — | — | — | — | — | — | Rank 3 — indistinguishable from H1 offline |
| H2 duration (2 epochs vs 1) | — | C | — | — | — | — | C | — | — | Rank 4 — weakly disfavored |
| H4 data volume (248k vs 198k) | — | — | — | — | — | — | — | — | — | Rank 5 — evidence silent |
| H5 train/eval padding mismatch explains the asymmetry | — | — | S | **C** | — | — | — | — | — | **Ruled out as discriminator** (it is the root cause of the *shared* fragility — #66 — but is identical across adapters) |

**Ranking rationale.** The question the issue posed — "why did exp1b lose
robustness?" — presupposes robustness is the default. The data say the
opposite, and the curator's reframing survives honest scrutiny with one
refinement: base (E1), exp1b, and exp1b's checkpoints (E2) all sit in the same
brittle regime, and even exp1's robustness is *partial and domain-local* —
strong on surname-shaped crops, absent (worse than base) on tiny edu crops
(E5, E8). Since pad-continuation is out-of-distribution for every model (E4),
the anomaly to explain is why exp1's training run *happened* to push its
pad-continuation propensity up on word-like crops. That said, the reframing
identifies *what* is anomalous, not *which knob caused it* — H1/H2/H3/H4
remain the candidate knobs for "why did exp1 acquire it and exp1b not".
Among them, capacity (H1) edges duration (H2): an r=32 model is already fully
brittle at epoch 1.16 (E7), only 0.16 epoch past exp1's total training, so
duration alone would need the brittleness to appear in that sliver — possible
but uneconomical; still, with no epoch-1 checkpoint scored (E7) and four
config knobs moved at once, no offline separation of H1/H2/H3/H4 is possible.
The X2 metric (E9, §10) tightens the reframing on both ends: with the
empty-but-kept artifact excluded, exp1's census robustness advantage shrinks
(strict delta −33.0 pp, not the raw −9.6) and its cells delta ties base's, so
its anomaly is even more narrowly surname-snippet-local; and exp1b's census
right-pad strict keep lands *below* base's, so exp1b's training nudged
pad-continuation propensity marginally down rather than merely failing to
raise it — consistent with an untrained, accidental property that a given run
can push in either direction.
Deployment implication regardless of cause: exp1b's correctness is gated by a
preprocessing detail (trailing padding) that a benign pipeline change can
flip, and §4 shows the harm concentrates exactly on the surname field the
project cares most about.

## 9. Discriminating experiments (FUTURE — operator authorization required)

**None of these were run in the original build.** Status update (2026-08-01,
X2 execution pass for #73): **X1 is infeasible** — the KEEP-checkpoint-4500/
6000 adapter weights were not retained anywhere (verified: only
`~/models/exp1-olmocr2-census-lora/final` and
`~/models/exp1b-olmocr2-census-lora/final` exist on the operator's machine;
the checkpoints survive only as their right-pad diag JSONs). **X2 is complete
at $0 GPU cost**: pre-spend inventory showed the committed JSONs already cover
every (adapter × padding-side × benchmark) cell at full n — exp1 right/left in
`eval_exp1_rightpad.json`/`eval_exp1_leftpad.json`, exp1b and base right/left
in `eval_results_1b.json`/`eval_results_1b_leftpad.json` (padding sides
confirmed from the run logs' "padding_side in effect" lines) — so no new GPU
runs were needed; the metric is computed offline by script §9 and reported in
§10 below.

All others require the adapters (operator's
Mac Studio, not in git) and paid Lambda GPU time. Cost anchor from the
committed run records: exp1b = 7,750 steps / 2 epochs / 248k rows ≈ 12.4 h
train on 1×H100 PCIe, ≈$48 total spend (README, `train.log`) → ≈$3.9/GPU-h;
exp1 = 4h35m train ≈$18. A both-padding eval of one adapter on all three
benchmarks is ~0.5–1 GPU-h.

| id | experiment | config delta | discriminates | est. GPU time | est. cost |
|---|---|---|---|---|---|
| X1 | Left-pad eval of KEEP-checkpoint-4500/6000 (snippets+cells+census) | eval-only, existing checkpoints | Fills the §6 asymmetry: was mid-training *quality* already at final level? Cheapest next step | — | **INFEASIBLE — checkpoint weights not retained** |
| X2 | Both-padding eval as a standard robustness metric (right−left keep delta, empty-but-kept excluded) for every existing + future adapter | eval-only per adapter | Turns the original AC's "measure robustness deliberately" into a routine; monitors H6 | 0 h | **DONE ($0, offline — §10)** |
| X3 | Retrain r=16, 2 epochs, 248k + X2 eval | capacity held at exp1, duration/data at exp1b | H1 vs H2/H4: if robust → capacity implicated; if brittle → duration/data | ~12.5 h + 1 h | ~$52 |
| X4 | Retrain r=32, 1 epoch, 248k + X2 eval | duration held at exp1, capacity/data at exp1b | H2 vs H1 from the other side | ~6.5 h + 1 h | ~$29 |
| X5 | During X3/X4, retain + both-pad-eval an epoch-0.5 and epoch-1.0 checkpoint (retention per #71's `train_hwr_lora.py`) | eval-only increments | Onset timing: brittle-from-start vs emergent (E7 gap); tests whether exp1-style robustness is a transient that longer training destroys | +1–2 h | +$4–8 |
| X6 | Retrain r=32, 2 epochs, 198k (exp1's data) + X2 eval | data volume held at exp1 | H4 in isolation | ~10 h + 1 h | ~$43 |

Recommended order (updated): X1 is dead and X2 is done, so X3 (~$52) is the
next paid step — it alone separates capacity from duration-plus-data, which is
the decision the rematch config actually needs ("factor capacity into the
rematch rather than defaulting to bigger r"). X5's checkpoint retention
requirement is now doubly motivated by X1's fate: mid-training weights that
are not retained cannot be scored later.

## 10. X2 results: right−left strict-keep delta (executed 2026-08-01, $0)

Every number below is printed by script §9 (`analyze_padding_robustness.py`).
Strict keep = `edit<=1` AND nonempty prediction — i.e. the harness keep with
the §2 empty-but-kept artifact excluded. Delta = right − left; 0 pp = fully
padding-robust, more negative = more right-pad brittle. The raw-keep delta
(artifact included) is shown for contrast.

| adapter | benchmark | n | left strict keep | right strict keep | delta (items) | delta (pp) | raw keep delta (items, pp) |
|---|---|---|---|---|---|---|---|
| exp1 | snippets | 30 | 22 (73.3%) | 22 (73.3%) | 0 | +0.0 | +0 (+0.0) |
| exp1 | cells | 13 | 9 (69.2%) | 4 (30.8%) | -5 | -38.5 | -2 (-15.4) |
| exp1 | census_hwr_test | 2000 | 1786 (89.3%) | 1127 (56.4%) | -659 | -33.0 | -192 (-9.6) |
| exp1b | snippets | 30 | 26 (86.7%) | 6 (20.0%) | -20 | -66.7 | -20 (-66.7) |
| exp1b | cells | 13 | 8 (61.5%) | 1 (7.7%) | -7 | -53.8 | -4 (-30.8) |
| exp1b | census_hwr_test | 2000 | 1818 (90.9%) | 432 (21.6%) | -1386 | -69.3 | -962 (-48.1) |
| base | snippets | 30 | 21 (70.0%) | 4 (13.3%) | -17 | -56.7 | -17 (-56.7) |
| base | cells | 13 | 7 (53.8%) | 2 (15.4%) | -5 | -38.5 | -3 (-23.1) |
| base | census_hwr_test | 2000 | 1346 (67.3%) | 480 (24.0%) | -866 | -43.3 | -536 (-26.8) |

Three refinements over the raw-keep picture (all fold into E9, §8):

1. **exp1's apparent census robustness was mostly the scoring artifact.** Its
   raw census delta of −9.6 pp becomes −33.0 pp strict (467 of its right-pad
   census "keeps" were empty predictions against 1-char truths). exp1 is fully
   robust only on snippets (delta 0.0); on cells its strict delta ties base's
   (−38.5 pp). This sharpens §4/E8: the exp1 anomaly is surname-snippet-local,
   not model-wide.
2. **exp1b is the most brittle arm on every benchmark** (−66.7/−53.8/−69.3 pp)
   — and not merely mechanically, from having a higher left-pad ceiling to
   fall from: its right-pad strict keep on census (432/2000) is *below*
   base's (480/2000). exp1b's training slightly *reduced* pad-continuation
   propensity relative to base.
3. **Base's own deltas (−56.7/−38.5/−43.3 pp) confirm brittleness is the
   default regime** (E1/H6); robustness, where it appears, is the accident.

Metric caveat: the delta compounds left-pad quality with right-pad survival,
so cross-adapter delta comparisons should be read alongside the
right-strict-keep column. Its register purpose — a standard per-adapter
robustness number to recompute for every future adapter — is unaffected.

Checkpoints ckpt4500/ckpt6000: no X2 delta computable (right-pad diag data
only, weights not retained — X1 infeasible).

## 11. Limitations

- Snippets/cells are n=30/n=13; census field subsets are observational and
  share batch composition across arms (same item order), which controls
  batching but cannot vary it.
- Field type is inferred from filenames; truth length is a proxy for crop
  geometry (actual image-token counts are not recoverable offline).
- The checkpoint trajectory has no epoch-1 or left-pad points (§6).
- All statistics are per-item over deterministic greedy decodes; no
  significance claim spans training runs (n=1 run per config).

## 12. X3 + X5 (executed 2026-08-02) — registered extension arms (script §10)

> **Provenance note:** the X3 arms are *declared*, not hand-transcribed: the
> four adapters × two padding sides live in
> [`../2026-08-02-exp2-x3-olmocr2-lora/x3_arms.json`](../2026-08-02-exp2-x3-olmocr2-lora/x3_arms.json)
> and are rendered by `analyze_padding_robustness.py`'s own table generator
> (script §10, the arm-extension mechanism of #84) — the same
> `keep`/`strict_keep`/`x2_delta` functions that produce §1–§11:
>
> ```
> python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py \
>     --arms docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/x3_arms.json
> ```
>
> ([`../2026-08-02-exp2-x3-olmocr2-lora/x3_padding_tables.py`](../2026-08-02-exp2-x3-olmocr2-lora/x3_padding_tables.py)
> prints the same section standalone.) Future register entries (X4/X6) join by
> adding a manifest, not by adding an addendum. Full run record:
> [`../2026-08-02-exp2-x3-olmocr2-lora/README.md`](../2026-08-02-exp2-x3-olmocr2-lora/README.md).

**X3** (r=16/α=32, 2 epochs, 248k — capacity at exp1, duration/data at exp1b;
8×A100 DDP, ≈$61) with the **X5 rider** (epoch-0.52 and epoch-1.03
checkpoints retained and both-pad evaluated — the E7 gap, measurable this
time because the weights came home). X2 strict-keep deltas (right−left, pp),
verbatim from script §10 (`x3-ckpt2000` = epoch 0.52, `x3-ckpt4000` = epoch
1.03, `x3-best` = step 7500, `x3-last` = step 7750; the exp1/exp1b/base rows
are §10's reference rows, identical to §10's own table):

| adapter | snippets (pp) | cells (pp) | census_hwr_test (pp) | census right strict keep |
|---|---|---|---|---|
| x3-ckpt2000 | -56.7 | -15.4 | -35.0 | 1049 (52.5%) |
| x3-ckpt4000 | -66.7 | +0.0 | -41.6 | 973 (48.6%) |
| x3-best | -40.0 | +7.7 | -32.5 | 1169 (58.5%) |
| x3-last | -36.7 | +7.7 | -31.9 | 1185 (59.2%) |
| exp1 | +0.0 | -38.5 | -33.0 | 1127 (56.4%) |
| exp1b | -66.7 | -53.8 | -69.3 | 432 (21.6%) |
| base | -56.7 | -38.5 | -43.3 | 480 (24.0%) |

Keep and empty-prediction tables for the same eight arms are printed by
script §10 above this table (and, with `--arms`, the X3 arms also appear in
the §1 keep table and §2 morphology table alongside the base arms).

Left-pad quality was preserved at half the capacity (snippets 86.7% = exp1b;
census 91.1%/75.7% ≈ exp1b's 90.9%/75.9%; cells 7/13 vs 8/13).

**Register consequences (X3 decision rule + X5):**

1. **H1 (capacity) promoted to the clear Rank-2 causal knob.** At matched
   duration and data, r=32→16 moved the final adapter from the most brittle
   arm measured to exp1-level-or-better robustness on cells and census
   (census right strict keep 59.2% — above exp1's 56.4%; exp1b sat below
   base). Largest single-knob effect in the register.
2. **H2/H4 (duration/data) reduced to a bounded, surname-snippet-local
   residual** (X3-final snippets −36.7 vs exp1's 0.0; census/cells match or
   beat exp1) — the same surname locality §4 identified for exp1's anomaly.
3. **X5 onset: brittleness is non-monotone (U-shaped) within the run** —
   −56.7 → −66.7 → −36.7 pp on snippets across epochs 0.52 / 1.03 / 2.0
   (census: −35.0 → −41.6 → −31.9). Excludes both brittle-from-start-only
   and monotone-emergence stories; strengthens H6 (an untrained, accidental
   property that wanders during training). Caveat: the epoch-1.03 point is
   not an exp1 replica (LR mid-cosine vs exp1's completed schedule; 248k
   mix vs 198k), so H3 (interaction) stays live.
4. **Practical rematch guidance:** default to r=16 (quality cost ≈ 0,
   robustness gain large) — but left-padding enforcement
   (`eval/gpu/padding_guard.py`) remains mandatory; even X3-final loses a
   third of right-padded snippet keeps.
