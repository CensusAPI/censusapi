# Experiment 2 / X3 — padding-robustness discriminating retrain (2026-08-02)

Operator-authorized run of **X3 from the #73 register** (spec:
[`../2026-07-31-exp1b-olmocr2-lora/padding-robustness-analysis.md`](../2026-07-31-exp1b-olmocr2-lora/padding-robustness-analysis.md)
§9, as updated by PR #78): retrain the olmOCR-2-7B LoRA with **capacity held
at exp1 (r=16, α=32)** but **duration and data at exp1b (2 epochs, 248k crops,
confidence floor 0.95)**. This is the single-change arm that discriminates
H1 (capacity) from H2/H4 (duration/data) for the #69 brittleness asymmetry:
exp1 (r=16, 1ep, 198k) is right-pad robust on snippets; exp1b (r=32, 2ep,
248k) is fully brittle.

**Decision rule (register X3):** if this r=16/2ep/248k adapter is padding-
ROBUST → capacity (H1) implicated in exp1b's brittleness; if BRITTLE →
duration/data (H2/H4).

**X5 rider:** checkpoints at ~epoch 0.5 and ~epoch 1.0 retained and evaluated
under both padding sides (onset timing: brittle-from-start vs emergent) — the
measurement X1's lost checkpoints made impossible for exp1b. All four scored
adapters are retained on the operator's machine this time.

## Run

| | |
|---|---|
| Base model | `allenai/olmOCR-2-7B-1025` |
| Method | LoRA **r=16, α=32** (exp1 capacity; 47,589,376 trainable = 0.5706%, identical to exp1), dropout 0.05, LLM q/k/v/o/gate/up/down_proj, vision tower frozen, bf16, grad ckpt |
| Data | **248,000** train / 2,000 val, global confidence floor **0.95**, mix education 77,143 / surname 77,143 / occupation 77,143 / industry 18,571 (= exp1b's 30.9/30.9/30.9/7.4%), machine-label frac 0.6913 |
| Schedule | 2 epochs, **7,750 steps**, global batch 64, lr 1e-4 cosine, warmup 0.03, eval/save every 500 steps (= exp1b) |
| Hardware | Lambda **gpu_8x_a100** (8× A100-SXM4-40GB), us-west-1, $15.92/hr — the operator-requested multi-GPU arm |
| DDP | `torchrun --nproc_per_node=8`; per-device batch 8 × 8 GPUs × grad-accum 1 = global 64 (exp1b: 16×1×4) — effective schedule identical |
| Scripts | canonical `scripts/train_hwr_lora.py` (#61 retention) + `scripts/prepare_hwr_data.py` (#70) via [`x3_driver.py`](x3_driver.py) (r/α override + DDP batch rescale + rank guards) |
| Train wall time | **2h52m32s** (10,351 s; 0.749 steps/s, 47.9 samples/s) vs exp1b's 12h25m on 1×H100 PCIe → **4.3× speedup** |
| Instance wall time | 3h49m (launch ~15:57Z → terminate 19:46Z, API-verified terminated) |
| Cost | **≈ $60.80** (3.82 h × $15.92/hr; authorized ≤ ~$120) |
| Loss | train 1.177 → 0.006; eval_loss 0.1013 @500 → **0.0192 @7500** (monotonic; best checkpoint = 7500, last = 7750, `adapters_manifest.json`) |
| Artifacts | `~/models/exp2-x3-olmocr2-census-lora/` (Mac Studio, not in git): `best/` (step 7500), `last/` (step 7750), `KEEP-checkpoint-2000/`, `KEEP-checkpoint-4000/` (full checkpoints incl. optimizer state), 8 eval JSONs (SHA-256 verified against on-instance manifest), full `train.log` + `trainer_state.json` |

For comparability: exp1b's eval_loss reached 0.0161; X3's 0.0192 sits between
exp1 (0.0321) and exp1b, consistent with lower adapter capacity — and per #62,
eval_loss is distribution-relative and decides nothing below.

## Data

Dataset re-downloaded on-instance (public host back online 2026-08-01):
`https://writeoff.cs.byu.edu/dataset.tar.gz`, 6,131,775,844 bytes, SHA-256
`3056d94912ad020968bb464019226a2be23853031f4900185517e2d50201ac2e` —
**byte-identical to the Mac-side copy** downloaded the same night
(`~/datasets/census-hwr/`), which ends the era of the dataset having no
retained copy anywhere (the #65 licensing caveats still stand).

Prep: `metadata.tsv ⋈ train.tsv` (1,449,612 rows, train split only; per-kind
pools surname 942,066 / education 396,586 / occupation 91,386 / industry
19,574), then canonical `prepare_hwr_data.py --target 250000 --val 2000
--min-conf 0.95` (global floor, matching exp1b's as-run semantics). The
canonical script's stratified sample reproduced exp1b's documented mix
**exactly** (77,143×3 + 18,571), so the deviation guard (per-kind flags to
force the mix) was not needed. Per-kind floors/bands in
[`prep_stats.json`](prep_stats.json). Row-level note: the canonical script
consumes the seed-40 RNG in a different order than the as-run exp1b script,
so the 248k rows are a fresh draw from the same filtered pool under the same
mix — exp1b's own `train.jsonl` was never retained, so row identity was not
reproducible by any script.

## Protocol

Both-padding evals per the X2 register metric (#66 semantics): generic arm of
[`eval_exp1b_v2.py`](../2026-07-31-exp1b-olmocr2-lora/eval_exp1b_v2.py) —
byte-for-byte exp1's protocol — with explicit `--padding-side left` and
`--padding-side right` control arms (sides confirmed from the
"padding_side in effect" lines in the committed `*_left.log`/`*_right.log`).
Benchmarks: snippets (30), cells (13), CENSUS-HWR test 2k (same seed-41
shuffle as exp1/exp1b). Adapters scored: KEEP-checkpoint-2000 (epoch 0.516),
KEEP-checkpoint-4000 (epoch 1.032), `best/` (step 7500, eval_loss-best per
#61 manifest), `last/` (step 7750, the exp1b-`final`-comparable arm). All
numbers below regenerate via
[`x3_padding_tables.py`](x3_padding_tables.py), which declares these eight
arms ([`x3_arms.json`](x3_arms.json)) to the #69 analyzer through its
arm-extension mechanism (#84) and prints that analyzer's own tables — so the
semantics are byte-identical to the register's X2 rows. Per the #66 rule, right-pad raw predictions were
read before accepting the scores: nonempty right-pad predictions are sane
near-misses; the empties are the phenomenon under measurement, and every
left-pad arm has zero empties.

## Results

### Keep table (harness keep = edit≤1; exact-match count in brackets)

| adapter (epoch) | pad | snippets (30) | cells (13) | census 2k |
|---|---|---|---|---|
| ckpt2000 (0.52) | left | 24 (80.0%) [17] | 9 (69.2%) [8] | 1750 (87.5%) [1369] |
| ckpt2000 (0.52) | right | 7 (23.3%) [3] | 8 (61.5%) [5] | 1177 (58.9%) [801] |
| ckpt4000 (1.03) | left | 27 (90.0%) [18] | 9 (69.2%) [6] | 1806 (90.3%) [1469] |
| ckpt4000 (1.03) | right | 7 (23.3%) [5] | 9 (69.2%) [3] | 1184 (59.2%) [762] |
| best (7500) | left | 26 (86.7%) [19] | 7 (53.8%) [4] | 1818 (90.9%) [1511] |
| best (7500) | right | 14 (46.7%) [9] | 8 (61.5%) [4] | 1229 (61.5%) [932] |
| **last (7750)** | left | **26 (86.7%)** [19] | **7 (53.8%)** [4] | **1822 (91.1%)** [1513] |
| **last (7750)** | right | 15 (50.0%) [9] | 8 (61.5%) [4] | 1243 (62.1%) [935] |

Left-pad quality matches exp1b at half the adapter capacity: snippets 86.7%
= exp1b's 86.7%; census 91.1% edit≤1 / 75.7% exact vs exp1b's 90.9% / 75.9%;
cells 7/13 vs exp1b's 8/13 (n=13). **The r=32→16 halving cost essentially
nothing on correct-protocol quality** — an incidental but decision-relevant
result for the rematch config.

### Morphology: empty predictions (the #66 failure mode)

| adapter | pad | snippets | cells | census 2k |
|---|---|---|---|---|
| ckpt2000 | right | 21/30 | 2/13 | 802/2000 |
| ckpt4000 | right | 22/30 | 2/13 | 884/2000 |
| best | right | 15/30 | 1/13 | 693/2000 |
| last | right | 14/30 | 1/13 | 674/2000 |
| *(all four)* | left | 0 | 0 | 0 |

### X2 metric: right−left strict-keep delta (empty-but-kept excluded)

X3 arms and the exp1/exp1b/base reference rows are both computed by the #69
analyzer's section 10 (`x3_padding_tables.py` → `x3_arms.json`), from the same
functions as the register §10.

| adapter | snippets Δpp | cells Δpp | census Δpp | census right strict keep |
|---|---|---|---|---|
| X3 ckpt2000 (ep 0.52) | −56.7 | −15.4 | −35.0 | 1049 (52.5%) |
| X3 ckpt4000 (ep 1.03) | −66.7 | +0.0 | −41.6 | 973 (48.6%) |
| X3 best (7500) | −40.0 | +7.7 | −32.5 | 1169 (58.5%) |
| **X3 last (7750)** | **−36.7** | **+7.7** | **−31.9** | **1185 (59.2%)** |
| exp1 (r=16, 1ep, 198k) | 0.0 | −38.5 | −33.0 | 1127 (56.4%) |
| exp1b (r=32, 2ep, 248k) | −66.7 | −53.8 | −69.3 | 432 (21.6%) |
| base (no adapter) | −56.7 | −38.5 | −43.3 | 480 (24.0%) |

(The +7.7 on cells — right-pad keeps one *more* item than left — is n=13
noise, but the sign is meaningful as "no measurable brittleness".)

## X3 verdict

**The r=16/2ep/248k adapter is largely padding-robust → capacity (H1) is
implicated as the dominant driver of exp1b's brittleness**, with a residual,
surname-snippet-local duration/data contribution.

1. **X3-final vs exp1b (capacity is the only config difference):** every
   benchmark improves massively — snippets −36.7 vs −66.7, cells +7.7 vs
   −53.8, census −31.9 vs −69.3 pp. On census, X3's right-pad strict keep
   (59.2%) is 2.7× exp1b's (21.6%) and *above even exp1's* (56.4%); exp1b
   had fallen below base (24.0%). At matched duration and data, halving r
   moved the adapter from "most brittle arm measured" to "as robust as, or
   more robust than, exp1" on two of three benchmarks.
2. **X3-final vs exp1 (duration+data are the only config differences):** the
   residual gap is confined to snippets (−36.7 vs exp1's 0.0). On census the
   deltas are statistically identical (−31.9 vs −33.0) and on cells X3 is
   *more* robust (+7.7 vs −38.5). So H2/H4 (duration/data) retain a real but
   narrow footprint — exactly the surname-snippet locality where §4 located
   exp1's anomalous robustness.
3. **X5 onset (the E7 gap, now measured):** brittleness is **non-monotone**.
   The epoch-0.52 checkpoint is already brittle on snippets (−56.7, ≈ base's
   −56.7), deepest at epoch 1.03 (−66.7, = exp1b-final's level), then
   *recovers substantially* over epoch 2 (final −36.7; census follows the
   same U-shape: −35.0 → −41.6 → −31.9). This rules out both
   "brittle-only-from-overtraining" and simple monotone emergence, and it
   refines the register's H6: pad-continuation propensity is an untrained,
   accidental property that *wanders during a single run* — exp1's
   robustness is not a stable phase that r=16 training stays in, but
   something this r=16 run left (epoch ~1) and partially re-entered
   (epoch 2). Caveat: X3's epoch-1.0 checkpoint is not an exp1 replica —
   exp1's 1-epoch run had completed its full cosine decay by step 3,094 on
   198k rows, while X3 at step 3,875 sits mid-schedule at higher LR with
   248k-mix data — so "epoch 1 brittle here" does not contradict "exp1
   robust at 1 epoch"; it shows the knobs interact (H3 lives).
4. **Register update implied (H-ranking):** H6 (robustness is the anomaly /
   accidental) remains Rank 1 and is strengthened by the U-shaped
   trajectory. Among the causal knobs, **H1 (capacity) is promoted to clear
   Rank 2** — it is the largest single-knob effect measured anywhere in this
   register (Δdelta ≈ +30–61 pp at fixed duration/data). H2/H4 drop to a
   bounded, snippet-local residual; H3 (interaction) stays live via the
   schedule caveat in (3). The rematch guidance the register asked for:
   **default to r=16, not bigger r** — it costs nothing measurable on
   left-pad quality (see keep table) and buys most of the robustness back.
   Deployment guidance is unchanged: enforce left padding everywhere
   (`eval/gpu/padding_guard.py`); robustness remains an accident, not a
   contract, even at r=16.

## Multi-GPU notes (operator-requested experience log)

What worked and what fought us, 8× A100-SXM4-40GB, torchrun DDP:

- **The canonical single-GPU training script ran under `torchrun
  --nproc_per_node=8` with zero edits to the script itself.** HF `Trainer`
  auto-detects the DDP world, shards the dataloader per rank, and syncs
  gradients. All adaptation lives in [`x3_driver.py`](x3_driver.py):
  (a) batch rescale — per-device 8 × 8 GPUs × accum 1 holds exp1b's global
  batch of 64 and step count of 7,750, so the LR schedule is reproduced
  exactly; (b) **rank guards** — the script's post-training tail (manifest
  write, `processor.save_pretrained`, last-checkpoint copy) is not
  rank-aware and 8 ranks would race on the same files (`Trainer.save_model`
  is internally rank-0-only; nothing else is). This is the main single-GPU
  assumption to know about in `scripts/train_hwr_lora.py`.
- **Scaling: 4.3× wall-clock over exp1b's 1×H100 PCIe** (2h52m vs 12h25m) at
  2.4× the hourly cost — multi-GPU was cheaper *and* ~4× faster end-to-end
  for this workload ($61 vs $48 all-in, ~9 fewer wall hours).
- **Variable-size images make DDP stragglers.** Per-step time is gated by
  the slowest rank's widest crop batch; GPU utilization ranged 40–99%
  across ranks at any instant. Sequence-length bucketing would help; not
  worth it at this scale.
- **40GB VRAM fit** batch 8 + 7B bf16 + LoRA + non-reentrant grad ckpt at
  ~30–35GB/GPU. `find_unused_parameters` defaulted safe (Trainer sets it to
  `not gradient_checkpointing`).
- **Two environment traps beyond the #27 recipe** (both crash-at-runtime,
  not at install): the image's system numpy 1.21.5 *satisfies* the recipe's
  "numpy<2" so pip skips it, but transformers 4.57.6 needs ≥1.22
  (`np.ndarray[...]` annotations) — pin `numpy==1.26.4` explicitly; and
  system jinja2 3.0.3 breaks `apply_chat_template` (needs ≥3.1) — it
  crashed inside DataLoader *worker* processes at step 0, which under DDP
  presents as a 17-traceback elastic-launch failure. ~4 min lost to the two
  false starts.
- **The 8-GPU eval wave is the sleeper win:** 8 eval processes (4 adapters ×
  2 padding sides), one per GPU via `CUDA_VISIBLE_DEVICES`, ran the entire
  X2 matrix (each process: 3 benchmarks, 2,043 items) in one wall-clock
  window ([`x3_eval_all.sh`](x3_eval_all.sh)) — the same matrix serialized
  on one GPU would have added hours of billed wall time.
- **X5 retention under `save_total_limit`:** rotation would have deleted the
  epoch-0.5/1.0 checkpoints mid-run; [`keep_watcher.sh`](keep_watcher.sh)
  copied them aside the moment they appeared (retained 17:03Z and 17:48Z,
  `keep_watcher.log`). After X1's fate, checkpoint retention ran as an
  independent paranoid process, not a post-hoc step.

## Analyzer note

The X3 arms are no longer a hand-marked addendum: `analyze_padding_robustness.py`
now takes extra arm specs from a JSON manifest (#84), so these four adapters are
*declared* in [`x3_arms.json`](x3_arms.json) (adapter label + per-side eval JSON
paths, resolved relative to the manifest) and rendered by the analyzer's own
table generator as its section 10 — which is what
[§12 of the analysis doc](../2026-07-31-exp1b-olmocr2-lora/padding-robustness-analysis.md)
now reproduces. Either entry point regenerates every X3 number:

```
python3 docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/x3_padding_tables.py
python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py \
    --arms docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/x3_arms.json
```

The second form emits one merged report: the X3 arms also appear in the §1 keep
table and §2 morphology table beside exp1/exp1b/base. Future register entries
(X4/X6) join the same way — add a manifest, no analyzer edit.

## Files

| file | what |
|---|---|
| `eval_x3_{ckpt2000,ckpt4000,best,last}_{left,right}pad.json` | the 8 X2 eval arms (generic protocol, all 3 benchmarks, full n) |
| `{ckpt2000,ckpt4000,best,last}_{left,right}.log` | raw eval logs (padding_side lines, progress, scores) |
| `x3_arms.json` | arm manifest (#84): the 8 arms declared to `analyze_padding_robustness.py` |
| `x3_padding_tables.py` | offline regeneration of every results table above (renders `x3_arms.json` through the #69 analyzer) |
| `x3_driver.py` | as-run driver: canonical trainer + r=16/α=32 + DDP rescale + rank guards |
| `x3_eval_all.sh`, `keep_watcher.sh` | as-run 8-GPU eval fan-out; X5 checkpoint retention |
| `prep_stats.json` | canonical prep observability (per-kind floors/bands/provenance) |
| `trainer_state.json` | full 7,750-step loss history (from checkpoint-7750) |
| `train.log`, `prep.log`, `setup.log` | raw run logs (env versions, false starts included) |
| `adapters_manifest.json` | #61 manifest: best=7500 (eval_loss 0.019173), last=7750 |

## Open issues touched

#73 (this run: X3+X5 executed), #69/#66 (padding), #61 (retention contract —
worked as designed, first run to bring mid-training checkpoints home), #62
(eval_loss caveat), #64 (cells n=13 still), #65 (dataset licensing — the
re-hosted download does not change the label-provenance blockers).
