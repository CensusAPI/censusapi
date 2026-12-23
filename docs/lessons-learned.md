# Lessons learned

Operational lessons that cost real money, real data, or a published number —
each with the guard now in place so it is not re-paid. Run records in
[`docs/experiments/`](experiments/) carry the technical detail; this file is
the cross-cutting index. Add to it whenever a mistake's fix is "we changed how
we operate," not just "we fixed the code."

## 1. An instance is never terminated while it holds the only copy of anything

**What happened (2026-08-01):** the exp1/exp1b Lambda instance was terminated
after the adapters were synced home — but the mid-training checkpoints
(KEEP-checkpoint-4500/6000) and the instance's copy of CENSUS-HWR were not.
Both published download hosts for the dataset were dead at the time, so the
termination destroyed (a) the only weights that could answer the
padding-brittleness onset question and (b) our only reachable copy of the
1.8M-crop training corpus.

**What it cost:** experiment X1 in the #69/#73 register is permanently
infeasible — the mid-training quality question cannot be answered for exp1b,
ever. Retraining (X3/X4/X6) was blocked outright until the BYU host happened
to come back up on 2026-08-02.

**Guards now in place:**

- **The sync-before-terminate checklist below is mandatory** for every GPU
  instance, no exceptions, including on failure and mid-run aborts.
- `scripts/train_hwr_lora.py` (#61/#71) keeps the best checkpoint
  rotation-exempt and `save_total_limit` raised, and writes
  `adapters_manifest.json` so the harvest step has a machine-readable list of
  what must come home.
- CENSUS-HWR is mirrored locally at `~/datasets/census-hwr/dataset.tar.gz`
  (SHA-256 alongside), pulled the night the host resurrected. Dead hosts do
  resurrect — mirror the moment the window is open, not when you next need
  the file.

**Checklist — before `instance-operations/terminate`:**

1. `adapters_manifest.json` (or equivalent) enumerates every artifact:
   final/best adapter, all retained checkpoints, trainer state, eval JSONs,
   data-prep stats.
2. rsync/scp each to the Mac; SHA-256 remote and local; compare. The remote
   hash manifest must cover **every artifact class**, not just the cheap ones —
   the X3 run's manifest covered only the eval JSONs, leaving the adapters
   verifiable structurally but not cryptographically.
3. Only after every hash matches: terminate, then verify via instance list
   that nothing is still running (billing) and nothing unsynced existed.

**First test under fire (2026-08-02, X3):** the run's monitoring agent was
killed mid-training by an account session limit — and nothing was lost,
because the checkpoint watcher ran *on the instance* (see lesson 6) and the
endgame synced weights home before evals, evals before terminate. The
retained epoch-0.5/1.0 checkpoints immediately answered the onset question
that X1's lost weights had made unanswerable (the brittleness U-shape).
The discipline pays for itself on the first run.

## 2. `padding_side` on batched decoder-only generation is not a cosmetic warning

**What happened (2026-08-01, #66):** right-padding made `generate()` resume
from pad positions; every sequence shorter than the batch max returned an
empty string. The transformers warning printed on every call and was ignored.
Zero-shot olmOCR-2 moved 13.3% → 70.0% edit≤1 when fixed; the contaminated
numbers had already reached a published draft.

**Guards:** `eval/gpu/padding_guard.py` + explicit `--padding-side` in the
eval harness; the paper's §4 correction section; the strict-keep metric
(PR #78) that excludes empty-but-kept artifacts from robustness deltas.

## 3. Reproducibility confirms determinism, not validity

**What happened:** exp1's adapter reproduced its published (contaminated)
scores to the item under the buggy right-padding protocol. Re-running the
same harness proves the harness is deterministic — it says nothing about
whether the harness is right.

**Guard:** every suspicious score gets its raw predictions read
(lesson 4) and, where feasible, an independent re-derivation from the
per-item JSONs — the v9/v10 paper audits caught two wrong sentences exactly
this way.

## 4. Empty predictions and zero scores are a harness smell — in both directions

**What happened:** three 0% scores in one day had three different causes
(label-universe mismatch, harness API mismatch, genuine failure). During the
Phase-0 live run, "0% accuracy" meant the CLI backend was failing (session
limit), not that the model read nothing; hours later, a 76% empty-read
fraction on the smoke frame looked like the same smell but was *honest* —
the frame's cells were genuinely blank (verified by recropping and looking).

**Guard:** never record a zero, a collapse, or a pile of empties without
reading raw predictions and, when in doubt, the actual crops. Record
DNF-with-reason rather than a number you don't believe.

## 5. Attribute measurements to their owner: the work, not the run

**What happened (PR #79):** the Phase-0 report derived the ED's escalation
volume and $/page projections from the *current pass's* cost ledger. The
first fully-cache-served pass then reported "0 escalated cells, $0.00/page"
as if measured — erasing the 1,012-cells/page workload from the doc while
18,216 Tier-2 reads sat in the table above it.

**Guard:** `pipeline/cost.py` now types the split (`Workload` vs
`CostLedger`); the report derives workload from cell outcomes (cache-stable)
and labels spend as this-pass-only, with CLI-billed runs marked "not
metered" instead of a false $0. `pipeline/test_report.py` pins all three
behaviors.

## 6. Design for interruption: idempotent caches turned a three-failure night into zero lost work

**What happened (2026-08-01/02):** the account session limit silently killed
~2,500 Tier-2 CLI batches across two windows and twice killed the monitoring
agent. Because every read is cached under
`(image sha256, layout_version, cell id)` and failures are never cached, each
re-run was a pure diff: four fleet rounds converged with 18,216/18,216 cells
settled and nothing re-paid.

**Guard:** the fleet driver pattern — health-gate the backend before each
round (a limit window fails fast and burns retries), re-run in cache-diff
rounds, and let a detached OS process own long work rather than a
conversation-bound agent. The "re-run is a diff" property is load-bearing;
protect it in any new pipeline stage.

**Corollary — put the guard where the failure can't reach it.** The monitor
and the thing monitored must not share a failure domain. During Phase 0 the
session limit killed the agent *and* the workers' CLI backend at once (same
account); during X3 it killed the monitoring agent — but the checkpoint
watcher survived because it was a `nohup` loop on the Lambda instance
itself, outside the account's blast radius entirely. Watchers guard assets;
run them on the asset's host.

Two watcher-writing traps from the same night, both silent-failure shaped:
a `pgrep -f` health check whose pattern appears in its own command line
matches itself and reports "alive" forever (use `pgrep -f "torch[.]distributed"`);
and an ops script written for bash but run under zsh never word-split its
`$SSH` variable, so every remote check failed silently and the poll loop
span on empty state. Scripts that watch other processes get smoke-tested
for the failure path, not just the happy path.

## 7. Scoring artifacts can masquerade as robustness

**What happened (PR #78):** exp1 looked padding-robust on the census
benchmark (−9.6pp) until empty-but-kept predictions — empties that score as
"keeps" when the truth is also short — were excluded; strictly it is −33pp,
and exp1b's right-pad strict keep is *below base*.

**Guard:** the strict-keep metric in `analyze_padding_robustness.py`; when a
metric can be satisfied by degenerate output, add the variant that can't and
report both.

## 8. A controlled rematch holds the *effective* schedule, not the launch command

**What happened (2026-08-02, X3):** rerunning exp1b's recipe on an 8-GPU
host would silently 8× the global batch (and with it the effective LR
schedule and step count) if launched naively — turning a one-variable
capacity experiment into a three-variable one. The X3 driver rescaled
per-device batch × gradient accumulation to hold global batch 64 and 7,750
steps exactly, and documented the one thing that could not be held
(per-device micro-batch composition).

**Guard:** for any A/B retrain, write down the invariants (global batch, LR
schedule, step count, data mix — X3's prep reproduced exp1b's stratification
to the row) before touching the hardware, assert them in the driver, and
list the residual deltas in the run record. The hardware is allowed to
change the wall clock, never the experiment.

## 9. A satisfied version constraint is not a working environment

**What happened (2026-08-02, X3 setup):** system numpy 1.21.5 *satisfies*
`numpy<2` yet breaks transformers 4.57; system jinja2 3.0.3 imports cleanly
yet breaks `apply_chat_template` only inside DataLoader workers — surfacing
as an 8-rank elastic launch failure two layers away from the cause. Both
passed the constraint solver and the import smoke test.

**Guard:** the environment recipe (issues #27/#24, plus the X3 run record's
setup section) pins working versions, not merely satisfiable ranges — and a
new GPU environment is validated by running one real training step and one
real batched-generation step, not by `pip check` and imports.

## 10. Perishable facts rot between audit passes

**What happened (2026-08-01/02, #60):** an audit of an unpublished document correctly
verified two claims on 2026-08-01 — the research paper was draft v8, and
both CENSUS-HWR download hosts were dead. Both were false by 2026-08-02: the
paper was v10 by SHA, and `writeoff.cs.byu.edu` was back up, returning HTTP
200 and serving the 6.13 GB dataset. A correctly-executed audit had gone
stale in roughly 24 hours, and it was caught by luck — a last check before
it was sent — rather than by process.

**Why it generalises:** an audit verifies facts as of its run time, and a
subsequent pass inherits its conclusions without inheriting their expiry.
Live URLs, version pins, host reachability, and pricing tables are all
**perishable** — they can flip true↔false with no code change on our side.
Arithmetic, internal consistency, and prose are **structural** — once
verified against the artifact itself, they don't rot. A review that re-reads
prose but trusts the previous pass's external checks on the perishable class
is not actually re-verifying anything; it is re-stating a timestamped belief.

**Guard:** re-probe every live URL, version pin, and host-reachability claim
immediately before send, regardless of what the last audit concluded — a
prior pass's verification of a perishable fact is evidence about the past,
not the present. Name the two classes explicitly in review checklists so the
distinction is actionable: perishable (URLs, versions, host status, prices)
vs. structural (arithmetic, internal consistency, prose). Filed upstream as
anvil#863, since the durable fix belongs in the audit tooling — a critic pass
should re-probe perishable claims rather than inherit them; this entry is the
local record of the incident. See also the pre-send note on #60.

## 11. A check that discards disagreement cannot find a systematic error

**What happened (2026-12-22):** registration had no tilt term. On three of 18 ED
53-51 frames the right-hand columns were cropped from the neighbouring line. The
calibration report still said "No page is a row out": it dropped right-margin line
numbers that disagreed with the bulk as OCR misreads (8-12 per affected frame), and
its row residuals covered only 16-54% of the page width, where tilt mostly cancels.

A first tilt fit was wrong too. Its held-out check passed because both halves shared
the same whole-row alias; drawing the fit over the page exposed it.

**Guards:** both margins must match the printed line numbers after tilt correction,
or the page is refused; tests cover the three frames and a whole-row tilt; and the
geometry version is in the cell-cache key. Before trusting a geometry score, look at
the overlay, including the far edge of the page.
