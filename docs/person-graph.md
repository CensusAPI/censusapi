# The person graph — identifier and uncertainty contract for a future cross-census layer

*2026-07-31. **Design only. Nothing described here is built, scheduled, or
promised.*** This document records the identifier and uncertainty-preservation
contract that a future cross-census identity layer would need, so that today's
Phase-0/Phase-1 output does not have to be migrated when — *if* — that work
starts. It changes no schema, adds no endpoint, and commits to no algorithm or
timeline. §5 states the disclaimers precisely.

Provenance: issue #40,
rescoped on 2026-07-31 from "build the historical-person layer" to this document
alone, because the Phase-0 gate (#4)
has not passed: there is one transcribed ED and no published dataset over which
identities could be resolved.

Every claim below about *current* behaviour is cited to a file and symbol.
Line numbers are as of the commit that introduced this document — the **symbol
names** (`PersonRow.person_id`, `assign_household_keys`, `PERSON_BASE_COLUMNS`)
are the durable reference; re-verify the numbers if they look stale. Every
forward-looking statement is phrased as "would need" or "not decided", never as
"supports".

| Section | Covers |
|---|---|
| [§1](#1-identifiers-what-exists-today-and-what-a-graph-would-need) | Today's `person_id` / `household_key` semantics; the future `record_id` and `person_graph_id` namespaces |
| [§2](#2-rules-the-layer-would-be-bound-by) | Uncertainty preservation as MUST/SHOULD rules |
| [§3](#3-when-any-of-this-becomes-startable) | The 7-step plan phased against [`architecture-v2.md`](architecture-v2.md#6-calibration-decade-vs-payoff-decade) §6 and [DESIGN.md](../DESIGN.md#6-phasing) §6 |
| [§4](#4-a-people-surface--illustration-only) | An illustrative `/people` sketch and its open questions |
| [§5](#5-what-this-document-does-not-decide-or-build) | What is explicitly not decided or built |

---

## 1. Identifiers: what exists today, and what a graph would need

### 1.1 The identifiers the pipeline mints today

| Identifier | Minted at | Shape | Scope | What it actually names |
|---|---|---|---|---|
| `person_id` | `pipeline/assemble.py:237` | `f"{roll}/{frame}/{line:02d}"` → `m-t0627-00837/01077/42` | one ED, one transcription run | one **printed line on one scanned frame** |
| `household_number` | `pipeline/assemble.py:253`, via `_settled_number` (`:303`) | digits as written, or `null` | one ED | the number the **enumerator wrote**, kept only when the read settled |
| `household_sequence` | `assign_household_keys` (`pipeline/assemble.py:328`) | running `int` within the ED | one ED, one run | ordinal position of a column-3 boundary mark |
| `household_key` | `assign_household_keys` (`:328`) | the read number, else `seqNNNN` (`:371`) | one ED, one run | the key rows were **grouped on** |
| `household_id` | `assemble_households` (`pipeline/assemble.py:429`) | `f"{ed}/hh{key}"` | one ED, one run | the assembled group |

All five are columns of the published tables — `PERSON_BASE_COLUMNS`
(`pipeline/parquet.py:102`) and `HOUSEHOLD_COLUMNS` (`pipeline/parquet.py:121`).

**`person_id` names an *appearance*, not a person.** The name reads as if it
identifies a human being; it identifies a row address. The same historical
person enumerated in 1900, 1910 and 1930 receives three unrelated `person_id`
values, and nothing in `cells.parquet` / `persons.parquet` / `households.parquet`
asserts, or could assert, that they refer to one individual. The module
docstring has always described it accurately — person rows are "addressed by
`(roll, frame, line)`", the "stable external-citation join key" that maps onto an
Ancestry / MyHeritage / FamilySearch citation ("Roll m-t0627-00837 / Frame
01077") per [`phase0.md`](phase0.md#6-notes-for-the-next-phase-0-steps) §6 — but
the *field name* does not, which is why a one-line clarification now sits on the
field itself (`pipeline/assemble.py:118-122`).

Two properties matter for anything built on top:

- **It carries no decade.** Neither `PERSON_BASE_COLUMNS`
  (`pipeline/parquet.py:102`) nor `CELL_COLUMNS` (`pipeline/parquet.py:44`)
  has a census-year column. The decade lives in the ED image manifest
  (`census_year`, [`phase0.md`](phase0.md#5-manifest-schema-censusapied-image-manifestv1) §5)
  and in the derived output path, where `pipeline/run.py:415` hard-codes
  `"1940"`. `roll` and `frame` are split off the image filename
  (`pipeline/run.py:204-214`): `m-t0627-00837-01077.jpg` → roll
  `m-t0627-00837`, frame `01077`. In practice the NARA roll id embeds the
  publication number (T627 is the 1940 population schedules), but **nothing in
  the pipeline parses or validates that**, so a future identifier must carry the
  decade explicitly rather than infer it from a naming convention.
- **It is only as stable as registration.** The printed line number is a
  property of the sheet, not of the run, so re-transcribing the same image
  should reproduce the same `person_id`. The failure mode is registration
  phase error, which [`architecture-v2.md`](architecture-v2.md#31-grading-signal-catalog)
  §3.1 signal 8 names directly: "a one-row phase error renumbers every person on
  the page". Any layer that treats `person_id` as durable inherits that risk and
  should consume the page grade alongside it.

**`household_key` names a grouping, not a family.** `assign_household_keys`
(`pipeline/assemble.py:328`) documents the two mechanisms and always records
which was used: the **read** number (`household_number_source = "read"` /
`"filled-down"`) — the value external citations quote as "family N" — or, when
column 3 cannot be read, a boundary-inferred ordinal (`seqNNNN`,
`"boundary-inferred"`, `pipeline/assemble.py:371`).

On the Phase-0 ED the second mechanism did essentially all the work: **183 of
185 households were boundary-inferred, 2 came from a settled read**
([`phase0.md`](phase0.md#73-rows-and-households) §7.3). That has a consequence
the design doc must not soften: a boundary-inferred `household_key` is an
ordinal *this run* assigned, derived from an ink threshold
(`HOUSEHOLD_MARKER_INK_MIN = 0.10`, `pipeline/assemble.py:82`) whose own
docstring records that 0.10 / 0.12 / 0.15 yield 185 / 161 / 132 households on
the same ED — and calls itself "a Tier-1 heuristic that Tier-2 makes redundant".
So `household_key` is **not durable even within one decade**: a re-run with a
capable engine that actually reads column 3 will renumber. `household_id`
(`{ed}/hh{key}`) inherits that instability exactly. The schema is already honest
about this — `household_number_source` and `key_source` exist so no consumer can
mistake an ordinal for a family number — and a person-graph layer would have to
respect the distinction rather than join on the key blindly.

### 1.2 `record_id` — a future, decade-namespaced row address

**Not built.** Specified here only so that it can be introduced later without a
Parquet migration.

```
record_id = "{decade}/{roll}/{frame}/{line:02d}"     e.g. 1940/m-t0627-00837/01077/42
```

It is a generalization of today's `person_id` with one dimension added — the
decade — so that the same `(roll, frame, line)` triple in two different decades
cannot collide, and so that no consumer has to parse a NARA publication number
to find out which census a row belongs to.

**Why this needs no schema change.** Every component except the decade is
already a published column: `roll`, `frame` and `line` are in
`PERSON_BASE_COLUMNS` (`pipeline/parquet.py:102`) and in `CELL_COLUMNS`
(`pipeline/parquet.py:44`). The decade is a **constant per work unit** — one ED
is one decade, recorded in the ED manifest's `census_year` and in the release
path — so `record_id` is a *computed view over columns that already exist*,
derivable at publication time from the release layout plus the row. Nothing has
to be stored, and therefore nothing has to be migrated. If a future release does
choose to materialize it as a column, that is an additive change to a table the
work-unit contract already declares re-runnable: "a 2029 re-read of a 2027 unit
is a diff, not a migration" ([DESIGN.md](../DESIGN.md#4-architecture) §4).

Open, deliberately not decided here:

- **Whether `side` belongs in the tuple.** On the 1940 form each JPEG is one
  side of a sheet and the two sides carry disjoint line ranges (A = 1–40,
  B = 41–80, [`phase0.md`](phase0.md#6-notes-for-the-next-phase-0-steps) §6), so
  `line` already discriminates. That is a property of the 1940 form, not a
  guarantee for 1850–1930 or 1950. `side` is a published column either way, so
  adding it later costs nothing.
- **String vs. structured key.** A single string is greppable and citable; a
  struct of four typed columns joins faster. Not decided.
- **Whether `record_id` is ever exposed as the API's row identifier.** §4.

`record_id` asserts one thing only: *this row exists on this frame*. It is a
fact, not a claim about a person.

### 1.3 `person_graph_id` — a separate, explicitly inferential namespace

**Not built.** A `person_graph_id` would denote a **claimed identity** spanning
several `record_id`s, each link carrying its own confidence and evidence. It is
categorically different from `record_id` and must never be conflated with it,
abbreviated back to `person_id`, or joined into the record tables.

| | `record_id` | `person_graph_id` |
|---|---|---|
| Asserts | a row exists on a frame | several rows are the same human being |
| Truth status | source fact | inference |
| Lives in | `persons.parquet` (as a computed view of existing columns) | a **new, separate store** |
| Changes when | the image is re-read | the resolver is re-run, or evidence is added |
| Confidence | n/a — it is an address | required on every constituent link (§2, R3) |

Concretely: the person-graph's own tables would be new files
(`people.parquet` / `person_links.parquet`, names not decided) that *reference*
`record_id` and are never referenced *by* `persons.parquet` or
`households.parquet`. The direction of the dependency is the whole point — it is
what lets the CC0 record release ship complete and usable whether or not any
graph exists (§2, R7).

One consequence worth stating now, because it is the standard failure of entity
resolution systems: **cluster identifiers churn when the resolver is re-run.**
Re-clustering can split, merge, or renumber entities, so a bare
`person_graph_id` that silently changes meaning between graph versions is a
broken citation. A future layer would need to version the graph (a
`graph_version` / `resolver_version` alongside every id, mirroring the
`model_id` / `prompt_version` / `run_id` discipline that `cell_row`
(`pipeline/parquet.py:246`) already applies to every cell) and to decide
explicitly what stability it promises across versions. **That promise is not
decided here.**

### 1.4 No rename is being decided

`person_id` and `household_key` are **not** renamed by this document, and no
rename is proposed as work. The observation in §1.1 — that `person_id` names an
appearance — is recorded as a **naming-clarity flag** for a human to weigh
later, most plausibly at a Phase-1 schema boundary if at all, since the fields
are already published in `censusapi/ed-transcription/v1`
(`pipeline/parquet.py:38-40`) and cited by the report generator, the tests, and
`docs/phase0.md`. The only change made alongside this document is a comment on
the field itself (`pipeline/assemble.py:118-122`) pointing here — no schema,
column, or behaviour change.

---

## 2. Rules the layer would be bound by

The original proposal listed uncertainty-preserving *principles*. Stated as
prose they are unfalsifiable, so they are restated here as rules a future
implementation would be checkable against. Each names the precedent it inherits
from, because every one of them already exists somewhere in the current
pipeline.

**R1 — MUST NOT mutate source rows.** No person-graph process may rewrite,
overwrite, or delete a row of `cells.parquet`, `persons.parquet` or
`households.parquet`. All output is a derived table in a separate store (§1.3).
*Precedent*: the work-unit contract's re-runnability
([DESIGN.md](../DESIGN.md#4-architecture) §4) and the cell cache keyed on
`(image SHA256, layout_version, cell_id)`
([`phase0.md`](phase0.md#77-idempotency) §7.7), which already make a re-read a
diff rather than an edit.

**R2 — MUST distinguish source facts from inferred facts.** A field read off the
image (with its per-cell `confidence`, `alternates`, `tier`, `method` and
`ink_fraction` — `CELL_COLUMNS`, `pipeline/parquet.py:44-88`) and an inferred
field (a cross-record link, an imputed birth year, a normalized place) must
never share a column or a response shape without a marker saying which is which.
*Precedent*: `household_number_source` and `key_source`
(`pipeline/assemble.py:105-107`) already record whether a household key was
*read* or *inferred*, and [`phase0.md`](phase0.md#73-rows-and-households) §7.3
states that a boundary-inferred ordinal "is **not** citable as a family number".

**R3 — MUST attach a confidence to every cross-record link.** Identity is never
asserted as a boolean. A link with no score is not publishable output.
*Precedent*: every cell carries `confidence`, and the escalation ladder is built
on the threshold rather than on a yes/no read (`_settled_number`,
`pipeline/assemble.py:303`, refuses an unsettled household number precisely
because unsettled digits "merged unrelated people from eight different frames
into one 25-person household").

**R4 — MUST retain competing candidates.** Plausible alternative links are kept,
not discarded in favour of the top match. A response that shows only the winner
hides exactly the information a researcher needs to disagree.
*Precedent*: the `alternates` column already exists per cell
(`pipeline/parquet.py:69`), for the same reason at a smaller grain.

**R5 — MUST expose the evidence behind each link.** Which fields agreed, which
disagreed, how they were weighted, and under which resolver version — not a
bare score. *Precedent*: the provenance set `REQUIRED_PROVENANCE`
(`pipeline/parquet.py:92-100`) — `model_id`, `prompt_version`, `image_sha256`,
`layout_version`, `pipeline_version`, `run_id`, `run_timestamp` — is asserted on
every published table today; a link is a stronger claim than a cell read and
cannot carry weaker provenance.

**R6 — MUST make corrections auditable and append-only.** A changed or rejected
link is a new record superseding the old one, never an in-place edit; the prior
state stays queryable. *Precedent*: key revocation in the API is a tombstone
(`revoked_at`), not a `DELETE`, because "the audit trail is worth more than the
row" ([`api-billing.md`](api-billing.md#schema) § Schema).

**R7 — MUST keep the layer optional.** The CC0 record-level release must ship
complete, usable, and dependency-free whether or not any person-graph output
exists. No record-table column, API response, or documented contract may become
required-reading-through-the-graph. *Precedent*: "sell the *service*, never the
data" ([DESIGN.md](../DESIGN.md#8-product--positioning) §8), and the API's
standing rule that a quota-exceeded response points the caller at the bulk
download ([`api-billing.md`](api-billing.md) § intro).

**R8 — SHOULD let a downstream user recompute or reject a link
independently.** The evidence exposed under R5 should be sufficient to
reproduce the link decision from the CC0 records alone, not merely to read a
score off it. This is a "should" rather than a "must" because a resolver may
legitimately use a model whose exact output is not bit-reproducible; in that
case the *inputs and the decision rule* must still be published, and the gap
stated openly. *Precedent*: [`architecture-v2.md`](architecture-v2.md#32-the-1940-calibration-protocol)
§3.2's insistence that a threshold be fitted on one set and evaluated on a
held-out set, with the accuracy consequence published in the release.

---

## 3. When any of this becomes startable

The original proposal's seven steps are mapped below onto the phases that
actually exist ([DESIGN.md](../DESIGN.md#6-phasing) §6, sharpened by
[`architecture-v2.md`](architecture-v2.md#6-calibration-decade-vs-payoff-decade)
§6). The column that matters is the third one: **what has to land first**.

| Step (original proposal) | Earliest phase it becomes startable | What must land first |
|---|---|---|
| 1. Stable identifiers for records and households | **Phase 1** (design work: now) | Phase-0 gate (#4) passed; a published `persons.parquet` / `households.parquet` for a full state |
| 2. Normalize names, birth years, locations, relationships | **Phase 1** for intra-decade experiments; meaningful cross-decade only at **Phase 3** | State-scale published data; τ decided ([`architecture-v2.md`](architecture-v2.md#32-the-1940-calibration-protocol) §3.2 step 1, [§8 Q4](architecture-v2.md#8-open-questions)); an accuracy report |
| 3. Candidate links between adjacent census years | **Phase 3** at real scale; the Phase-1 1930 pilot ED is a *prototype* substrate only | Two decades transcribed for overlapping geography |
| 4. Publish confidence-scored links for a limited area | **Phase 3** | Step 3 done; a stated quality posture for inferred data (§4) |
| 5. Evidence-review API | **Unphased** | Step 4 shipped *and* used |
| 6. User-proposed corrections without touching source data | **Unphased** | Step 5 shipped; the correction mechanism DESIGN.md §6 Phase 2 already contemplates |
| 7. Unified historical-person graph across other sources | **Unphased** | Everything above, plus per-source licensing review |

**Phase 0 (#4, not yet
passed).** One ED, 720 person rows, 655 occupied lines
([`phase0.md`](phase0.md#73-rows-and-households) §7.3). There is nothing to link
— a single ED in a single decade contains no cross-census pair by construction.
Person-graph work through Phase 0 is **this document and nothing else**.

**Phase 1 (one full 1940 state, plus a 1930 pilot ED).** Still single-decade at
scale, so no cross-census corpus exists yet. Two things nonetheless change:
`record_id` becomes mintable against real published data rather than a
hypothesis, and household assembly exists at state scale as a proving ground for
*intra*-decade work — including the 1940 form's residence-1935 columns
(`residence_1935_city` / `_county` / `_state`, already flattened into
`persons.parquet` by `PERSON_FIELDS`, `pipeline/assemble.py:52-54`), which are a
per-row migration signal a future resolver would use as a feature. The 1930
pilot ED that [`architecture-v2.md`](architecture-v2.md#6-calibration-decade-vs-payoff-decade)
§6 point 4 schedules inside Phase 1 is **the first moment two decades of
transcribed data exist for the same geography** — worth noting as the earliest
point cross-census work has *any* substrate, while being explicit that one
pilot ED is a prototype substrate, not a production one.

**Phase 2 (full 1940).** The first full-decade dataset, and therefore the
calibration side of any future cross-decade pair — the same role 1940 already
plays for transcription accuracy
([`architecture-v2.md`](architecture-v2.md#6-calibration-decade-vs-payoff-decade) §6).

**Phase 3 (1930 — the payoff decade, "no free index exists anywhere").** Once
1930 is fully transcribed, both endpoints of a real 1930↔1940 pair exist at
scale for the first time. This is the earliest point steps 2–4 are buildable as
a project rather than a single-county prototype.

**Steps 5–7 get no phase.** They depend on step 4 shipping and being used by
real people first. Assigning them a phase now would be inventing a schedule.

**One asymmetry to record before anyone starts.** For *transcription*, 1940
supplies a free answer key — the FamilySearch volunteer index covers every
person ([DESIGN.md](../DESIGN.md#3-data-access-all-live-verified-2026-07-29) §3),
which is what makes [`architecture-v2.md`](architecture-v2.md#32-the-1940-calibration-protocol)
§3.2's calibration protocol possible. For *linkage* there is no equivalent: no
open, complete, verified set of cross-census identity links exists to calibrate
against. Whatever replaces it — hand-verified link samples, agreement between
independent resolvers, published family trees with their own error rates — is an
unsolved methodological question, and any linkage confidence score is
uncalibrated until it is answered. The `sample-size honesty` warning in
[`architecture-v2.md`](architecture-v2.md#32-the-1940-calibration-protocol) §3.2
applies here with more force, not less.

---

## 4. A `/people` surface — illustration only

**No route is being built, and `/people` does not exist after this document
lands.** The sketch exists to show what reusing the current API machinery would
and would not cover.

### What it would reuse unchanged

A future `/people/*` surface inherits, rather than reinvents,
[`api-billing.md`](api-billing.md#endpoints)'s existing machinery: `Authorization:
Bearer csk_live_…` keys hashed into D1, the `withMetering()` wrapper that
enforces quota and attaches `X-RateLimit-*` headers so no handler can misreport
them, UTC-day KV counters, and the single error envelope
(`{"error":{"code","message",…}}`) with its published code list
([`api-billing.md`](api-billing.md#rate-limiting) § Rate limiting). Inventing a
parallel auth or metering path for inferred data would be strictly worse.

It also inherits a rule that currently forbids it: there is deliberately **no**
`/v1/search` today, because "inventing an endpoint that returns nothing would be
exactly the overclaiming this project refuses to do"
([`api-billing.md`](api-billing.md#endpoints) § Endpoints). The same rule applies
here — `/people` may not exist before a graph does.

### What it could not reuse: the quality posture

The record API returns **source facts** with per-cell confidence. A `/people`
response returns **inferred claims**. That is a different contract, and it needs
a different response shape: every appearance carries a confidence, competing
candidates are present rather than pruned (§2, R4), the evidence is itemized
(R5), and the resolver version is on the response (R5, §1.3). A `/people`
response that looked like a record response would be lying about its epistemic
status.

Illustratively — **not a committed contract**, names and shapes all provisional:

```jsonc
GET /people/{person_graph_id}

{
  "person_graph_id": "pg_…",
  "graph_version": "person-graph/v0",     // §1.3: ids may not survive re-clustering
  "preferred_name": "Robert Walters",
  "estimated_birth_year": { "value": 1878, "inferred": true, "confidence": 0.72 },
  "appearances": [
    { "record_id": "1900/…/…/12", "confidence": 0.96, "evidence": ["name.exact", "birth_year±1", "county.same"] },
    { "record_id": "1910/…/…/07", "confidence": 0.89, "evidence": ["name.edit1", "birth_year±2", "spouse.name.exact"] }
  ],
  "alternative_links": [
    { "record_id": "1910/…/…/31", "confidence": 0.41, "rejected_because": ["birth_year±9"] }
  ],
  "provenance": { "resolver_version": "…", "generated_at": "…" }
}
```

A `GET /people/search?name=…&birth_year=…&state=…` returning candidate *people*
rather than candidate *rows* is the other half of the original proposal's
sketch, and is equally illustrative.

### Explicitly not decided

- **Protocol shape.** REST under `/v1/people`, GraphQL, or MCP-only.
  [DESIGN.md](../DESIGN.md#8-product--positioning) §8 already commits to an MCP
  server and "stable person/page IDs" for the record corpus; whether the graph
  is exposed the same way is open.
- **Tier.** Free, paid, or unavailable via the hosted API at all. Note that
  §2 R7 keeps the *record* release CC0 and unmetered regardless.
- **Licensing of the inferred layer.** Distinct from the record corpus's CC0
  commitment, which this document does not touch. Open.
- **Hosting shape.** [`api-billing.md`](api-billing.md) and
  [`cloudflare.md`](cloudflare.md) describe Workers + D1 + KV + R2, sized for a
  static corpus and a light metered surface. Whether graph traversal at national
  scale belongs in that shape is unexamined — and the current docs are explicit
  that even search endpoints "do not exist — there are no transcriptions yet".
- **Row identifier exposure.** Whether the API exposes `record_id` as its row
  identifier, or keeps a separate public identifier. Open (§1.2).

---

## 5. What this document does not decide or build

Stated unambiguously, because the whole point of the rescope was to keep this
increment cheap:

- **No schema change.** `pipeline/parquet.py` is untouched: `CELL_COLUMNS`,
  `PERSON_BASE_COLUMNS`, `HOUSEHOLD_COLUMNS`, `REQUIRED_PROVENANCE` and the
  `censusapi/ed-transcription/v1` schema identifier are exactly as they were.
- **No behaviour change.** The only edit under `pipeline/` alongside this
  document is a `#:` field comment on `PersonRow.person_id`
  (`pipeline/assemble.py:118-122`) pointing at §1. No dataclass field, no column,
  no function, no threshold, no test expectation changed.
- **No entity-resolution or matching code of any kind.** No normalizer, no
  blocking strategy, no scorer, no clustering, no `people.parquet`.
- **No new API routes.** `/people` does not exist, is not scheduled, and must
  not be created before there is a graph to serve.
- **No rename.** `person_id` and `household_key` keep their names (§1.4); the
  naming observation is a flag for a human, not a decision.
- **No committed algorithm, model, or timeline** for cross-census matching. §3
  names the earliest phase each step *could* start, which is not a schedule.
- **No licensing decision for the inferred layer.** The record corpus's CC0
  commitment ([DESIGN.md](../DESIGN.md#8-product--positioning) §8) is unaffected
  and unqualified by anything here.
- **Nothing in [`docs/phase0.md`](phase0.md#7-phase-0-transcription-run-accuracy-and-costpage)
  §7 is restated or revised.** It is auto-generated from a real run
  (`python -m pipeline.run --report docs/phase0.md`); every number quoted above
  is cited to it, never re-derived.
