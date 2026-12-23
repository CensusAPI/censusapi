# CensusAPI — Founding Design Document

*2026-07-29. Feasibility research conducted with live verification of all
data-access claims; sources inline.*

## 1. Mission

Build the first open, machine-readable, name-searchable index of historical
US census records (1850–1950): CC0 bulk data + a hosted API that welcomes
both humans and AI agents.

## 2. Why this doesn't exist yet

- **Ancestry**: its census index *is* its moat; will never open it.
- **FamilySearch**: free search but login-walled, no bulk data, no API for
  records (partner-gated), blocks bots.
- **IPUMS**: has full-count transcriptions 1850–1950 *with names* — but
  names are restricted-license only (research proposals, DUAs). Built to
  stay demographic, not genealogical.
- **NARA**: publishes images freely and built an AI index for 1950 only;
  indexes only appear when a new decade is released.
- Nobody with the capability has the incentive. An individual with AI
  leverage, no moat, and CC0 intent occupies an empty niche.

Agent angle: Find A Grave, JewishGen, Ancestry properties, and most
genealogy sites serve `Disallow: /` to AI crawlers (verified 2026-07-29).
Genealogy is a natural agent workload with zero legitimate data sources.
First mover on agent-friendly access owns that demand.

## 3. Data access (all live-verified 2026-07-29)

| Decade | Imagery | Access | Notes |
|---|---|---|---|
| 1950 | ~6.5M schedule images | `s3://nara-1950-census` (us-east-2), anonymous | >165 TB incl. TIFFs; ~6 MB JPEG derivatives; ED maps + descriptions included. [registry.opendata.aws/nara-1950-census](https://registry.opendata.aws/nara-1950-census/) |
| 1940 | ~3.7M JPGs, 15.1 TB | `s3://nara-1940-census` (us-east-2), anonymous; `aws s3 sync --no-sign-request` | Live since 2012. [archives.gov/developer/1940-census](https://www.archives.gov/developer/1940-census) |
| 1850–1930 | Essentially complete microfilm scans | Internet Archive, Allen County PL uploads (`us_census` collection, 24,320 items) | e.g. 1930: 2,669 IA items vs 2,667 official rolls. Older grayscale microfilm — lower quality than partner rescans (accuracy tax). |
| 1890 | Mostly destroyed (1921 fire) | — | Fragments only. |
| 1960+ | Sealed | 72-year rule | 1960 opens April 2032. |

Bonus asset: `1950census.archives.gov/api/search/` is a live, undocumented,
no-auth JSON API returning NARA's AI-index names + community corrections
per page — harvestable as a bootstrap/comparison corpus (not bulk-published).

Ground truth: the 1940 FamilySearch volunteer index covers every person —
a complete, free-to-check answer key for grading and fine-tuning.

## 4. Architecture

### Tiered transcription ladder

> **Superseded as the top-level pipeline shape (2026-07-30).** The page-level
> architecture is now [`docs/architecture-v2.md`](docs/architecture-v2.md):
> **GPU bulk OCR → programmatic page grading → frontier patch-repair**. Two
> measurements forced the change — `docs/phase0.md` §7.9 found that Tier-1
> conventional OCR settles *blanks only* (0.0% exact on 1940 microfilm
> handwriting), not the ~95% assumed below; and `docs/tier2-model-matrix.md`
> Benchmark B found a census-trained specialist beats frontier VLMs on covered
> fields at ~$0. v2 escalates **pages**, not cells.
>
> The ladder below is **retained, rescoped**: it is the *intra-page* fallback
> mechanism that v2's stage 3 invokes on the flagged cells of a flagged page,
> not the shape of the whole pipeline. Read it as "how a hard cell gets
> resolved", not "how the census gets transcribed".

1. **Tier 1 (near-free)**: conventional OCR / small fine-tuned open vision
   model reads every cell. Fixed printed forms mean known layout per year;
   ditto marks, checkboxes, ages, and headers are trivial.
   *(Measured revision: Tier-1's real value is triage and geometry — the ink
   gate, registration, and household structure — not transcription. See
   `docs/phase0.md` §7.9 finding 2.)*
2. **Tier 2**: capable VLM reads only cells flagged low-confidence — mostly
   names and places.
3. **Tier 3**: frontier model (later: human correction queue) reads only
   *disagreements* between two independent Tier-2 reads.

Every model-generation improvement moves volume down the ladder. Re-runs
touch only Tier-2/3 cells — never the settled 95%. *(The idempotency
guarantee holds and is measured in `docs/phase0.md` §7.7; the "settled 95%"
figure does not — it is 27.3%, and all of it blanks.)*

### Work-unit contract

Unit = one enumeration district (ED). ~100k+ EDs per decade; independent,
idempotent, objectively gradeable (1940). Contract:

- **In**: ED id, image list (hashes), form-layout template version.
- **Out**: versioned Parquet — rows, per-cell text + confidence + candidate
  alternates, household assembly, provenance (model id, prompt version,
  image hash, timestamp).
- Units re-runnable forever; a 2029 re-read of a 2027 unit is a diff,
  not a migration.

### Orchestration: Loom

The census is the ideal sweep workload: homogeneous, parallel, checkpointed,
with per-unit accuracy grades enabling automatic retry-with-bigger-model
below threshold. Dogfood loop: the census stress-tests Loom's scheduling,
retry, cost-accounting, and quality gates at low stakes with ground truth;
"Loom transcribed the 1940 census" is both projects' credibility artifact.

### Hosting

Cloudflare-first. Transcribed decade ≈ 20–60 GB Parquet → R2 ($0.015/GB-mo,
**zero egress** — bulk distribution is free). Images stay at NARA/IA (link
with provenance; mirror later only if needed). Search: sharded read-only
SQLite/index files on R2 queried from Workers, or a small VPS behind the
CDN. API metering in Workers KV. Steady state $10–50/mo until traffic pays.

## 5. Grading (the number that decides everything)

Benchmark every 1940 unit against the FamilySearch index:

- surname/given exact-match %, edit-distance≤1 %
- per-column accuracy; per-cell calibration (does 0.9 confidence mean 90%?)
- publish per-county accuracy tables with the data

Disagreements with the human index become labeled hard examples for
fine-tuning — 1940 is a training asset, not just a benchmark.

## 6. Phasing

- **Phase 0 (weekend, ~$20)**: one 1940 ED end-to-end (image → cells →
  rows → households → graded Parquet). Output: error rate + cost/page.
  Go/no-go numbers for everything else.
- **Phase 1 (months)**: one full 1940 state. Publish Parquet + accuracy
  report + minimal search page + API with metering from day one.
- **Phase 2 (year-ish)**: full 1940. Versioned open-data release,
  correction mechanism (PR-style), MCP server, free/paid tiers live.
- **Phase 3**: next decade — 1930 (biggest value-add: no free index exists
  anywhere) vs 1950 (freshest demand, NARA baseline to beat, harvestable
  bootstrap index). Decide with Phase-2 economics in hand.

## 7. Economics

Transcription (the real cost): 1940 ≈ 3.7M pages. At 2026 batch-API pricing
(order $0.005–0.02/page for capable small VLMs) → $20–75k via APIs, or
drastically less with a 1940-fine-tuned open model on own GPU (electricity
scale). Funding, in order of reliability:

1. **Falling compute costs** — ~2x/year; patience is a funding source.
2. **Grants/institutions** — NEH digital humanities, demography labs
   (CenSoc), genealogy societies, possibly NARA itself.
3. **API revenue** — covers hosting early; funds compute only if the
   agent-traffic bet pays off. Plan for sustainability, not profit.

## 8. Product & positioning

- Bulk data CC0, forever, no gate — sell the *service*, never the data
  (OpenStreetMap model). This keeps allies (Reclaim The Records, academia)
  and prevents fork-resentment.
- Free tier: N searches/day per key, generous for hobbyists.
- Paid tier: volume, batch endpoints (500 names in → scored candidates
  out), commercial use, exports.
- Agent-first: MCP server, llms.txt, stable person/page IDs, per-cell
  confidence in responses, documented honest rate limits. *(What "stable
  person/page IDs" do and do not promise — today's `person_id` addresses an
  *appearance*, not a person — is written up in
  [`docs/person-graph.md`](docs/person-graph.md) §1, along with the identifier
  contract a future cross-census layer would need. Design only; nothing there
  is built.)*
- Disclaim Bureau affiliation prominently (api.census.gov = modern
  aggregate stats; different product, and their record-less searchers
  become our users).

## 9. Naming & namespace (status 2026-07-29)

- **censusapi.org** — registered 2026-07-29. Primary.
- "Open Census Dataset" is the name of the CC0 data.

## 10. Risks

- **Accuracy floor**: if Phase-0 name error rates are bad on microfilm-era
  handwriting, the ladder gets more expensive. Mitigation: measure first;
  ensemble; publish confidence honestly rather than overclaim.
- **Pre-1930 image quality**: IA microfilm is grayscale, variable; the
  partner rescans stay paywalled (NARA reversion rights unenforced — see
  Reclaim The Records FOIA). Accept the tax or wait.
- **Incumbent response**: FamilySearch could open its indexes (good for
  the world, ends the differentiation — acceptable outcome). Ancestry
  legal noise: none plausible over PD images + own transcription.
- **Sustainability**: keep the always-on surface minimal (static data +
  Workers); the project must survive years of $0 revenue.
- **1950 API dependency**: the undocumented NARA endpoint could vanish —
  harvest early if Phase 3 chooses 1950.

## 11. Immediate next steps

- [x] censusapi.org registered
- [ ] Reserve GitHub org `censusapi` (manual, free)
- [ ] Phase 0: pick one Illinois 1940 ED; sync its images from `s3://nara-1940-census`
- [ ] Layout template for the 1940 form (column boxes, row grid)
- [ ] Tier-1/Tier-2 pipeline prototype; grade vs FamilySearch index
- [ ] Write up Phase-0 numbers → go/no-go on Phase 1
