# Phase 0 — Image acquisition for one 1940 enumeration district

Phase 0 of [DESIGN.md](../DESIGN.md) §6 takes a single 1940 enumeration district
(ED) end-to-end: image → cells → rows → households → graded Parquet. This
document covers the **first** step only: getting one ED's schedule images onto
disk, reproducibly, with per-image provenance.

Everything below was verified live on **2026-07-29** against the public bucket.

---

## 1. The chosen ED: Livingston County, IL — **53-51**

| Field | Value |
|---|---|
| ED id | `53-51` |
| County | Livingston County, Illinois (county number 53) |
| Description | `SULLIVAN TOWNSHIP OUTSIDE CULLOM VILLAGE` |
| Schedule pages | 18 JPEGs (+ 1 ED-description image) |
| Total size | 56.3 MB (≈ 3.0 MB per page, 7160 × 5372, 300 DPI, 8-bit grayscale) |
| NARA roll | `m-t0627-00837`, frames `01072`–`01089` |
| Manifest | [`data/manifests/il-53-51.json`](../data/manifests/il-53-51.json) |

### Why this ED

**1. It contains a documented household — free ground truth.**
This is the decisive reason. An existing 1940 census citation places **Lee W. Zollinger (57)** and
**Alice M. Zollinger (53)** in *Sullivan Twp, Livingston, Illinois*,
**ED 53-51**, family 48, roll `m-t0627-00837`, frame `01077`, page 3B, lines
42–43, with a hired man **John Gates (24)**.

Every element of that citation was confirmed against the downloaded image:
frame `01077` is present in ED 53-51's key list, and on side B of that sheet
line 42 reads `Zollinger, Lee W ⓧ / Head`, line 43 `Alice M / wife`, line 44
`Gates, John / Hired man`, household number 48. So Phase-0 transcription output
for this ED can be checked by eye against a known household, not just graded
statistically against the FamilySearch index.

**2. Size is right for a ~$20 weekend.** 18 pages sits just under the
Illinois median ED size of 26 pages — big enough for a meaningful per-column
error rate (18 pages × 40 lines ≈ 700 person-rows), small enough that a full
Tier-1 + Tier-2 + Tier-3 pass is cheap and fast to iterate on.

**3. Rural township = a favourable but not trivial baseline.** A single
enumerator wrote the whole ED, so handwriting is consistent; farm households
exercise ditto marks, the "lives on a farm" column, and household assembly
across page breaks. It avoids the hardest-case city wards (Bloomington,
Pontiac) while still being real cursive microfilm, so the measured error rate is
an honest floor rather than a best case.

Runner-up: `53-50` (`SULLIVAN TOWNSHIP, CULLOM VILLAGE`, 14 pages) — the same
township's village half, adjacent frames on the same roll. It is the natural
second unit if a two-ED comparison (village vs. rural) is wanted, and it shares
the same ED-description image.

`scripts/fetch_1940_ed.py --list-eds --county livingston-county` (or
`--county mclean-county`) prints every candidate ED with its page count if a
different unit is wanted later.

---

## 2. Bucket layout

Bucket: **`s3://nara-1940-census`**, public, anonymous, no credentials, no
requester-pays. `~3.7M` JPEGs, 15.1 TB total.

> **Region correction.** DESIGN.md §3 previously listed this bucket as
> `us-east-1`; it was corrected to **`us-east-2`** (see #15). The live evidence:
> `x-amz-bucket-region: us-east-2`, and
> `https://nara-1940-census.s3.us-east-1.amazonaws.com/...` returns **301**
> while the `us-east-2` endpoint returns 200/206. The bucket's own
> `metadata/json/*.json` files agree (`"image_host":
> "https://nara-1940-census.s3.us-east-2.amazonaws.com/"`). The regionless
> endpoint `nara-1940-census.s3.amazonaws.com` also works, but the script pins
> `us-east-2` explicitly to avoid the redirect.

### Top-level prefixes

| Prefix | Contents |
|---|---|
| `population-schedules/` | The schedule images — the transcription input |
| `ed-descriptions/` | Scans of the ED definition sheets (verbal boundary descriptions) |
| `ed-maps/` | ED boundary maps, per county |
| `metadata/` | `json/<st>.json` machine-readable index + `html/<st>-summary.html` |
| `zip/` | Bulk archives (not used — per-ED fetching is finer-grained) |

### Key layout

```
population-schedules/<state>/<county-slug>/ed/<ed-id>/<roll>-<frame>.jpg
ed-descriptions/<state>/<county-slug>/<roll>-<frame>.jpg
ed-maps/<state>/<county-slug>/<roll>-<frame>.jpg
metadata/json/<state>.json
```

- `<state>` — lowercase two-letter abbreviation (`il`). 56 values, including
  territories (`as`, `gu`, `pr`, `vi`, `pc` = Panama Canal Zone).
- `<county-slug>` — lowercased, hyphenated county name **including** the word
  `county`: `livingston-county`, `mclean-county`, `dupage-county`.
- `<ed-id>` — `<county-number>-<ed-number>`, e.g. `53-51`. Unique **within a
  state only**; a few carry a letter suffix where NARA split an oversized ED
  (`53-40A`, `53-40B` both describe Pontiac Ward 4).
- `<roll>-<frame>` — `m-t0627-<roll>-<frame>`: NARA microfilm publication T627
  for schedules, T1224 for ED descriptions. **Frame numbers are the join key to
  external citations** — Ancestry/MyHeritage/FamilySearch citations quote
  `Roll m-t0627-00837 / Frame 01077`, which maps directly onto the S3 filename.
  Frames are sequential across an ED and continue across ED boundaries within a
  roll.

Lexicographic key order equals page order within an ED, because frame numbers
are zero-padded. The script sorts keys, so page order is deterministic and does
not depend on listing order.

---

## 3. Enumeration: use the published index, don't crawl

**A complete ED → S3-key index already exists**: `metadata/json/<state>.json`.
No crawler is needed for the normal path.

`metadata/json/il.json` is 26.5 MB and covers **102 counties / 8,328 EDs /
219,590 schedule images**. Shape:

```jsonc
{
  "name": "Illinois",
  "abbreviation": "IL",
  "image_host": "https://nara-1940-census.s3.us-east-2.amazonaws.com/",
  "maps": [ "ed-maps/il/..." ],
  "county": [
    {
      "name": "Livingston County",
      "maps": [ "ed-maps/il/livingston-county/..." ],
      "ed-summary": [
        {
          "ed": "53-51",
          "description": "SULLIVAN TOWNSHIP OUTSIDE CULLOM VILLAGE",
          "images": {
            "descriptions": [ "ed-descriptions/il/livingston-county/m-t1224-00096-01839.jpg" ],
            "schedules":    [ "population-schedules/il/livingston-county/ed/53-51/m-t0627-00837-01072.jpg", "..." ]
          }
        }
      ]
    }
  ]
}
```

Notes on the index:

- One GET (26.5 MB for IL) yields every key in the state. The script caches it
  under `data/cache/metadata/<state>.json`, so subsequent EDs in the same state
  cost zero listing requests.
- The `images.schedules` array is **not** in page order — sort it.
- `descriptions` is shared by all EDs defined on the same ED-description sheet
  (`53-50` and `53-51` share `m-t1224-00096-01839.jpg`).
- **Parity verified**: the index's 18 keys for `53-51` are byte-for-byte the
  same set as a live `ListObjectsV2` walk of
  `population-schedules/il/livingston-county/ed/53-51/`. The index is not stale
  for this county.
- The `ed-summary[].description` text is a genuinely useful free input for
  Tier-1: it names the township/city/ward and any institution (hospital, jail,
  convent) that the ED covers.

### Crawler fallback (`--source crawl`)

Implemented and tested, for the case where a state index is absent or does not
cover a requested ED. It issues `GET /?list-type=2&prefix=...` requests and
follows `NextContinuationToken` to the end — mandatory, since S3 caps a listing
response at 1000 keys regardless of `max-keys`.

- With `--county`: one paginated listing of the ED prefix.
- Without `--county`: lists `population-schedules/<state>/` with `delimiter=/`
  to get all county slugs (102 for IL), then probes each for the ED prefix and
  stops at the first non-empty one. ~13 s for IL.

---

## 4. Running it

Requirements: **Python 3.9+ standard library only.** No `pip install`, no AWS
CLI, no boto3, no credentials.

```bash
# The Phase-0 ED (default): 18 pages + ED description → 56 MB, ~14 s
scripts/fetch_1940_ed.py

# Explicitly, with per-image logging
scripts/fetch_1940_ed.py --ed 53-51 --state il -v

# Re-hash what's on disk against the committed manifest (no network at all)
scripts/fetch_1940_ed.py --ed 53-51 --verify

# Browse candidate EDs with page counts before committing to one
scripts/fetch_1940_ed.py --list-eds --county livingston-county
scripts/fetch_1940_ed.py --list-eds --county mclean-county

# Enumerate without downloading
scripts/fetch_1940_ed.py --ed 57-66 --dry-run

# Exercise the fallback crawler / pagination
scripts/fetch_1940_ed.py --ed 53-51 --source crawl --page-size 7 --dry-run

# Fetch only the first N pages while iterating on downstream tooling
scripts/fetch_1940_ed.py --ed 53-51 --limit 3

# Offline unit tests (manifest schema, idempotency, index parsing, pagination)
python3 scripts/test_fetch_1940_ed.py
```

Full flag list: `scripts/fetch_1940_ed.py --help`.

**`--limit N`** fetches only the first N schedule images and marks the manifest
`"partial": true`. Such a manifest is written to a distinct
`data/manifests/<state>-<ed>-partial.json` sibling — which is gitignored — so a
limited run can never overwrite (or dirty the diff of) the committed full
manifest. A limited run also *reads* its prior hashes from that sibling, and
`--limit --dry-run` writes nothing at all.

**Idempotency.** A second run of the same command re-hashes the local files,
reports `19 cached`, performs **zero** image GETs, and leaves the manifest
byte-identical (timestamps are excluded from change detection and carried over
from the previous file). A file whose SHA256 no longer matches the manifest is
re-downloaded automatically. Measured: 14 s cold, 0.13 s warm.

### Paths

| Path | Committed? | Contents |
|---|---|---|
| `data/manifests/<state>-<ed>.json` | **yes** | Manifest: keys, sizes, SHA256s, provenance |
| `data/raw/1940/<state>/<county-slug>/<ed>/` | no | The JPEGs |
| `data/cache/metadata/<state>.json` | no | Cached state index |

`data/.gitignore` (`*` + `!manifests/`) is the authoritative rule for
everything under `data/`. The repo-root `.gitignore` also lists `data/raw/`;
that entry stays correct and is simply subsumed by the broader nested rule, so
the two compose rather than conflict.

Manifests are named `<state>-<ed>.json`, not `<ed>.json`: 1940 ED ids are only
unique within a state, so a bare `53-51.json` would collide as soon as a second
state is fetched.

---

## 5. Manifest schema (`censusapi/ed-image-manifest/v1`)

This is the **In** half of the DESIGN.md §4 work-unit contract — "ED id, image
list (hashes)" — and the provenance anchor for everything downstream: a
transcription row can always be traced to an exact image by SHA256, and a 2029
re-read of a 2027 unit is a diff against the same hashes rather than a
migration.

```jsonc
{
  "schema": "censusapi/ed-image-manifest/v1",
  "census_year": 1940,
  "state": "il",
  "state_name": "Illinois",
  "ed": "53-51",
  "county": "Livingston County",
  "county_slug": "livingston-county",
  "bucket": "nara-1940-census",
  "region": "us-east-2",
  "endpoint": "https://nara-1940-census.s3.us-east-2.amazonaws.com",
  "enumerated_via": "index",          // "index" | "crawl"
  "local_root": "data/raw/1940/il/livingston-county/53-51",  // repo-relative
  "image_count": 19,
  "total_bytes": 56320956,
  "tool": "scripts/fetch_1940_ed.py",
  "tool_version": "1",
  "created_at": "2026-07-30T02:37:41Z",
  "updated_at": "2026-07-30T02:37:41Z",
  "images": [
    {
      "key": "population-schedules/il/livingston-county/ed/53-51/m-t0627-00837-01072.jpg",
      "filename": "m-t0627-00837-01072.jpg",
      "kind": "schedule",             // "schedule" | "ed-description"
      "bytes": 3213321,
      "sha256": "cb9f8591a585cc01c28efa053259171465b20548eb7704d17f11362b1499b81d"
    }
  ]
}
```

`images` is sorted schedules-first then by key, so it is in page order and the
manifest diffs cleanly. `local_root` is deliberately repo-relative — an
absolute path would differ per checkout and make the committed file
non-portable.

`validate_manifest()` in the script enforces the schema (required fields,
`census_year == 1940`, 64-hex lowercase SHA256, positive byte counts, no
duplicate keys or filenames) and is unit-tested offline in
`scripts/test_fetch_1940_ed.py`, including against the committed manifest.

---

## 6. Notes for the next Phase-0 steps

- **Image characteristics** (#7, layout template): 7160 × 5372, 300 DPI, 8-bit
  grayscale, ~3.0 MB JPEG. Each JPEG is **one side** of a sheet, 40 lines.
  Side A carries lines 1–40, side B lines 41–80, and the printed page number
  (`3B`) plus the line number is what external citations quote — so
  `(frame, line)` is the stable person address within an ED.
- **Free extras already fetched**: the ED-description image is in the manifest
  as `kind: "ed-description"`; it gives the ED's verbal boundary definition,
  useful for place normalization. ED maps (`ed-maps/`) are indexed per county
  in `metadata/json/il.json` but not downloaded.
- **Grading anchor** (DESIGN.md §5): start with the Zollinger household —
  ED 53-51, frame `m-t0627-00837-01077`, page 3B, household 48, lines 42–44
  (`Zollinger, Lee W` / `Alice M` / `Gates, John`). If the pipeline gets that
  household wrong, stop and fix before measuring anything else.
- **Cost/scale sanity**: 18 pages ≈ 700 person-rows for this ED; Illinois alone
  is 219,590 pages across 8,328 EDs. Per-page Tier-1/Tier-2 cost measured on
  this ED multiplies straight through to the DESIGN.md §7 estimate.


---

<!-- BEGIN pipeline-report -->

## 7. Phase-0 transcription run: accuracy and cost/page

*Generated by `python -m pipeline.run --report docs/phase0.md`. Every number below comes from the run recorded in the run manifest cited at the end of this section -- nothing here is hand-entered.*

### 7.1 What ran

| | |
|---|---|
| ED | `53-51` (Livingston County, IL) |
| Pages attempted | 18 |
| Pages transcribed | 18 |
| Layout template | `1.0.0` |
| Pipeline version | `0.1.0` |
| Tier-1 engine | `tesseract` (tesseract 5.5.3) |
| Tier-2 backend | `claude-cli` -- live `claude` CLI at /opt/homebrew/bin/claude (billed to the session's account) |
| Tier-2 prompt version | `1940-cell-read/v1` |
| Escalation threshold | 0.8 |
| Run id | `3c87fb0d21df` at 2026-08-02T08:53:12Z |
| Wall clock | 8s |

### 7.2 Where the cells landed on the ladder

| Outcome | Cells | Share of readable cells |
|---|---:|---:|
| Settled at Tier-1 | 6840 | 27.3% |
| Read by Tier-2 | 18216 | 72.7% |
| Still below threshold | 0 | 0.0% |
| **Readable total** | **25056** | |
| Not transcribed (office-use code boxes + printed line-number margins) | 6552 | — |
| **All cells in the Parquet** | **31608** | |

Office-use columns (`CODE (Leave blank)` and the lettered A-Z boxes) are in the schema for completeness but are never sent to an OCR engine or an API: they were filled by Census Bureau coders after collection, not by the enumerator, so reading them is not transcription. Same for the pre-printed line-number margins, whose values registration *measures* rather than guesses.

### 7.3 Rows and households

| | |
|---|---:|
| Person rows written (one per printed line) | 720 |
| Occupied lines (ink in the name column) | 655 |
| Households assembled | 150 |
| Mean / max household size | 4.37 / 18 |
| Households spanning a page break | 44 |
| Grouping key from a settled read of column 3 | 125 |
| Grouping key inferred from the column-3 boundary mark | 25 |

Household assembly has two mechanisms and always records which one it used. The preferred key is the **read** household number from column 3 (the value external citations quote as "family N"), carried down the household because the enumerator writes it once. When column 3 cannot be *read* — the normal case for a Tier-1-only run — the ink gate still reliably detects **that** a mark is there, and a mark in column 3 means a new household starts on that line, so households are delimited structurally and keyed by ordinal (`household_key = "seq0056"`, `household_number_source = "boundary-inferred"`). A boundary-inferred ordinal is **not** citable as a family number and the schema keeps it distinct so no consumer can mistake it for one.

A read household number is only accepted if it *settled* at the escalation threshold. That guard is load-bearing: unfiltered Tier-1 digit reads produced household numbers like `0`, `1`, `4` at confidence 0.0-0.3, which merged unrelated people from eight different frames into a single 25-person "household". Structure must not be driven by an unsettled read.

### 7.4 Cost

#### This pass's spend

**This pass re-read 0 cells; 18216 of the 18216 Tier-2 reads in this work unit were inherited from the cache.** The table below is therefore *this pass's* spend, not the cost of producing the transcription — the Tier-2 dollars were spent by the earlier pass(es) that populated the cache, exactly as the re-run-is-a-diff design intends (§7.7). The projection tables further down are what a from-scratch run of this workload costs.

Tier-2 ran through the `claude` CLI, so its calls were **billed to the authenticated CLI session** and per-token API dollars were never metered for this run — there is no measured API spend to report, and a `$0.0000` here would be an accounting fiction, not a price. The projection tables below are priced from `pipeline/cost.py`'s API price table; putting an API price on a measured workload is exactly their job.

| | |
|---|---:|
| Tier-1 spend (local compute, no API) | $0.0000 |
| Tier-1 OCR calls | 0 |
| Tier-2 cells read by this pass | 0 |
| Tier-2 cells that would escalate | 0 |
| Tier-2 input / output tokens | 0 / 0 |
| **Total API spend** | **not metered — billed to the `claude` CLI session** |
| **Measured $/page** | **n/a (CLI-billed)** |

#### The projection that matters

Escalation volume is what actually drives Tier-2 spend, and it is a property of the ED's cells, not of what this particular pass spent: it is counted here from the run's cell outcomes (every readable cell whose read settled at tier ≥ 2, plus any still below the escalation threshold), so a fully-cached re-run reports the same workload as the pass that paid to read it: **18216 escalated cells over 18 pages = 1012 cells per page**, with a mean crop area of 16,621 px (from the crop boxes recorded on this run's cell rows). Both are measurements, so the only assumptions left in the projection below are the token price and the prompt/reply overhead — not the workload.

Cost model: image tokens ≈ crop pixels / 750 (Anthropic's documented approximation), plus 290 prompt tokens per request and 18 per cell in, 25 per cell out. Prices from `pipeline/cost.py` (**verify before quoting** — the table is indicative as of 2026-07).

| Cells per Tier-2 request | Requests/page | Image tok/page | Prompt tok/page | Output tok/page | $/page | ED 53-51 (this unit) | Illinois, all 8,328 EDs | 1940 national |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1012 | 22,427 | 311,696 | 25,300 | $1.3819 | $25 | $303,445 | $5,112,920 |
| 12 | 84 | 22,427 | 42,673 | 25,300 | $0.5748 | $10 | $126,220 | $2,126,761 |
| 40 | 25 | 22,427 | 25,563 | 25,300 | $0.5235 | $9 | $114,949 | $1,936,840 |

At the pipeline's actual batch size (12 cells per request) this projects **$0.5748/page**, i.e. **$2,126,761** for the 1940 national corpus — **above** DESIGN.md §7's $20-75k envelope.

#### Which term dominates (and which lever therefore works)

The largest cost term is **the JSON reply (output tokens)**, at 66% of $/page. That matters because it tells you which lever is already spent. Batching is: the first table row shows what this workload would cost with no batching at all, and the pipeline already batches 12 cells per request. Pushing the batch further, to 40, recovers only another 9%, because batching amortises the fixed prompt and touches neither the crop images nor the reply. The levers with real headroom left:

| Change | $/page | 1940 national | vs. DESIGN.md §7 |
|---|---:|---:|---|
| *(baseline: batch 12, full 50-column form)* | $0.5748 | $2,126,761 | above |
| Terser reply format (measured 12.3 output tokens/cell instead of 25: `id\|text\|confidence` lines rather than a JSON object per cell) | $0.3815 | $1,411,602 | above |
| Cheaper model (Claude Haiku pricing) | $0.1916 | $708,920 | above |
| Column-selective escalation — read only the columns a name index needs (name, relationship, sex, age, birthplace, residence-1935), measured 23.1% of escalatable cells | $0.1330 | $491,966 | above |
| All three together | $0.0294 | $108,845 | above |

Every row above is costed at the pipeline's actual batch size (12 cells per request), the same as the baseline, so each row is the price of its own lever and nothing else — none of them re-banks the batching saving already accounted for in the table above. Column-selective escalation scales linearly with the cell count, so it is applied here as a multiplier on the measured escalation volume rather than re-measured. The combined row is the configuration Phase 1 should actually cost out.

**Both levers above are now implemented (issue #93), not just priced.** The terser reply format is `--tier2-reply-format lines`, and its 12.3 tokens/cell is measured, not asserted: `pipeline/cost.py`'s `reply_format_savings_ratio()` builds the exact `id|text|confidence` reply and the exact JSON reply `pipeline/tier2.py` would send over the same real transcribed sample (the anchor household graded in §7.5) and compares their lengths, then scales the JSON format's own measured 25 tok/cell (from live API usage) by that ratio — so the terser figure is a real byte-size measurement applied to a real API-usage number, not two independent guesses. Column-selective escalation is `--tier2-columns index` (or a custom comma list), defaulting to the same six-column index set named above; its 23.1% is `pipeline/layout.py`'s `index_column_cell_share()`, counted directly from `templates/1940/layout.json` rather than assumed. A cell a column selection excludes is recorded as `tier2_not_attempted` in the Parquet schema — its Tier-1 reading stands, and it is never silently absent — so a later pass with a broader selection reads it without ambiguity about whether it was tried. Both flags default to the pre-existing behavior (`json`, `all`) so the run recorded in §7.1-§7.3 above stays exactly reproducible.

A live re-run of this ED under the new configuration (to replace this projection with a second measured accuracy figure, per the acceptance criteria of #93) needs `ANTHROPIC_API_KEY` and a paid Tier-2 pass, which this environment does not have; see #93's PR description for what was measured without it (a deterministic reply-parsing round trip on the graded anchor household, showing the format switch is lossless when the model's transcription is unchanged) and what remains open (whether the terser prompt itself changes the model's own accuracy).

### 7.5 Accuracy

**Ground-truth source: `hand-verified`** — hand-verified: 3 people in 1 household(s) of ED 53-51, confirmed cell-by-cell against the NARA frame (ground_truth/il-53-51.json)

*Why this source:* FamilySearch index not available locally (login-walled; see FamilySearchIndexSource.MANUAL_STEPS), so the hand-verified household in docs/phase0.md §6 was used instead.

| Metric | Value |
|---|---:|
| Graded cells | 18 |
| Exact match | 14/18 (77.8%) |
| Edit distance ≤ 1 | 15/18 (83.3%) |
| Surname exact / ≤1 | 50.0% / 50.0% |
| Given name exact / ≤1 | 66.7% / 66.7% |

Per-column accuracy on the graded household:

| Column | Graded | Exact | Edit distance ≤ 1 |
|---|---:|---:|---:|
| `age_at_last_birthday` | 3 | 66.7% | 66.7% |
| `household_visitation_number` | 1 | 100.0% | 100.0% |
| `name` | 3 | 66.7% | 100.0% |
| `relationship_to_head` | 3 | 100.0% | 100.0% |
| `sex` | 3 | 100.0% | 100.0% |

Cell-by-cell, against the household `docs/phase0.md` §6 nominates as the stop-and-fix anchor:

| Line | Column | Expected | Transcribed | Conf. | Tier | Edit dist. |
|---:|---|---|---|---:|---:|---:|
| 42 | `name` | `Zollinger, Lee W` | `Bollinger Lee W` | 0.50 | 2 | 1 |
| 42 | `relationship_to_head` | `Head` | `Head` | 0.55 | 2 | 0 |
| 42 | `sex` | `M` | `M` | 0.68 | 2 | 0 |
| 42 | `age_at_last_birthday` | `57` | `57` | 0.62 | 2 | 0 |
| 42 | `household_visitation_number` | `48` | `48` | 0.45 | 2 | 0 |
| 43 | `name` | `Alice M` | `Alice M` | 0.62 | 2 | 0 |
| 43 | `relationship_to_head` | `Wife` | `Wife` | 0.78 | 2 | 0 |
| 43 | `sex` | `F` | `F` | 0.85 | 2 | 0 |
| 43 | `age_at_last_birthday` | `53` | `8` | 0.25 | 2 | 2 |
| 44 | `name` | `Gates, John` | `Gates, John` | 0.86 | 2 | 0 |
| 44 | `relationship_to_head` | `Hired man` | `Hired man` | 0.62 | 2 | 0 |
| 44 | `sex` | `M` | `M` | 0.93 | 2 | 0 |
| 44 | `age_at_last_birthday` | `24` | `24` | 0.85 | 2 | 0 |

### 7.6 Calibration

DESIGN.md §5 asks whether a 0.9-confidence cell reads correctly ~90% of the time. Counts are shown alongside the rates because a single hand-verified household is far too small a sample to bin finely -- this is the shape of the measurement, ready for the FamilySearch index to fill in.

| Confidence bin | Cells | Correct | Accuracy |
|---|---:|---:|---:|
| 0.2-0.4 | 1 | 0 | 0.0% |
| 0.4-0.6 | 3 | 2 | 66.7% |
| 0.6-0.8 | 5 | 5 | 100.0% |
| 0.8-1.0 | 4 | 4 | 100.0% |

### 7.7 Idempotency

Cell reads are cached under `(source image SHA256 from the manifest, layout_version, cell id)`. A cell is revisited only if it has no entry, or its cached confidence is still below the escalation threshold and it has not already had a Tier-2 read. This run:

| | |
|---|---:|
| Cells reused from cache (not cropped, not read) | 31608 |
| Cells read for the first time | 0 |
| Cells revisited because they were still unsettled | 0 |
| **Cells touched** | **0** |

**This was a re-run against an existing cache, so the table above is the idempotency measurement itself**: 0 cells were read for the first time, 31608 already-settled cells were reused without being cropped or read at all, and the only work done was on the 0 cells still below the escalation threshold.

That is what makes deploying a better Tier-2 model later a diff rather than a full re-transcription (DESIGN.md §4: "Re-runs touch only Tier-2/3 cells — never the settled 95%"). It also means the Tier-2 reads recorded here are durable: a later pass — including this one, if it was cache-served — inherits every settled cell and pays only for cells it actually re-opens.

### 7.8 Output

| Table | Path |
|---|---|
| `cells` | `data/derived/1940/il/livingston-county/53-51/cells.parquet` |
| `households` | `data/derived/1940/il/livingston-county/53-51/households.parquet` |
| `manifest` | `data/derived/1940/il/livingston-county/53-51/run.json` |
| `persons` | `data/derived/1940/il/livingston-county/53-51/persons.parquet` |

Parquet output lives under `data/derived/` and is **not committed** — `data/.gitignore` keeps bulk data out of git, exactly as it does for `data/raw/`. It is reproducible from the committed manifest + template + this package, and `run.json` alongside it carries the full provenance of the run that produced it.

### 7.9 Findings — what this means for Phase 1

> **Correction (2026-12-22):** finding 1 below was wrong for runs before geometry version 2. Registration ignored page
> tilt, so many crops held parts of two rows, and on frames 01073, 01075 and 01085
> right-hand columns were read from the neighbouring line. Those ED 53-51 readings
> are unreliable. See
> [`experiments/2026-12-22-page-tilt/`](experiments/2026-12-22-page-tilt/README.md).

**1. Geometry is solved. All 18/18 pages registered and cropped correctly.**

This was the open risk from #7, whose fractional bounds were calibrated on one frame while sibling frames vary 7144-7208 × 5356-5468 px and sit differently in the film frame. The diagnostic anchor finder in `scripts/overlay_template.py` fails or is rejected on 5 of these 18 pages; fitting the *whole* printed rule grid instead of four outer rules registers all 18, in 0.4s each. Sheet side (A vs B, i.e. lines 1-40 vs 41-80) is recovered by OCR'ing the **pre-printed** line-number margins, which also fixes the row phase semantically — a rule-comb fit alone is phase-ambiguous by exactly one row, and a one-row error would renumber every person on the page. Spot-check: the graded household lands on lines 42/43/44 of frame 01077, exactly where `docs/phase0.md` §6 says it is.

**2. Conventional OCR reads none of the handwriting. Tier-1's value is elsewhere.**

Graded against the hand-verified household, 18 of the 18 graded cells settled only at Tier-2; Tier-1 settled 0 of them, so Tier-1's own transcription score on this household is effectively 0/18 exact (0.0%) — §7.5's 77.8% is the *pipeline's* grade, earned at Tier-2, not Tier-1's. Not a bug and not a tuning problem: `tesseract` is trained on print, and every value on this form that a researcher wants — names, places, occupations, and even the one-character Sex and two-digit Age columns — is 1940 cursive on microfilm. Sweeping page-segmentation modes (7/8/10/13) and 3x-5x upscaling on the *easiest* cells changed nothing: age `57` came back as `47` and `s°7` at confidence 0.0, household `48` as `lo` and `ag`.

What Tier-1 *is* worth, measured:

- **The ink gate**: 6840 cells (27.3% of readable cells) resolved as genuinely empty with no OCR call at all. Blank cells measure 0.000-0.002 interior ink against 0.02-0.55 for written ones, so this is a wide, reliable margin — not a threshold balanced on a knife edge.
- **Registration**, via the printed line-number margins (item 1).
- **Structure**: the ink gate detects household-boundary marks in column 3 well enough to assemble 150 households averaging 4.37 people, without reading a single digit.

So DESIGN.md §4's premise that Tier-1 "reads every cell" and settles ~95% does **not** hold for 1940 microfilm with conventional OCR. It settles the *empty* cells. The revision Phase 1 should adopt: Tier-1 is a **triage and geometry** stage, and its accuracy target is the blank/non-blank decision, not transcription. A 1940-fine-tuned handwriting model (DESIGN.md §7's own preferred long-run option) is what would move real volume down the ladder.

**3. The budget does not close on the naive configuration, and batching is not the fix.**

Because Tier-1 settles only blanks, essentially every written cell escalates: 1012 cells per page. Projected at the pipeline's current batch size that is $0.5748/page → $2,126,761 nationally, above DESIGN.md §7's $20-75k envelope.

The instructive part is *why*. The dominant cost term is the JSON reply (output tokens) at 66% of $/page — not the fixed prompt. So the obvious lever, batching, is already spent: the pipeline batches 12 cells per request and pushing that to 40 recovers only another 9%. The §7.4 table costs out the levers with headroom left — all of them at the pipeline's actual batch of 12, so none of them re-banks that saving — and the three that compose — a terser reply format, a cheaper model, and escalating only the columns a name index needs — land at $0.0294/page, i.e. $108,845 nationally, back within the same order of magnitude as DESIGN.md §7's estimate. None of the three is a redesign, and two of them (the reply format and the column selection) are now implemented, not just priced -- see the note under the §7.4 lever table:

- **Shrink the reply, not the request.** Output tokens are priced ~5x input and the current JSON carries ~25 tokens per cell. A line-per-cell format cuts that severalfold for free.
- **Don't escalate what nobody will search.** The full 50-column form was transcribed here for completeness, but a name-searchable index needs name, relationship, sex, age, birthplace and residence — roughly a quarter of the escalated volume. This is a configuration change.
- **Match the model to the cell.** A one-character Sex column does not need the same model as a cursive surname; per-column model selection falls naturally out of the existing column-strategy metadata.

And the standing structural answer remains DESIGN.md §7's own: a 1940-fine-tuned open model on owned hardware takes per-cell API pricing out of the equation entirely. Phase 0's contribution is that the escalation volume is now a measured number rather than an assumption, so that trade can be evaluated.

**4. The work-unit contract holds up, and re-runs are cheap.**

Parquet output carries per-cell text, confidence, alternates, tier and full provenance; the cache means a second run on unchanged input re-reads only cells still below threshold (§7.7). So the expensive decision — which Tier-2 model to spend on — stays reversible: pointing the same ED at a better model re-reads the unsettled cells and leaves the rest alone.

**Verdict: proceed to Phase 1, with the Tier-2 reply format, model choice and column selection resolved first.** Geometry, provenance, grading and idempotency are all working on real imagery. Tier-2 has now run live (backend `claude-cli`), and its accuracy is a measured number rather than an open question: 14/18 exact (77.8%) and 15/18 within edit distance 1 (83.3%) on the hand-verified anchor household — a real measurement, honestly small (n=18 cells, one household). What remains unmeasured is not whether Tier-2 can read these crops but its *large-sample* error rate: grading the whole ED against the FamilySearch index (§7.5 records why this run fell back to the hand-verified household) needs an operator with index access, not more code. That grading pass, plus the reply-format and column-selection levers §7.4 already prices, is the immediate next step.

<!-- END pipeline-report -->
