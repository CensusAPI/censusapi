# CensusAPI

An open, AI-transcribed index of historical US census records (1850–1950),
published as CC0 bulk data with a developer- and agent-friendly search API.

**Not affiliated with the U.S. Census Bureau.** The Bureau's api.census.gov
serves modern aggregate statistics; CensusAPI serves historical person-level
records from censuses already released under the 72-year rule.

## Why

Every name-searchable index of historical US censuses is proprietary
(Ancestry, FamilySearch) even though the underlying page images are public
domain and freely downloadable from the National Archives. No open name-index
dataset exists for any census decade. Meanwhile the entire genealogy data
industry blocks AI agents at the robots.txt level — the fastest-growing class
of genealogy user has no legitimate data source at all.

Modern vision models make transcription of fixed-layout census forms cheap
and measurably accurate. One person with an orchestration layer can now do
what previously took a corporation or a million volunteers.

## What

- **Open Census Dataset** — CC0 Parquet dumps, per decade, with per-cell
  confidence scores and full provenance (image, model, prompt version).
  Free forever, mirrored on R2 / archive.org / HuggingFace.
- **CensusAPI** — hosted search over the dataset. Free tier (N queries/day),
  paid tier for volume/batch/commercial. MCP server and agent-honest rate
  limits as first-class features.

## Status

Founding stage (2026-07). See [DESIGN.md](DESIGN.md) for the feasibility
analysis, architecture, and phasing. Current milestone: **Phase 0** — one
1940 enumeration district transcribed and graded against the human-made
index to establish error rate and cost per page.

Phase-0 progress: image acquisition and the Tier-1/Tier-2 transcription
pipeline ([`pipeline/`](pipeline/README.md), ED images → graded Parquet) are
done — see [docs/phase0.md](docs/phase0.md) for the NARA S3 bucket layout, the chosen
enumeration district (Livingston County, IL ED 53-51), how to reproduce the
download with `scripts/fetch_1940_ed.py`, and the auto-generated transcription
report. The first live (paid) Tier-2 runs — accuracy and cost per page across
vision models, plus a 13-engine OCR/VLM sweep — are recorded in
[docs/tier2-model-matrix.md](docs/tier2-model-matrix.md). The other half of the
cost question — running a fine-tuned open model on hardware we already own,
where electricity is negligible and wall-clock becomes the binding constraint —
is measured in
[docs/local-inference.md](docs/local-inference.md).

Research artifacts live alongside the code: [`eval/gpu/`](eval/gpu/README.md)
is the rented-GPU eval harness behind the matrix's open-model rows;
[`eval/local/`](eval/local/README.md) holds the Apple-silicon throughput run
and its metered power samples, plus the MPS-vs-CUDA backend parity check
([`parity/`](eval/local/parity/README.md)) and the mlx-vlm throughput and
output-equivalence comparison ([`mlx/`](eval/local/mlx/README.md));
[`eval/registration/`](eval/registration/README.md) measures how well the 1940
template actually fits NARA microfilm T627, frame by frame;
[`docs/experiments/`](docs/experiments/) holds raw run records (the Tier-2
config sweep and the olmOCR-2 LoRA fine-tunes);
[`docs/lessons-learned.md`](docs/lessons-learned.md) is the cross-cutting
index of operational lessons and the guards that enforce them;
[`papers/census-reader.11/`](papers/census-reader.11/) and
[`papers/census-pipeline.1/`](papers/census-pipeline.1/) hold the standalone
LaTeX sources of CensusAPI Technical Reports #1 and #2; and
[`packages/`](packages/) is npm/PyPI name-reservation placeholders.

Two things are left out of this repository. The CENSUS-HWR image snippets and
labels used in some experiments are not ours to redistribute, so those result
files keep the scores but not the words. Issue and PR numbers such as `#93` in
the docs and code refer to an earlier private tracker.

## Website

`site/` is the censusapi.org front end: Vite + React + TypeScript + Tailwind +
shadcn/ui, built to `site/dist` and served as static assets by the same Worker
that will host the API. It is a self-contained npm project — see
[site/README.md](site/README.md).

Cloudflare matches static assets **first**; only paths with no matching file
reach the Worker, which answers `/healthz` and `/v1/*` and hands everything else
back to the assets handler (`env.ASSETS.fetch(request)`) so client routes and
unknown paths get the SPA shell. Details in
[docs/cloudflare.md](docs/cloudflare.md).

```bash
npm run site:dev       # Vite dev server (frontend iteration)
npm run site:build     # build -> site/dist (always runs npm ci in site/ first)
npx wrangler dev --local   # Worker + assets together (no credentials needed)
```

## API

`workers/api/` is the Worker: API key issuance, per-key daily usage metering, and
a Stripe upgrade path that ships **disabled** until a Stripe account exists.
Keys are stored only as SHA-256 hashes; the free tier is 100 requests per key per
UTC day, enforced with `429` + `Retry-After` and `X-RateLimit-*` headers.

There is **no search endpoint** yet. One district is searchable on the site as an
unchecked preview, built by `scripts/export_preview.py`. Design, storage schema, quota algorithm, and abuse
analysis: [docs/api-billing.md](docs/api-billing.md).

```bash
curl -X POST https://censusapi.org/v1/keys \
  -H 'content-type: application/json' -d '{"email":"you@example.com"}'   # key, once
curl -H "Authorization: Bearer <key>" https://censusapi.org/v1/usage     # unmetered
curl -H "Authorization: Bearer <key>" https://censusapi.org/v1/ping      # costs 1
```

## Infrastructure

Hosting is Cloudflare-first: bulk Parquet in R2 (zero egress), site and API on
Workers, usage counters in Workers KV, accounts and API keys in D1. The wrangler
project lives at `wrangler.jsonc`; `scripts/upload_r2.py` publishes a release
manifest plus its data files to the `census-data` bucket. Setup steps that need a
Cloudflare account (or a Stripe one) are collected in
[docs/cloudflare.md](docs/cloudflare.md).

```bash
npm install                # pinned wrangler + typescript
npm run site:build         # build site/dist first — cf:validate reads it from disk
npm run cf:validate        # validate wrangler.jsonc offline (no credentials)
npm run workers:typecheck  # generate binding types + strict tsc (cf:validate does NOT typecheck)
npm test                   # python script tests + Worker unit tests
npm run check:all          # tests + typecheck + site build + audit gate + config validation
```

## License

Code: [Apache-2.0](LICENSE). Data and transcriptions published by this project:
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Source images are
public-domain works of the US National Archives.
