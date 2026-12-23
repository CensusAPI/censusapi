# Cloudflare setup (R2 + Workers)

How censusapi is hosted, what is already in the repo, and the exact
credential-gated steps a human operator must run.

Design context: DESIGN.md §4 "Hosting" — transcribed Parquet lives in **R2**
(zero egress, so bulk distribution is free), the public site and API run on
**Workers**, API usage counters live in **Workers KV**, and account/API-key
records live in **D1**. Cloudflare has folded Pages into Workers, so there is a
single Workers project for everything.

The API surface those bindings serve — key issuance, the daily quota, and the
Stripe upgrade path — is designed in
[`docs/api-billing.md`](api-billing.md). This document is only about hosting and
the credential-gated steps.

## Split of responsibilities

Everything in the repo today was built and validated **without a Cloudflare
account** — no `wrangler login`, no API token. Anything that talks to
Cloudflare's API is an operator step and is listed under
[Operator checklist](#operator-checklist).

| In the repo (no credentials needed) | Operator (credential-gated) |
| --- | --- |
| `wrangler.jsonc` — project + R2/KV/D1 bindings and vars | Cloudflare account, R2 subscription |
| `workers/api/src/` — the Worker: keys, metering, billing | `wrangler login` |
| `workers/api/migrations/` — the D1 schema | `wrangler r2 bucket create census-data` |
| `scripts/upload_r2.py --dry-run` — offline upload plan | `wrangler kv namespace create API_METERING` (+ paste the id) |
| `npm test` — offline Python + Worker unit tests | `wrangler d1 create censusapi` (+ paste the id, apply migrations) |
| `npm run workers:typecheck` — offline strict typecheck | Stripe account, Price object, webhook secret |
| `site/` — the website; `npm run site:build` produces `site/dist` | `npm run cf:deploy`, real (non-dry-run) uploads |
| `npm run cf:validate` — offline config validation | Custom domain (`censusapi.org`) attachment |

## What is declared today

`wrangler.jsonc`:

| Field | Value | Notes |
| --- | --- | --- |
| `name` | `censusapi` | Worker name (it also names the `*.workers.dev` subdomain, which `workers_dev` below disables) |
| `main` | `workers/api/src/index.ts` | `/healthz` + `/v1/*` (keys, usage, metering, billing); everything else → `env.ASSETS.fetch()` (SPA shell) |
| `compatibility_date` | `2026-07-29` | Bump deliberately, never casually |
| `routes` | `censusapi.org`, `www.censusapi.org` (both `custom_domain: true`) | Cloudflare manages the DNS records + certs for these automatically |
| `workers_dev` | `false` | Turns **off** the `*.workers.dev` subdomain, so production is served only by the custom domains above. Defaults to `true` when absent. **Applies on the next real deploy** — see [Disabling the workers.dev subdomain](#disabling-the-workersdev-subdomain) |
| `r2_buckets[0]` | binding `CENSUS_DATA` → bucket `census-data` | Bulk Parquet + manifests |
| `kv_namespaces[0]` | binding `API_METERING` → id `3fd073aa768847098021d71c3ba27c4f` | Per-key daily usage counters. Real id for this deployment — a public resource identifier, not a secret. Source of truth: the `kv_namespaces[0].id` field in `wrangler.jsonc` |
| `d1_databases[0]` | binding `CENSUS_DB` → `censusapi`, id `d3bb51ec-f574-4d4b-a116-5ad4f0e5a52c`, `migrations_dir: workers/api/migrations` | Accounts + API key hashes. Real id for this deployment. Source of truth: the `d1_databases[0].database_id` field in `wrangler.jsonc` |
| `vars.BILLING_ENABLED` | `"false"` | Gates every Stripe code path. Only the exact string `"true"` enables it |
| `assets` | `directory: ./site/dist`, binding `ASSETS`, `not_found_handling: single-page-application` | The website (`site/`) — **the directory must exist before validating or deploying** |

Declaring a *binding* does not require the resource to exist — that is why the
R2/KV/D1 config validates offline. A **real deploy** fails until the bucket
exists and the KV/D1 ids are real. The `assets` block is the one exception to
"declaring is free": `assets.directory` is read from local disk, so `site/dist`
must have been built first.

Secrets are **not** in `wrangler.jsonc` and never in git. The Stripe values
(`STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET`, `STRIPE_PRICE_ID`) go in
`wrangler secret put` for a deployment, or `.dev.vars` (gitignored) locally.
Everything works without them as long as `BILLING_ENABLED` stays off.

Validate the config at any time, with no credentials:

```bash
npm install                # installs wrangler + typescript devDependencies
npm run site:build         # npm --prefix site ci (only if needed) && build -> site/dist
npm run cf:validate        # wrangler deploy --dry-run --outdir=dist
npm run workers:typecheck  # wrangler types (regenerates binding types) + tsc --noEmit
npm test                   # Python script tests + Worker unit tests
```

Expected `cf:validate` output reports the files read from the assets directory
and ends with the binding table (`env.API_METERING` KV Namespace, `env.CENSUS_DB`
D1 Database, `env.CENSUS_DATA` R2 Bucket, `env.ASSETS` Assets,
`env.BILLING_ENABLED` Environment Variable) plus `--dry-run: exiting now.`
Skipping `site:build` on a clean checkout makes `cf:validate` fail with a
missing-directory error — that is the expected failure mode, not a config bug.

`cf:validate` does **not** typecheck: `wrangler deploy --dry-run` bundles with
esbuild, which strips types without checking them, so a type error in the Worker
would sail straight through it. `npm run workers:typecheck` is what closes that
hole — it regenerates `worker-configuration.d.ts` from the bindings above
(gitignored, because it is 14k lines of generated runtime types that must always
match `wrangler.jsonc`) and then runs strict `tsc --noEmit`. `npm run check:all`
runs tests, typecheck, site build, and validation together.

## Serving the website

The site is a Vite + React SPA in `site/`, built to `site/dist` and served by the
same Worker as the API. See [`site/README.md`](../site/README.md) for the
frontend workflow.

Request order on Cloudflare (with `run_worker_first` unset): **static assets are
matched first.** A request matching a file in `site/dist` is served straight from
the assets handler and never reaches the Worker; only paths with **no** matching
asset are passed to the Worker (`main`), whose response is then **final**.

The important corollary: `not_found_handling` belongs to the *assets* handler, so
it is **not** applied to whatever the Worker returns. For an unmatched path to
get the SPA shell, the Worker must hand the request back explicitly with
`env.ASSETS.fetch(request)` — which is exactly what
`workers/api/src/index.ts` does for everything it does not own. Consequences:

- `/healthz` and every `/v1/*` path are answered by `workers/api/src/index.ts`,
  never by the SPA. An unknown `/v1/*` path returns a **JSON** 404 rather than
  falling through, so an API client never receives the HTML shell.
- `/`, `/assets/*`, `/favicon.svg` and `/llms.txt` match real files and are
  served by the assets handler directly. `site/public/llms.txt` is copied
  verbatim to `site/dist/llms.txt` by Vite, so `/llms.txt` needs no routing.
- Client routes (`/data`, `/api`, `/account`, …) and unknown paths match no
  asset, so they reach the Worker, which returns `env.ASSETS.fetch(request)`;
  that applies
  `not_found_handling: "single-page-application"`, serving `index.html` so the
  client-side router renders the page — including its own 404 page. Note the
  shell is returned with **HTTP 200** even for unknown paths; that is inherent
  to SPA mode.
- If the Worker returned its own 404 instead of falling back, **every** client
  route would 404 on a direct hit, refresh, or bookmark — in-app navigation
  would still work (react-router never hits the network), which makes the bug
  easy to miss in a browser. Keep the final `env.ASSETS.fetch(request)`.
- Any Worker route added later **shadows** the same path on the site. The API
  lives under `/v1/*` precisely so it cannot collide with the site's `/api` docs
  page or the `/account` client route. New routes go *above* the fall-back call
  in the Worker; no `wrangler.jsonc` change needed.

Frontend iteration uses Vite's own dev server (`npm run site:dev`), but Vite has
its own SPA fallback, so it **cannot** verify the routing above. The integration
check is `wrangler dev`, which needs **no credentials** — local mode simulates KV
and does not validate namespace ids, so the `API_METERING` id in
`wrangler.jsonc` does not even have to be reachable:

```bash
npm run site:build                                    # assets.directory must exist
npx wrangler d1 migrations apply censusapi --local    # create the tables in local D1
npx wrangler dev --local --port 8799                  # Ctrl-C to stop

# In another shell — every path should resolve:
curl -si http://127.0.0.1:8799/healthz        | head -1   # 200, application/json
curl -si http://127.0.0.1:8799/               | head -1   # 200, text/html
curl -si http://127.0.0.1:8799/data           | head -1   # 200, text/html (SPA shell)
curl -si http://127.0.0.1:8799/api            | head -1   # 200, text/html (SPA shell)
curl -si http://127.0.0.1:8799/account        | head -1   # 200, text/html (SPA shell)
curl -si http://127.0.0.1:8799/llms.txt       | head -1   # 200, text/plain
curl -si http://127.0.0.1:8799/does-not-exist | head -1   # 200, text/html (app 404 page)
curl -si http://127.0.0.1:8799/v1/search      | head -1   # 404, application/json (no such route)
```

The API needs the local D1 tables, hence the migration step. Once they exist the
whole keyed path works offline against local KV + D1:

```bash
# Issue a key (returned once), then use it.
KEY=$(curl -s -X POST http://127.0.0.1:8799/v1/keys \
       -H 'content-type: application/json' \
       -d '{"email":"you@example.com"}' | python3 -c 'import json,sys;print(json.load(sys.stdin)["key"])')

curl -si -H "Authorization: Bearer $KEY" http://127.0.0.1:8799/v1/ping | head -8   # 200 + X-RateLimit-*
curl -s  -H "Authorization: Bearer $KEY" http://127.0.0.1:8799/v1/usage           # used: 1
curl -si http://127.0.0.1:8799/v1/ping | head -1                                  # 401 (no key)
curl -si -X POST -H "Authorization: Bearer $KEY" \
     http://127.0.0.1:8799/v1/billing/checkout | head -1                          # 503 (billing off)
```

Local KV and D1 state lives under `.wrangler/` (gitignored), so deleting that
directory resets both counters and accounts. To exercise the billing flag
locally, put `BILLING_ENABLED = "true"` in `.dev.vars` and restart — the routes
then answer `503 billing_unconfigured` until the Stripe secrets are also present,
which is the intended distinction.

`cf:validate` only proves the config parses and the assets directory is readable
— it never proves a given path resolves. Use `wrangler dev` for that.

## Disabling the workers.dev subdomain

`wrangler.jsonc` sets `"workers_dev": false`. Cloudflare defaults that key to
`true` when it is absent, so before this the Worker answered on **both**
`censusapi.<subdomain>.workers.dev` and the `censusapi.org` custom domains —
the same content on two public URLs, with the workers.dev one leaking into
early smoke tests. The `routes` entries (`custom_domain: true`) are independent
of this flag, so turning the subdomain off does not touch `censusapi.org` or
`www.censusapi.org`.

**The config change alone does not change production.** Two things follow from
the split of responsibilities above:

- `npm run cf:validate` (`wrangler deploy --dry-run`) is offline. It proves the
  config is well-formed with `workers_dev: false` present; it cannot and does
  not prove the live workers.dev URL is gone.
- The flag is applied by a **real deploy**, which needs Cloudflare credentials.
  Until an operator runs `npm run cf:deploy`, the `*.workers.dev` URL keeps
  serving traffic exactly as before.

Operator follow-up, after the config change is merged:

```bash
npm run site:build                                    # assets.directory must exist
npm run cf:validate                                   # still offline
npm run cf:deploy                                     # applies workers_dev: false

# Verify — the workers.dev URL must stop serving the site/API...
curl -si https://censusapi.<your-subdomain>.workers.dev/healthz | head -1   # not 200
# ...while the custom domains are unaffected:
curl -si https://censusapi.org/healthz  | head -1                          # 200
curl -si https://www.censusapi.org/     | head -1                          # 200
```

`wrangler deploy` prints the routes it attached; with the flag off it no longer
lists a `workers.dev` URL. Re-enabling is symmetric: set `"workers_dev": true`
(or delete the key) and redeploy. Use `censusapi.org` — never a workers.dev
URL — in docs, smoke tests, and anything else public.

## Operator checklist

Run these once, in order. Steps 1–2 are one-time per machine.

- [ ] **1. Cloudflare account.** Create/log into a Cloudflare account and enable
      **R2** in the dashboard (R2 requires adding a payment method even while
      usage sits in the free tier: 10 GB-month storage, zero egress).
      Note the **Account ID** from the dashboard sidebar.

- [ ] **2. Authenticate wrangler.**

      ```bash
      npx wrangler login          # opens a browser; grants this machine an OAuth session
      npx wrangler whoami         # verify: prints the account + email
      ```

      Headless/CI alternative: create a scoped **API token** (Workers Scripts:Edit,
      Workers KV Storage:Edit, Workers R2 Storage:Edit) and export
      `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` instead of logging in.
      Never commit either value — `.env` and `.dev.vars` are gitignored.

- [ ] **3. Create the R2 bucket.**

      ```bash
      npx wrangler r2 bucket create census-data
      npx wrangler r2 bucket list          # verify census-data appears
      ```

      The bucket name must stay `census-data` to match `wrangler.jsonc`.

- [ ] **4. Create the KV namespace and patch its id into `wrangler.jsonc`.**

      ```bash
      npx wrangler kv namespace create API_METERING
      ```

      This prints something like:

      ```
      { "binding": "API_METERING", "id": "a1b2c3d4e5f60718293a4b5c6d7e8f90" }
      ```

      Set the `id` field of `kv_namespaces[0]` in `wrangler.jsonc` to that `id`
      and commit the change. The id is **not** a secret — it is a public
      resource identifier, safe in git.

      Optionally create a preview namespace for `wrangler dev`
      (`npx wrangler kv namespace create API_METERING --preview`) and add the
      returned id as `"preview_id"` on the same binding.

- [ ] **5. Create the D1 database, patch its id, and apply the schema.**

      ```bash
      npx wrangler d1 create censusapi
      ```

      This prints a `database_id`. Set the `database_id` field of
      `d1_databases[0]` in `wrangler.jsonc` to it and commit — like the KV id,
      it is a public resource identifier, not a secret.
      Then create the tables:

      ```bash
      npx wrangler d1 migrations apply censusapi --remote
      npx wrangler d1 execute censusapi --remote --command "SELECT name FROM sqlite_master WHERE type='table'"
      ```

      Expect `accounts` and `api_keys`. Schema and rationale:
      `workers/api/migrations/0001_init.sql` and
      [`docs/api-billing.md`](api-billing.md). Without this step the API answers
      500 on every keyed route while the site keeps working — the bindings
      validate, but the tables do not exist.

- [ ] **6. Build the site, re-validate, then deploy.**

      ```bash
      npm run site:build      # required: assets.directory (site/dist) must exist
      npm run cf:validate     # still offline; should pass with the real KV/D1 ids
      npm run cf:deploy       # first real deploy — Worker + website assets
      curl https://censusapi.org/healthz    # Worker route
      curl https://censusapi.org/llms.txt   # static asset

      # The keyed path, end to end (this writes a real row in D1):
      curl -X POST https://censusapi.org/v1/keys \
        -H 'content-type: application/json' -d '{"email":"you@example.com"}'
      curl -H "Authorization: Bearer <the key>" \
        https://censusapi.org/v1/usage
      ```

      These use the custom domain because `workers_dev` is `false` (step 9) —
      on a deploy made before the custom domains existed, substitute
      `https://censusapi.<your-subdomain>.workers.dev`.

- [ ] **7. Upload the Phase-0 release** once #4/#8 produce graded Parquet +
      a manifest (see [Uploading data](#uploading-data-to-r2)):

      ```bash
      python3 scripts/upload_r2.py --dry-run --manifest releases/phase0/manifest.json
      python3 scripts/upload_r2.py           --manifest releases/phase0/manifest.json
      ```

      Always run `--dry-run` first — it validates checksums and prints the exact
      `wrangler` commands it will run.

- [ ] **8. (Later) Custom domain.** Add `censusapi.org` to Cloudflare, then
      attach it to the Worker as a custom domain — either in the dashboard or via
      a `routes` entry in `wrangler.jsonc`. Not required for `*.workers.dev`.

- [ ] **9. Redeploy to disable the `*.workers.dev` subdomain.**
      `wrangler.jsonc` already declares `"workers_dev": false`, but the flag is
      only applied by a real deploy:

      ```bash
      npm run site:build
      npm run cf:deploy
      curl -si https://censusapi.<your-subdomain>.workers.dev/healthz | head -1  # not 200
      curl -si https://censusapi.org/healthz | head -1                          # 200
      ```

      Skipping this leaves the site and API answering on the workers.dev URL in
      parallel with `censusapi.org`. Background:
      [Disabling the workers.dev subdomain](#disabling-the-workersdev-subdomain).

- [ ] **10. (Later, operator-only) Turn on Stripe billing.** Everything about
      billing is written, unit-tested against a mocked Stripe, and shipped
      **disabled**; this step is the only way to verify the real test-mode flow,
      and it cannot be done from the repository because it needs a Stripe
      account. Design: [`docs/api-billing.md`](api-billing.md#billing-stripe-behind-a-flag).

      1. Create the Stripe account. Stay in **test mode** for all of the below.
      2. Create a Product and a recurring **Price** for the paid tier. Note the
         `price_…` id.
      3. Create a webhook endpoint pointing at
         `https://<your-domain>/v1/billing/webhook`, subscribed to
         `checkout.session.completed`, `customer.subscription.updated`, and
         `customer.subscription.deleted`. Note the signing secret (`whsec_…`).
      4. Load the credentials as **secrets** — never vars, never git:

         ```bash
         npx wrangler secret put STRIPE_SECRET_KEY      # sk_test_… while testing
         npx wrangler secret put STRIPE_PRICE_ID        # price_…
         npx wrangler secret put STRIPE_WEBHOOK_SECRET  # whsec_…
         ```

      5. Flip the flag: set `"BILLING_ENABLED": "true"` in `wrangler.jsonc`
         `vars` and `npm run cf:deploy`. Confirm
         `curl https://<your-domain>/healthz` reports
         `"billing_enabled": true`.
      6. Exercise the flow with a test card (`4242 4242 4242 4242`): from
         `/account`, click Upgrade, complete Checkout, then confirm
         `GET /v1/usage` reports `"tier": "paid"` and that the account row in D1
         has the `stripe_customer_id` / `stripe_subscription_id` filled in.
         Cancel the subscription in the Stripe dashboard and confirm the tier
         drops back to `free`.
      7. Replay a webhook from the Stripe dashboard to confirm the signature
         check accepts genuine deliveries, and send a hand-edited body to
         confirm it returns 400.

      Until this step is done, `POST /v1/billing/checkout` returns
      `503 billing_disabled` and no card can be charged — which is the intended
      shipped state, not a bug.

## Uploading data to R2

`scripts/upload_r2.py` shells out to `wrangler r2 object put … --remote`. That is
deliberate: it reuses the same `wrangler login` session as everything else
instead of introducing a **second** credential type (an R2 S3-API access
key/secret pair, which `boto3` would require). One auth mechanism, one thing to
rotate. If programmatic multipart control is ever needed, revisit — and document
the extra credential here at that time.

**Size ceiling: ~315 MB per object.** `wrangler r2 object put` performs a single
HTTP PUT, and Cloudflare/wrangler cap that path at roughly 315 MB — it has no
multipart mode. That is irrelevant for Phase 0 (artifacts are megabytes), but a
real decade release budgeted at 20–60 GB can easily produce a single Parquet file
above the cap. So `upload_r2.py` enforces the ceiling as a **pre-flight check**
during planning: if any planned object — a manifest entry *or* a `--file` extra —
is larger than `WRANGLER_SINGLE_PUT_CEILING_BYTES` (315 × 1024 × 1024 bytes), the
script fails with exit code 1 and uploads nothing, rather than dying partway
through with earlier objects already live in the bucket. The comparison is
strictly greater-than, so an object exactly at the constant is allowed through;
the 315 MB figure is itself a conservative approximation of Cloudflare's limit.

For objects above the ceiling, do not reach for this script. Use R2's
S3-compatible **multipart** API instead — `boto3` with an R2 S3-API access
key/secret pair, or [`rclone`](https://rclone.org/s3/#cloudflare-r2) pointed at
the R2 endpoint. Both require provisioning that second credential type this
script deliberately avoids; if a decade release makes that routine, document the
credential and its rotation here at that time. The other option is to shard the
release into per-object chunks that each fit under the ceiling (e.g. partitioned
Parquet), which keeps the single-credential `wrangler` path viable.

### Manifest format (version 1)

```json
{
  "manifest_version": 1,
  "dataset": "census-1940",
  "release": "phase0-ed-1940-001",
  "files": [
    {
      "path": "rows.parquet",
      "sha256": "b1946ac92492d2347c6235b4d2611184…",
      "bytes": 1048576
    },
    { "path": "accuracy.csv" }
  ]
}
```

- `path` is relative to the manifest's own directory (override with `--base-dir`).
- `sha256` / `bytes` are optional but **verified when present** — a mismatch
  aborts before anything is uploaded.
- Object keys default to `<dataset>/<release>/<path>`; override per-file with
  `key`, or globally with `--prefix`.
- The manifest itself is uploaded **last**, so readers never see a manifest
  pointing at objects that are not there yet. Use `--skip-manifest` to suppress.

### Common invocations

```bash
# Offline: validate + print the plan and the exact wrangler commands
python3 scripts/upload_r2.py --dry-run --manifest releases/phase0/manifest.json

# Real upload (needs wrangler login)
python3 scripts/upload_r2.py --manifest releases/phase0/manifest.json

# Staging bucket / custom key prefix, plus an extra file not in the manifest
python3 scripts/upload_r2.py --manifest releases/phase0/manifest.json \
  --bucket census-data-staging --prefix staging/run-1 --file notes.md

# Verify afterwards
npx wrangler r2 object get census-data/census-1940/phase0-ed-1940-001/manifest.json --remote --file -
```

Exit codes: `0` success · `1` manifest/plan error (nothing uploaded) ·
`2` an upload failed (the failing object is named on stderr; re-running is safe,
`put` is idempotent for the same key).

Run the tests (offline, no credentials):

```bash
npm test               # Python script tests + Worker unit tests
npm run test:python    # == python3 -m unittest discover -s scripts -p 'test_*.py'
npm run test:workers   # == node --test 'workers/api/src/**/*.test.ts'
```

The Worker tests run on Node's native TypeScript support, so they need no
test-runner dependency, and they use in-memory KV/D1 fakes plus a mocked Stripe —
no network and no `workerd`. What they cannot prove is that the *real* bindings
behave the same; that is what `wrangler dev --local` above is for.

## How downstream issues extend this project

This config is a **foundation**, not the final shape. Expect it to grow:

- **#10 (site scaffold)** — **done**: the `assets` block is live and serves
  `site/dist` (the Vite + React build) from the same Worker. See
  [Serving the website](#serving-the-website). The one new obligation it creates:
  `site/dist` must be built before `cf:validate` or `cf:deploy`.
- **#11 (API keys / metering / billing)** — **done in the repo**: the Worker now
  serves `/v1/*`, reads the `API_METERING` KV binding for per-key daily counters,
  and added the `CENSUS_DB` D1 binding for account/key records plus the
  `BILLING_ENABLED` var. Design: [`docs/api-billing.md`](api-billing.md). New
  obligations it creates: the D1 id must be patched and its migration applied
  (checklist step 5), and turning Stripe on is a separate operator-only step
  (step 10).

When adding bindings, keep the pattern used here: declare them in
`wrangler.jsonc`, keep every resource name/id in git (they are not secrets),
keep real secrets in `wrangler secret put` / `.dev.vars`, and make sure
`npm run cf:validate` still passes without credentials.

## Cost expectations

DESIGN.md §4/§7: steady state $10–50/mo. R2 storage is $0.015/GB-month with
**zero egress**, so a 20–60 GB decade is roughly $0.30–0.90/mo of storage plus
Workers/KV request costs — the project must survive years of $0 revenue, so
prefer free-tier-shaped designs (bulk Parquet downloads over per-row API calls).

Metering adds a small, bounded cost per API request: one KV read plus (when
allowed) one KV write, and one D1 read for the key lookup. Refused requests are
cheaper still — a 401 does no KV work at all, and a 429 does one read and no
write. The free-tier quota exists mostly to keep this number predictable.
