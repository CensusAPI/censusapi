# API keys, usage metering, and billing

Design and current behaviour of the censusapi API surface: how a key is issued,
where keys and counters live, how the daily quota is enforced, how a paid
upgrade will work, and what abuse this design does and does not stop.

Product context: DESIGN.md §8 — **sell the service, never the data.** Bulk
releases are CC0 and unmetered forever; the metered thing is the *hosted*
convenience. That is the frame for every decision below, and it is why a
quota-exceeded response points the caller at the bulk download instead of only
at a payment page.

Implementation: `workers/api/src/` (`keys.ts`, `auth.ts`, `metering.ts`,
`billing.ts`, `store.ts`), schema in `workers/api/migrations/0001_init.sql`,
bindings in [`wrangler.jsonc`](../wrangler.jsonc). Operator steps —
provisioning KV/D1 and turning billing on — are in
[`docs/cloudflare.md`](cloudflare.md).

## Status

| Piece | State |
| --- | --- |
| Key issuance (`POST /v1/keys`) | Implemented |
| Per-key daily quota enforcement | Implemented |
| Usage reporting (`GET /v1/usage`) | Implemented |
| Metered example endpoint (`GET /v1/ping`) | Implemented |
| Stripe Checkout + webhook | Implemented, **disabled** (`BILLING_ENABLED=false`) |
| Search endpoints | Do not exist — there are no transcriptions yet (DESIGN.md §6) |
| Real KV / D1 resources, live Stripe account | Operator steps, not done |

Nothing here is deployed yet: the first real deploy is an operator step. When
the site is live, the endpoints below are live with it, because the same Worker
serves both.

## Endpoints

| Route | Key required | Metered | Notes |
| --- | --- | --- | --- |
| `GET /healthz` | no | no | Liveness; also reports whether billing is enabled |
| `POST /v1/keys` | no | no | Issue a key. Per-IP daily cap applies |
| `GET /v1/usage` | yes | **no** | Today's usage. Checking must not spend quota |
| `GET /v1/ping` | yes | **yes** | Costs one request; exists to exercise metering |
| `POST /v1/billing/checkout` | yes | no | 503 while `BILLING_ENABLED` is off |
| `POST /v1/billing/webhook` | Stripe signature | no | 503 while `BILLING_ENABLED` is off |
| any other `/v1/*` | — | — | JSON 404 (never the HTML shell) |
| everything else | — | — | Falls through to the website |

There is deliberately **no** `/v1/search`. Inventing an endpoint that returns
nothing would be exactly the overclaiming this project refuses to do
(`site/src/lib/site.ts` header comment). `GET /v1/ping` exists so the metered
path is real, callable, and observable today; when search lands it goes through
the same `withMetering()` wrapper and inherits the quota by construction rather
than by remembering to add a check.

Every error uses one envelope, so an agent can branch on a stable code:

```json
{ "error": { "code": "quota_exceeded", "message": "…", "retry_after_seconds": 43200 } }
```

Codes in use: `invalid_body`, `invalid_json`, `invalid_email`,
`issuance_rate_limited`, `key_limit_reached`, `missing_key`, `invalid_key`,
`key_revoked`, `quota_exceeded`, `method_not_allowed`, `not_found`,
`billing_disabled`, `billing_unconfigured`, `already_paid`, `stripe_error`,
plus the webhook signature codes `missing_signature`, `malformed_signature`,
`timestamp_out_of_tolerance`, `signature_mismatch`.

## Key issuance flow

```
POST /v1/keys  { "email": "you@example.com" }
     │
     ├─ validate + normalise the email (lowercased, trimmed)
     ├─ per-IP daily issuance cap  ──── over? ──▶ 429 issuance_rate_limited
     ├─ find-or-create the account (D1, email UNIQUE)
     ├─ account already at 3 active keys? ──────▶ 409 key_limit_reached
     ├─ generate  csk_live_<43 chars base64url>   (32 CSPRNG bytes)
     ├─ store SHA-256(key) + display prefix + account_id
     └─▶ 201  { key, key_prefix, email, tier, daily_quota, warning }
              ↑ the ONLY time the raw key exists on our side
```

### Why issuance is unverified (Phase 1)

Submitting an email returns a key immediately. There is no verification link.

This is a deliberate trade, not an omission. Sending mail means adopting a
**third credential type** — a transactional email provider — on top of
Cloudflare and Stripe, each of which is a thing to configure, pay for, rotate,
and have break at 2am. DESIGN.md §7 argues for keeping the always-on surface
minimal while the project survives on $0 of revenue. The email here is a
*contact string*, not a proven identity, which is the same trust level as a
GitHub PAT or an OpenAI API key at signup.

What that costs is cheap key minting, and that cost is bounded rather than
ignored — see [Abuse](#abuse-considerations). Adding verification later is
additive: the `accounts` table already has the column, and a verified flag plus a
"verified accounts get a higher quota" rule slots in without a migration of
meaning.

### Key format and handling

- `csk_live_` + 43 base64url characters (32 random bytes, `crypto.getRandomValues`).
- The prefix makes a leaked key greppable in logs, pastes, and repos — the same
  reason Stripe and GitHub prefix theirs — and leaves room for a future
  `csk_test_`.
- **The raw key is returned exactly once and never stored.** Only
  `SHA-256(key)` is persisted, plus a short display fragment
  (`csk_live_JNdlcd…`) so the account page can tell two keys apart. A dump of
  the database contains no usable credential. This is a **security
  requirement**, not an implementation detail: no function in `store.ts` accepts
  a raw key, so there is no code path that could start storing one by accident.
- Lose the key and you issue another. There is no recovery, because recovery
  would require having kept it.

## Storage

Two stores, split on a single question: *does a stale read cost money or
correctness?*

| Data | Store | Binding | Why |
| --- | --- | --- | --- |
| Accounts, API key hashes, tier, Stripe ids | **D1** (SQLite) | `CENSUS_DB` | Strong consistency + relational lookups |
| Per-key, per-day request counters | **KV** | `API_METERING` | Hot-path writes, natural TTL reset |

### Why keys are in D1 and not KV

"Is this key valid, and what tier is it?" must be **read-your-writes**
consistent. KV is eventually consistent, with a propagation window measured in
seconds to a minute. In that window:

- A revocation would keep working — a security hole, not an inconvenience.
- A just-completed paid upgrade would still be metered at the free limit — a
  support ticket for every single upgrade.

These records also change rarely (issuance, upgrade, revocation) and want
relational shape: one account, several keys, look up by hash / by email / by
Stripe customer id. That is a SQL table, and D1 costs nothing at this volume.

### Why counters are in KV, and what that costs

Counters are the opposite: one write per request, per key, with a reset that is
just a day boundary. KV's `expirationTtl` makes the reset *free* — the bucket
`usage:<key-hash>:<YYYY-MM-DD>` is written with a TTL that outlives the day it
describes, so it deletes itself. There is no cron job, no sweeper, and no
unbounded key growth.

**The accepted defect:** KV has no atomic increment. Two concurrent requests can
both read `n` and both write `n + 1`, losing an increment. A client hammering in
parallel can therefore overshoot its daily quota by roughly its concurrency —
tens of extra requests in a pathological case, not thousands.

That is fine, and choosing it is the point of writing this down. The quota is a
**cost-control and fairness** mechanism, not a payment meter: nobody is billed
per request, so a lost increment costs a fraction of a cent of Workers time. The
alternative — a Durable Object or a D1 row per request — puts a
strongly-consistent write on the hot path of *every* request to buy accuracy
nobody needs. If usage-based billing ever arrives, this decision must be
revisited, and this paragraph is the flag for that.

Two smaller decisions, both asserted in the tests:

- **Over-quota requests are not counted.** Once the limit is reached the counter
  stops moving, so hammering after a 429 cannot inflate your own number.
- **Failed authentication never touches the counter.** Someone guessing keys
  must not be able to burn a victim's quota.

### Schema

`workers/api/migrations/0001_init.sql`, applied with
`wrangler d1 migrations apply censusapi`:

```
accounts(id PK, email UNIQUE, tier CHECK(free|paid),
         stripe_customer_id, stripe_subscription_id,
         created_at, updated_at)
api_keys(key_hash PK, key_prefix, account_id FK→accounts,
         created_at, revoked_at)
```

- `tier` is a `CHECK` constraint so a mishandled webhook cannot invent a tier the
  quota table has no entry for. The read path *also* fails closed to `free` for
  an unrecognised value.
- Revocation is a tombstone (`revoked_at`), not a `DELETE`: the audit trail is
  worth more than the row, and a revoked key must keep resolving so the API can
  answer "revoked" rather than "unknown".

## Rate limiting

On every metered request (`workers/api/src/auth.ts`, `withMetering`):

1. Read the key from `Authorization: Bearer <key>`. Missing or malformed → `401`
   `missing_key` with `WWW-Authenticate: Bearer`.
2. SHA-256 the key, look it up in D1. Unknown → `401` `invalid_key`. Revoked →
   `401` `key_revoked` (a distinct code, so an operator whose key was cancelled
   is not sent hunting for a typo).
3. Read `usage:<key-hash>:<today UTC>` from KV. If `used >= limit` for the
   account's tier → `429` `quota_exceeded` with `Retry-After` (seconds to the
   next UTC midnight) and the `X-RateLimit-*` headers, **without** running the
   handler.
4. Otherwise write `used + 1` and run the handler. `X-RateLimit-Limit`,
   `-Remaining`, and `-Reset` are attached by the wrapper, not by the handler, so
   no route can return a metered response that omits or misreports them.

Buckets are **UTC** days. A local-time reset would make the documented limit
depend on where the caller sits, and "resets at midnight UTC" is checkable by
anyone.

### The numbers

| Tier | Requests per key per UTC day |
| --- | --- |
| `free` | **100** |
| `paid` | **25,000** |

Proposed, concrete, and deliberately not "TBD" — DESIGN.md §8 promises
*documented honest rate limits*, and a limit nobody can read is neither. They
live in one table (`TIER_DAILY_QUOTA` in `workers/api/src/env.ts`) that drives
the enforcement, the headers, and `GET /v1/usage` simultaneously, so the
published number cannot drift from the enforced one.

100/day is sized for hobbyist genealogy: chasing one family line through a
county is a heavy session and lands well inside it. It is a starting point for
review, not a promise; if it turns out to be wrong, changing the table changes
everything at once. Anyone who needs more than the free tier and does not want
to pay has a third option that is not a concession: **download the bulk data.**
It is CC0, complete, and unmetered.

## Billing (Stripe, behind a flag)

`BILLING_ENABLED` is a plain var in `wrangler.jsonc`, shipped as `"false"`. Only
the exact string `"true"` enables billing; anything else (including unset)
leaves both routes answering `503 billing_disabled` **before** any credential is
read. That is what lets this code ship, be reviewed, and be unit-tested while no
Stripe account exists.

The Stripe credentials are *secrets*, never vars: `STRIPE_SECRET_KEY`,
`STRIPE_WEBHOOK_SECRET`, `STRIPE_PRICE_ID`, set with `wrangler secret put` (or
`.dev.vars` locally, which is gitignored). Enabled-but-unconfigured is a
**distinct** `503 billing_unconfigured`, because "we haven't launched" and "the
operator half-finished the setup" need different reactions from whoever is
reading the logs.

### Upgrade flow

```
browser: /account "Upgrade"          Stripe                     Worker
   │                                                              │
   ├─ POST /v1/billing/checkout ────────────────────────────────▶  │ auth (not metered:
   │                                                              │ being rate-limited out
   │   ◀──────────── { checkout_url } ─────────────────────────    │ of paying is absurd)
   ├─ redirect ──▶ Stripe Checkout ──▶ pays
   │                                    │
   │                                    ├─ POST /v1/billing/webhook (HMAC-signed)
   │                                    │      checkout.session.completed
   │                                    │      → verify signature + replay window
   │                                    │      → client_reference_id = our account id
   │                                    │      → tier = paid, store customer/subscription
   │   ◀── redirect to /account?upgrade=success
```

- The session carries `client_reference_id` (and `metadata.account_id`) set by
  *us*, so mapping a payment back to an account never trusts client-supplied
  data.
- An `Idempotency-Key` is sent, so a double-click or a Worker retry cannot create
  two subscriptions.
- An existing `stripe_customer_id` is reused, so re-subscribing does not create
  a duplicate Stripe customer.

### Webhook handling

`checkout.session.completed` → `paid`. `customer.subscription.deleted` → `free`.
`customer.subscription.updated` → mapped by status: `active`/`trialing`/
`past_due` keep `paid`, anything else drops to `free`. `past_due` deliberately
keeps access: Stripe is still retrying the charge, and cutting off a paying
customer mid-dunning is worse than serving a few extra days.

Verification is the Stripe `v1` scheme: HMAC-SHA256 over `<timestamp>.<raw
body>` with the signing secret, compared in constant time, with a 300-second
replay window and support for multiple `v1` values during a secret rotation. The
**raw** body bytes are hashed before any parsing — re-serialising parsed JSON
changes bytes and is the most common way webhook verification ends up silently
wrong.

Response policy: a signature failure is `400`. Everything else that verifies is
`200`, including event types we ignore (`{ "received": true, "handled": false }`).
Stripe retries non-2xx for days and eventually disables the endpoint, so
answering "unknown event type" with an error would turn an event we chose to
ignore into an outage of the events we care about.

### No Stripe SDK

The Stripe Node SDK is a large dependency built around Node's HTTP stack, and
everything needed here is two form-encoded `POST`s and an HMAC check. A small
`fetch` client keeps the Worker bundle small, keeps `fetch` injectable (so the
tests drive the real request-construction code against a mock instead of the
network), and removes an npm supply-chain surface from the one module that
touches money. If subscription management grows past this, revisit.

## Abuse considerations

**Free-tier scraping via mass key minting.** The real risk of unverified
issuance: mint N keys, get 100·N requests. Mitigations in place:

- **5 keys per IP per UTC day** (`MAX_KEYS_PER_IP_PER_DAY`), a day-bucketed KV
  counter on `CF-Connecting-IP`.
- **3 active keys per account** (`MAX_ACTIVE_KEYS_PER_ACCOUNT`); the email is
  `UNIQUE`, so resubmitting the same address cannot sidestep it.

Both are speed bumps, not walls — a determined scraper has more IPs and more
email addresses. They are honest about that. The reason this is tolerable is
structural rather than technical: **there is nothing worth scraping that is not
already free.** The corpus is CC0 and downloadable in bulk with no key at all,
so the only thing a scraper gains by farming keys is *hosted convenience*, and
Cloudflare's own free-tier request budget absorbs a lot of that. If mass minting
ever does become a cost problem, the escalation ladder is, in order: email
verification (the column already exists), a proof-of-work or Turnstile challenge
on issuance, then per-IP request limits in front of the quota.

**Key sharing.** Nothing stops one key being pasted into a shared script; the
per-key quota is exactly what makes that self-limiting — sharers exhaust each
other. Deliberately not implemented: per-IP-per-key fingerprinting, which
punishes legitimate CI and NAT'd offices to deter something that costs us
nothing.

**Quota evasion via concurrency.** Documented above under
[Storage](#why-counters-are-in-kv-and-what-that-costs): a parallel burst can
overshoot by roughly its concurrency. Accepted.

**Credential leakage.** Keys are hashed at rest, the raw value is returned once,
the `csk_live_` prefix makes leaks greppable, and every `/v1` response is
`Cache-Control: no-store` so no shared cache retains a key or a usage figure.
The account page keeps the key in `localStorage` (it has to, to call the API from
a browser) and displays it masked with an explicit reveal — the same posture as
any dashboard that shows a token.

**Denial of wallet.** Unauthenticated surface is `POST /v1/keys` (IP-capped,
writes at most two small rows) and `/healthz`. Everything that could touch R2 or
do real work sits behind auth *and* the quota.

## Testing

`npm test` runs the Python script tests and the Worker tests. The Worker tests
(`workers/api/src/*.test.ts`) run on Node's native TypeScript support with no
test-runner dependency, against in-memory KV/D1 fakes and a mocked Stripe — no
network, no credentials, no `workerd`:

- **auth**: header parsing, the three distinct 401s, and the ordering
  invariants (401 never meters; over-quota never reaches the handler).
- **metering**: increment, TTL, per-key and per-day isolation, day-boundary
  reset, refusal at the limit, paid-tier ceiling, corrupt-value degradation.
- **keys**: format/entropy, SHA-256 known-answer, hash-only persistence,
  both caps, email normalisation.
- **billing**: the flag in every state, Checkout request construction (form
  encoding, auth header, idempotency key), signature verification (tampering,
  wrong secret, staleness, future timestamps, rotation), and every handled event
  type.
- **store**: the D1 adapter's SQL and bindings, asserted against a recording
  fake — the layer where a bug could hide while every higher-level test passes.
- **routing**: the fall-through invariant (`/`, `/data`, `/api`, `/account`,
  `/llms.txt`, unknown paths all reach `env.ASSETS.fetch`), JSON 404s under
  `/v1`, `405 + Allow`, and a full issue-key → spend → read-usage lifecycle.

`npm run workers:typecheck` regenerates the binding types from `wrangler.jsonc`
(`wrangler types`, no credentials) and runs `tsc --noEmit` in strict mode. This
exists because `wrangler deploy --dry-run` bundles with esbuild, which strips
types **without checking them** — so `cf:validate` alone would happily ship a
type error. Both are in `npm run check:all`.

Integration checking against real workerd/KV/D1 is
`npx wrangler dev --local` — see [`docs/cloudflare.md`](cloudflare.md#serving-the-website)
for the exact curl matrix, including applying the D1 migration locally.

## Open questions

- Are 100/day and 25,000/day the right numbers? They are proposals; the point of
  publishing them is to be argued with.
- What does the paid tier actually cost, and is it a subscription or credits?
  Currently a single subscription `Price`, chosen because it is the simplest
  thing Stripe Checkout does well.
- No key-revocation endpoint yet. The schema and the "active keys" count support
  it; the route is not written, and revocation is currently a manual D1 update.
- No CORS headers on `/v1/*`, so the API is same-origin only in browsers. The
  account page is served by the same Worker, so it works; a third-party
  browser client does not. Deliberate — it is additive, and worth doing when
  someone actually wants it.
