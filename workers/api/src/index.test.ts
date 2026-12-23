/**
 * Routing tests — the layer where a mistake breaks the *website* rather than the
 * API. The critical invariant, asserted several ways below: Cloudflare hands the
 * Worker only paths that matched no static asset, and the Worker's response is
 * final, so any path this Worker does not own MUST be returned via
 * `env.ASSETS.fetch()`. `ASSETS_FALLBACK_MARKER` is how a test can see that
 * happen (docs/cloudflare.md "Serving the website").
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { TIER_DAILY_QUOTA } from "./env.ts";
import { route } from "./index.ts";
import { hashApiKey } from "./keys.ts";
import { usageKey } from "./metering.ts";
import { memoryStore } from "./store.ts";
import { ASSETS_FALLBACK_MARKER, fakeEnv, fakeKv } from "./testing/fakes.ts";

const NOW = new Date("2026-08-01T12:00:00.000Z");

function deps(overrides: Partial<Parameters<typeof route>[1]> = {}) {
  return {
    env: fakeEnv(),
    store: memoryStore(),
    kv: fakeKv().binding,
    now: NOW,
    ...overrides,
  };
}

function get(path: string, headers: Record<string, string> = {}): Request {
  return new Request(`https://censusapi.org${path}`, { headers });
}

test("/healthz is answered by the Worker, never by the SPA", async () => {
  const response = await route(get("/healthz"), deps());
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /application\/json/);
  assert.deepEqual(await response.json(), {
    status: "ok",
    service: "censusapi",
    phase: "0",
    billing_enabled: false,
  });
});

test("unowned paths fall through to the static-assets handler", async () => {
  // These are the SPA's client routes plus an unknown path: all of them must
  // reach env.ASSETS.fetch(), or every direct hit/refresh/bookmark 404s.
  for (const path of ["/", "/data", "/api", "/account", "/llms.txt", "/does-not-exist"]) {
    const response = await route(get(path), deps());
    assert.equal(response.status, 200, path);
    assert.equal(await response.text(), ASSETS_FALLBACK_MARKER, path);
  }
});

test("an unknown /v1 path gets JSON, not the HTML shell", async () => {
  for (const path of ["/v1", "/v1/", "/v1/search", "/v1/keys/extra"]) {
    const response = await route(get(path), deps());
    assert.equal(response.status, 404, path);
    assert.match(response.headers.get("content-type") ?? "", /application\/json/, path);
    const body = (await response.json()) as { error: { code: string } };
    assert.equal(body.error.code, "not_found");
  }
});

test("wrong methods answer 405 with Allow", async () => {
  const cases: Array<[string, string, string]> = [
    ["/healthz", "POST", "GET, HEAD"],
    ["/v1/keys", "GET", "POST"],
    ["/v1/usage", "POST", "GET"],
    ["/v1/ping", "DELETE", "GET"],
    ["/v1/billing/checkout", "GET", "POST"],
    ["/v1/billing/webhook", "GET", "POST"],
  ];
  for (const [path, method, allow] of cases) {
    const response = await route(
      new Request(`https://censusapi.org${path}`, { method }),
      deps(),
    );
    assert.equal(response.status, 405, `${method} ${path}`);
    assert.equal(response.headers.get("allow"), allow, `${method} ${path}`);
  }
});

test("the full lifecycle: issue a key, spend quota, read usage", async () => {
  const kv = fakeKv();
  const shared = deps({ kv: kv.binding, store: memoryStore() });

  const issued = await route(
    new Request("https://censusapi.org/v1/keys", {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.1" },
      body: JSON.stringify({ email: "ada@example.com" }),
    }),
    shared,
  );
  assert.equal(issued.status, 201);
  const { key } = (await issued.json()) as { key: string };
  assert.match(key, /^csk_live_/);

  const auth = { authorization: `Bearer ${key}` };

  // Usage before spending anything: zero, and reading it costs nothing.
  const before = await route(get("/v1/usage", auth), shared);
  assert.equal(before.status, 200);
  const beforeBody = (await before.json()) as Record<string, unknown>;
  assert.equal(beforeBody.used, 0);
  assert.equal(beforeBody.limit, TIER_DAILY_QUOTA.free);
  assert.equal(beforeBody.tier, "free");
  assert.equal(beforeBody.email, "ada@example.com");
  assert.equal(beforeBody.billing_enabled, false);
  assert.deepEqual(beforeBody.tier_quotas, TIER_DAILY_QUOTA);
  assert.equal(
    beforeBody.key,
    undefined,
    "the raw key must never be echoed back by a later request",
  );

  // A metered call.
  const ping = await route(get("/v1/ping", auth), shared);
  assert.equal(ping.status, 200);
  assert.equal(ping.headers.get("x-ratelimit-remaining"), String(TIER_DAILY_QUOTA.free - 1));
  assert.equal(((await ping.json()) as { pong: boolean }).pong, true);

  const after = await route(get("/v1/usage", auth), shared);
  assert.equal(((await after.json()) as { used: number }).used, 1);
  assert.equal(kv.store.get(usageKey(await hashApiKey(key), "2026-08-01")), "1");
});

test("/v1/usage and /v1/ping both require a key", async () => {
  for (const path of ["/v1/usage", "/v1/ping"]) {
    const response = await route(get(path), deps());
    assert.equal(response.status, 401, path);
    assert.equal(response.headers.get("www-authenticate"), 'Bearer realm="censusapi"');
  }
});

test("an exhausted key gets 429 from the metered route but can still read usage", async () => {
  const store = memoryStore();
  const kv = fakeKv();
  const shared = deps({ store, kv: kv.binding });

  const issued = await route(
    new Request("https://censusapi.org/v1/keys", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "ada@example.com" }),
    }),
    shared,
  );
  const { key } = (await issued.json()) as { key: string };
  kv.seed(usageKey(await hashApiKey(key), "2026-08-01"), String(TIER_DAILY_QUOTA.free));

  const auth = { authorization: `Bearer ${key}` };
  const ping = await route(get("/v1/ping", auth), shared);
  assert.equal(ping.status, 429);
  assert.equal(ping.headers.get("retry-after"), String(12 * 3600));

  const usage = await route(get("/v1/usage", auth), shared);
  assert.equal(usage.status, 200, "you must always be able to see why you are blocked");
  const body = (await usage.json()) as { remaining: number; resets_at: string };
  assert.equal(body.remaining, 0);
  assert.equal(body.resets_at, "2026-08-02T00:00:00.000Z");
});

test("billing routes are reachable but disabled by default", async () => {
  const store = memoryStore();
  const shared = deps({ store });

  const issued = await route(
    new Request("https://censusapi.org/v1/keys", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "ada@example.com" }),
    }),
    shared,
  );
  const { key } = (await issued.json()) as { key: string };

  const checkout = await route(
    new Request("https://censusapi.org/v1/billing/checkout", {
      method: "POST",
      headers: { authorization: `Bearer ${key}` },
    }),
    shared,
  );
  assert.equal(checkout.status, 503);
  const body = (await checkout.json()) as { error: { code: string } };
  assert.equal(body.error.code, "billing_disabled");

  // …and it is authenticated first, so an anonymous caller gets 401 not 503.
  const anonymous = await route(
    new Request("https://censusapi.org/v1/billing/checkout", { method: "POST" }),
    shared,
  );
  assert.equal(anonymous.status, 401);
});

test("every /v1 response is marked no-store", async () => {
  const response = await route(get("/v1/nope"), deps());
  assert.equal(response.headers.get("cache-control"), "no-store");
});
