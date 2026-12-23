import { test } from "node:test";
import assert from "node:assert/strict";

import { authenticate, extractBearerToken, withMetering } from "./auth.ts";
import { TIER_DAILY_QUOTA } from "./env.ts";
import { hashApiKey, keyDisplayPrefix } from "./keys.ts";
import { usageKey } from "./metering.ts";
import type { Account, KeyRecord } from "./store.ts";
import { memoryStore } from "./store.ts";
import { fakeEnv, fakeKv } from "./testing/fakes.ts";

const NOW = new Date("2026-08-01T12:00:00.000Z");
const RAW_KEY = "csk_live_valid-key-for-tests";
const REVOKED_KEY = "csk_live_revoked-key-for-tests";

const ACCOUNT: Account = {
  id: "acct_1",
  email: "ada@example.com",
  tier: "free",
  stripeCustomerId: null,
  stripeSubscriptionId: null,
};

async function seededStore() {
  const keys: KeyRecord[] = [
    {
      keyHash: await hashApiKey(RAW_KEY),
      keyPrefix: keyDisplayPrefix(RAW_KEY),
      revoked: false,
      account: ACCOUNT,
    },
    {
      keyHash: await hashApiKey(REVOKED_KEY),
      keyPrefix: keyDisplayPrefix(REVOKED_KEY),
      revoked: true,
      account: ACCOUNT,
    },
  ];
  return memoryStore({ keys });
}

function request(headers: Record<string, string> = {}): Request {
  return new Request("https://censusapi.org/v1/ping", { headers });
}

async function errorOf(response: Response): Promise<Record<string, unknown>> {
  const body = (await response.json()) as { error: Record<string, unknown> };
  return body.error;
}

test("extractBearerToken accepts only a well-formed Bearer header", () => {
  assert.equal(extractBearerToken(request({ authorization: "Bearer abc" })), "abc");
  assert.equal(extractBearerToken(request({ authorization: "bearer abc" })), "abc");
  assert.equal(extractBearerToken(request({ authorization: "Bearer   abc  " })), "abc");
  for (const bad of ["", "abc", "Basic abc", "Bearer", "Bearer ", "Bearer a b"]) {
    assert.equal(extractBearerToken(request({ authorization: bad })), null, `header: "${bad}"`);
  }
  assert.equal(extractBearerToken(request()), null);
});

test("authenticate returns 401s that distinguish missing, unknown, and revoked keys", async () => {
  const store = await seededStore();

  const missing = await authenticate(request(), store);
  assert.equal(missing.ok, false);
  assert.equal(missing.response.status, 401);
  assert.equal(missing.response.headers.get("www-authenticate"), 'Bearer realm="censusapi"');
  assert.equal((await errorOf(missing.response)).code, "missing_key");

  const malformed = await authenticate(request({ authorization: "Token xyz" }), store);
  assert.equal(malformed.ok, false);
  assert.equal(malformed.response.status, 401);
  assert.equal((await errorOf(malformed.response)).code, "missing_key");

  const unknown = await authenticate(request({ authorization: "Bearer csk_live_nope" }), store);
  assert.equal(unknown.ok, false);
  assert.equal((await errorOf(unknown.response)).code, "invalid_key");

  const revoked = await authenticate(request({ authorization: `Bearer ${REVOKED_KEY}` }), store);
  assert.equal(revoked.ok, false);
  assert.equal(revoked.response.status, 401);
  assert.equal((await errorOf(revoked.response)).code, "key_revoked");
});

test("authenticate resolves a valid key to its account", async () => {
  const store = await seededStore();
  const result = await authenticate(request({ authorization: `Bearer ${RAW_KEY}` }), store);
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.principal.accountId, "acct_1");
  assert.equal(result.principal.email, "ada@example.com");
  assert.equal(result.principal.tier, "free");
  assert.equal(result.principal.keyHash, await hashApiKey(RAW_KEY));
  assert.equal(result.principal.keyPrefix, keyDisplayPrefix(RAW_KEY));
});

test("withMetering runs the handler and attaches rate-limit headers", async () => {
  const store = await seededStore();
  const kv = fakeKv();
  let ran = 0;

  const response = await withMetering(
    request({ authorization: `Bearer ${RAW_KEY}` }),
    { env: fakeEnv(), store, kv: kv.binding, now: NOW },
    () => {
      ran++;
      return new Response("ok", { status: 200 });
    },
  );

  assert.equal(ran, 1);
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "ok");
  assert.equal(response.headers.get("x-ratelimit-limit"), String(TIER_DAILY_QUOTA.free));
  assert.equal(response.headers.get("x-ratelimit-remaining"), String(TIER_DAILY_QUOTA.free - 1));
  assert.equal(kv.store.get(usageKey(await hashApiKey(RAW_KEY), "2026-08-01")), "1");
});

test("withMetering never charges an unauthenticated or revoked caller", async () => {
  const store = await seededStore();
  const kv = fakeKv();
  let ran = 0;
  const handler = () => {
    ran++;
    return new Response("ok");
  };
  const deps = { env: fakeEnv(), store, kv: kv.binding, now: NOW };

  const rejected: Record<string, string>[] = [
    {},
    { authorization: "Bearer csk_live_nope" },
    { authorization: `Bearer ${REVOKED_KEY}` },
  ];
  for (const headers of rejected) {
    const response = await withMetering(request(headers), deps, handler);
    assert.equal(response.status, 401);
  }

  assert.equal(ran, 0, "the handler must not run for a rejected caller");
  assert.deepEqual(kv.ops, [], "a 401 must not touch the metering store at all");
});

test("withMetering returns 429 with Retry-After once the quota is spent", async () => {
  const store = await seededStore();
  const hash = await hashApiKey(RAW_KEY);
  const kv = fakeKv({ [usageKey(hash, "2026-08-01")]: String(TIER_DAILY_QUOTA.free) });
  let ran = 0;

  const response = await withMetering(
    request({ authorization: `Bearer ${RAW_KEY}` }),
    { env: fakeEnv(), store, kv: kv.binding, now: NOW },
    () => {
      ran++;
      return new Response("should not run");
    },
  );

  assert.equal(response.status, 429);
  assert.equal(ran, 0, "an over-quota request must not reach the handler");
  assert.equal(response.headers.get("retry-after"), String(12 * 3600));
  assert.equal(response.headers.get("x-ratelimit-remaining"), "0");
  const error = await errorOf(response);
  assert.equal(error.code, "quota_exceeded");
  assert.equal(error.limit, TIER_DAILY_QUOTA.free);
  assert.equal(error.resets_at, "2026-08-02T00:00:00.000Z");
  assert.equal(error.retry_after_seconds, 12 * 3600);
});

test("the quota resets on the UTC day boundary", async () => {
  const store = await seededStore();
  const hash = await hashApiKey(RAW_KEY);
  const kv = fakeKv({ [usageKey(hash, "2026-08-01")]: String(TIER_DAILY_QUOTA.free) });
  const deps = (now: Date) => ({ env: fakeEnv(), store, kv: kv.binding, now });
  const handler = () => new Response("ok");
  const auth = { authorization: `Bearer ${RAW_KEY}` };

  const blocked = await withMetering(request(auth), deps(new Date("2026-08-01T23:59:59Z")), handler);
  assert.equal(blocked.status, 429);

  const allowed = await withMetering(request(auth), deps(new Date("2026-08-02T00:00:00Z")), handler);
  assert.equal(allowed.status, 200);
  assert.equal(allowed.headers.get("x-ratelimit-remaining"), String(TIER_DAILY_QUOTA.free - 1));
});

test("a paid key is metered against the paid quota", async () => {
  const store = memoryStore({
    keys: [
      {
        keyHash: await hashApiKey(RAW_KEY),
        keyPrefix: keyDisplayPrefix(RAW_KEY),
        revoked: false,
        account: { ...ACCOUNT, tier: "paid" },
      },
    ],
  });
  const kv = fakeKv({
    [usageKey(await hashApiKey(RAW_KEY), "2026-08-01")]: String(TIER_DAILY_QUOTA.free),
  });

  const response = await withMetering(
    request({ authorization: `Bearer ${RAW_KEY}` }),
    { env: fakeEnv(), store, kv: kv.binding, now: NOW },
    () => new Response("ok"),
  );

  assert.equal(response.status, 200);
  assert.equal(response.headers.get("x-ratelimit-limit"), String(TIER_DAILY_QUOTA.paid));
});
