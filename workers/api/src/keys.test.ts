import { test } from "node:test";
import assert from "node:assert/strict";

import { MAX_ACTIVE_KEYS_PER_ACCOUNT, MAX_KEYS_PER_IP_PER_DAY } from "./env.ts";
import {
  KEY_PREFIX,
  generateApiKey,
  handleIssueKey,
  hashApiKey,
  isPlausibleEmail,
  keyDisplayPrefix,
  normalizeEmail,
} from "./keys.ts";
import { memoryStore } from "./store.ts";
import { fakeKv } from "./testing/fakes.ts";

const NOW = new Date("2026-08-01T12:00:00.000Z");

function issueRequest(body: unknown, ip = "203.0.113.7"): Request {
  return new Request("https://censusapi.org/v1/keys", {
    method: "POST",
    headers: { "content-type": "application/json", "cf-connecting-ip": ip },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

test("generated keys are prefixed, high-entropy, and unique", () => {
  const keys = new Set(Array.from({ length: 200 }, () => generateApiKey()));
  assert.equal(keys.size, 200, "200 generated keys must not collide");
  for (const key of keys) {
    assert.ok(key.startsWith(KEY_PREFIX));
    // 32 random bytes -> 43 base64url chars, no padding.
    assert.equal(key.length, KEY_PREFIX.length + 43);
    assert.match(key.slice(KEY_PREFIX.length), /^[A-Za-z0-9_-]+$/);
  }
});

test("hashApiKey is SHA-256 hex and stable", async () => {
  const hash = await hashApiKey("csk_live_example");
  assert.match(hash, /^[0-9a-f]{64}$/);
  assert.equal(hash, await hashApiKey("csk_live_example"));
  assert.notEqual(hash, await hashApiKey("csk_live_example2"));
  // Known-answer check against an independent SHA-256 of "abc".
  assert.equal(
    await hashApiKey("abc"),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
  );
});

test("display prefix reveals only a short fragment", () => {
  const key = KEY_PREFIX + "AbCdEfGhIjKlMnOp";
  const prefix = keyDisplayPrefix(key);
  assert.equal(prefix, KEY_PREFIX + "AbCdEf…");
  assert.ok(prefix.length < key.length, "prefix must be shorter than the key");
  assert.ok(!key.includes(prefix), "the prefix is not a literal substring (it ends in an ellipsis)");
});

test("email normalisation and plausibility", () => {
  assert.equal(normalizeEmail("  Ada@Example.COM "), "ada@example.com");
  assert.ok(isPlausibleEmail("ada@example.com"));
  assert.ok(isPlausibleEmail("ada+census@sub.example.co.uk"));
  for (const bad of [
    "ada",
    "ada@example",
    "@example.com",
    "ada@@example.com",
    "ada@.com",
    "ada@example.",
    "ada example@x.com",
    "",
  ]) {
    assert.ok(!isPlausibleEmail(bad), `${bad} should be rejected`);
  }
});

test("issuance returns the raw key once and persists only its hash", async () => {
  const store = memoryStore();
  const kv = fakeKv();
  const rawKey = KEY_PREFIX + "FIXEDKEYFIXEDKEYFIXEDKEY";

  const response = await handleIssueKey(issueRequest({ email: "Ada@Example.com" }), {
    store,
    kv: kv.binding,
    now: NOW,
    clientIp: "203.0.113.7",
    generateKey: () => rawKey,
    generateId: () => "acct_fixed",
  });

  assert.equal(response.status, 201);
  const body = (await response.json()) as Record<string, unknown>;
  assert.equal(body.key, rawKey);
  assert.equal(body.email, "ada@example.com", "email is normalised before storage");
  assert.equal(body.tier, "free");
  assert.equal(body.daily_quota, 100);
  assert.match(String(body.warning), /cannot be shown again/i);

  // The security invariant: no raw key anywhere in persisted state.
  const stored = await store.findKeyByHash(await hashApiKey(rawKey));
  assert.ok(stored, "the key must be findable by its hash");
  assert.equal(stored.account.email, "ada@example.com");
  assert.equal(stored.revoked, false);
  const serialisedStore = JSON.stringify({ accounts: store.accounts(), keys: store.keys() });
  assert.ok(
    !serialisedStore.includes(rawKey),
    "the raw key must not appear in persisted state (only its hash)",
  );
  assert.ok(serialisedStore.includes(keyDisplayPrefix(rawKey)), "display prefix is stored");
});

test("a second key for the same email reuses the account", async () => {
  const store = memoryStore();
  const kv = fakeKv();
  const deps = (key: string) => ({
    store,
    kv: kv.binding,
    now: NOW,
    clientIp: "203.0.113.7",
    generateKey: () => key,
    generateId: () => "acct_" + key.slice(-4),
  });

  await handleIssueKey(issueRequest({ email: "ada@example.com" }), deps(KEY_PREFIX + "aaaa"));
  await handleIssueKey(issueRequest({ email: "ADA@example.com" }), deps(KEY_PREFIX + "bbbb"));

  assert.equal(store.accounts().length, 1, "one email must not create two accounts");
  assert.equal(store.keys().length, 2);
});

test("issuance rejects a malformed body or email without writing anything", async () => {
  const store = memoryStore();
  const kv = fakeKv();
  const base = { store, kv: kv.binding, now: NOW, clientIp: "203.0.113.7" };

  const cases: Array<[unknown, number, string]> = [
    ["not json at all", 400, "invalid_json"],
    ["", 400, "invalid_body"],
    [{ email: 42 }, 400, "invalid_email"],
    [{ email: "nope" }, 400, "invalid_email"],
    [{}, 400, "invalid_email"],
  ];

  for (const [body, status, code] of cases) {
    const response = await handleIssueKey(issueRequest(body), base);
    assert.equal(response.status, status, `body=${JSON.stringify(body)}`);
    const payload = (await response.json()) as { error: { code: string } };
    assert.equal(payload.error.code, code);
  }

  assert.equal(store.accounts().length, 0);
  assert.equal(
    kv.ops.length,
    0,
    "an invalid request must not consume the per-IP issuance allowance",
  );
});

test("an account is capped at MAX_ACTIVE_KEYS_PER_ACCOUNT active keys", async () => {
  const store = memoryStore();
  const kv = fakeKv();
  let n = 0;
  const deps = () => ({
    store,
    kv: kv.binding,
    now: NOW,
    // The per-IP cap is disabled here so the two limits are tested separately.
    clientIp: null,
    generateKey: () => KEY_PREFIX + "key" + String(n++).padStart(4, "0"),
    generateId: () => "acct_fixed",
  });

  for (let i = 0; i < MAX_ACTIVE_KEYS_PER_ACCOUNT; i++) {
    const ok = await handleIssueKey(issueRequest({ email: "ada@example.com" }), deps());
    assert.equal(ok.status, 201, `key ${i + 1} should be issued`);
  }

  const blocked = await handleIssueKey(issueRequest({ email: "ada@example.com" }), deps());
  assert.equal(blocked.status, 409);
  const body = (await blocked.json()) as { error: { code: string; limit: number } };
  assert.equal(body.error.code, "key_limit_reached");
  assert.equal(body.error.limit, MAX_ACTIVE_KEYS_PER_ACCOUNT);

  // Revoking frees a slot — the cap counts ACTIVE keys, not keys ever created.
  store.revokeKey(await hashApiKey(KEY_PREFIX + "key0000"));
  const afterRevoke = await handleIssueKey(issueRequest({ email: "ada@example.com" }), deps());
  assert.equal(afterRevoke.status, 201);
});

test("per-IP issuance cap returns 429 with Retry-After", async () => {
  const store = memoryStore();
  const kv = fakeKv();
  let n = 0;
  const deps = () => ({
    store,
    kv: kv.binding,
    now: NOW,
    clientIp: "198.51.100.9",
    generateKey: () => KEY_PREFIX + "ip" + String(n++).padStart(4, "0"),
    generateId: () => "acct_" + n,
  });

  // Distinct emails, so only the IP cap can stop this.
  for (let i = 0; i < MAX_KEYS_PER_IP_PER_DAY; i++) {
    const ok = await handleIssueKey(issueRequest({ email: `user${i}@example.com` }), deps());
    assert.equal(ok.status, 201, `issuance ${i + 1} should succeed`);
  }

  const blocked = await handleIssueKey(issueRequest({ email: "extra@example.com" }), deps());
  assert.equal(blocked.status, 429);
  assert.equal(blocked.headers.get("retry-after"), String(12 * 3600));
  const body = (await blocked.json()) as { error: { code: string } };
  assert.equal(body.error.code, "issuance_rate_limited");

  // The IP counter is day-bucketed: tomorrow is a fresh allowance.
  const tomorrow = await handleIssueKey(issueRequest({ email: "extra@example.com" }), {
    ...deps(),
    now: new Date("2026-08-02T00:00:01.000Z"),
  });
  assert.equal(tomorrow.status, 201);
});
