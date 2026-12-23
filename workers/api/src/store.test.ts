/**
 * The D1 adapter is driven against a recording fake: the assertions are on the
 * SQL that is issued and the parameters bound to it, because that is where a
 * storage bug can hide while every higher-level test still passes (the
 * middleware tests all run on memoryStore). The migration in
 * workers/api/migrations/0001_init.sql is the other half of this contract —
 * column names asserted here must match it.
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { d1Store, memoryStore } from "./store.ts";
import { fakeD1 } from "./testing/fakes.ts";

const NOW = new Date("2026-08-01T12:00:00.000Z");
const HASH = "a".repeat(64);

const KEY_ROW = {
  key_hash: HASH,
  key_prefix: "csk_live_abc123…",
  revoked_at: null,
  account_id: "acct_1",
  email: "ada@example.com",
  tier: "free",
  stripe_customer_id: null,
  stripe_subscription_id: null,
};

test("findKeyByHash joins the account and matches on the hash only", async () => {
  const db = fakeD1([KEY_ROW]);
  const record = await d1Store(db.binding, () => NOW).findKeyByHash(HASH);

  assert.deepEqual(record, {
    keyHash: HASH,
    keyPrefix: "csk_live_abc123…",
    revoked: false,
    account: {
      id: "acct_1",
      email: "ada@example.com",
      tier: "free",
      stripeCustomerId: null,
      stripeSubscriptionId: null,
    },
  });

  const sql = db.sqlSeen()[0];
  assert.match(sql, /FROM api_keys k JOIN accounts a ON a\.id = k\.account_id/);
  assert.match(sql, /WHERE k\.key_hash = \?/);
  assert.deepEqual(db.statements[0].bindings, [HASH]);
});

test("a revoked key still resolves, flagged revoked", async () => {
  const db = fakeD1([{ ...KEY_ROW, revoked_at: "2026-07-30T00:00:00.000Z" }]);
  const record = await d1Store(db.binding, () => NOW).findKeyByHash(HASH);
  assert.equal(record?.revoked, true, "revocation is a tombstone, not a deletion");
});

test("an unknown hash resolves to null", async () => {
  const db = fakeD1([]);
  assert.equal(await d1Store(db.binding, () => NOW).findKeyByHash(HASH), null);
});

test("an out-of-enum tier fails closed to free", async () => {
  const db = fakeD1([{ ...KEY_ROW, tier: "enterprise" }]);
  const record = await d1Store(db.binding, () => NOW).findKeyByHash(HASH);
  assert.equal(record?.account.tier, "free", "an unknown tier must not grant a bigger quota");
});

test("createAccount and insertKey write timestamps and never a raw key", async () => {
  const db = fakeD1([]);
  const store = d1Store(db.binding, () => NOW);

  await store.createAccount({ id: "acct_1", email: "ada@example.com", tier: "free" });
  await store.insertKey({ keyHash: HASH, keyPrefix: "csk_live_abc123…", accountId: "acct_1" });

  const [accountInsert, keyInsert] = db.statements;
  assert.match(accountInsert.sql, /INSERT INTO accounts \(id, email, tier, created_at, updated_at\)/);
  assert.deepEqual(accountInsert.bindings, [
    "acct_1",
    "ada@example.com",
    "free",
    NOW.toISOString(),
    NOW.toISOString(),
  ]);

  assert.match(keyInsert.sql, /INSERT INTO api_keys \(key_hash, key_prefix, account_id, created_at\)/);
  assert.deepEqual(keyInsert.bindings, [
    HASH,
    "csk_live_abc123…",
    "acct_1",
    NOW.toISOString(),
  ]);
  // Only the hash and the display prefix are ever bound — no statement carries
  // anything from which the raw key could be recovered.
  assert.equal(
    db.statements.every((s) => s.bindings.every((b) => b !== "csk_live_rawsecret")),
    true,
  );
});

test("countActiveKeys excludes revoked keys", async () => {
  const db = fakeD1([{ n: 2 }]);
  const n = await d1Store(db.binding, () => NOW).countActiveKeys("acct_1");
  assert.equal(n, 2);
  assert.match(db.sqlSeen()[0], /WHERE account_id = \? AND revoked_at IS NULL/);
  assert.deepEqual(db.statements[0].bindings, ["acct_1"]);
});

test("countActiveKeys treats a missing COUNT row as zero", async () => {
  const db = fakeD1([]);
  assert.equal(await d1Store(db.binding, () => NOW).countActiveKeys("acct_1"), 0);
});

test("setTier uses COALESCE so a partial webhook cannot blank stored Stripe ids", async () => {
  const db = fakeD1([]);
  const store = d1Store(db.binding, () => NOW);

  await store.setTier("acct_1", "paid", { customerId: "cus_1", subscriptionId: "sub_1" });
  await store.setTier("acct_1", "free");

  const sql = db.sqlSeen()[0];
  assert.match(sql, /UPDATE accounts SET tier = \?/);
  assert.match(sql, /stripe_customer_id = COALESCE\(\?, stripe_customer_id\)/);
  assert.match(sql, /stripe_subscription_id = COALESCE\(\?, stripe_subscription_id\)/);
  assert.match(sql, /WHERE id = \?$/);
  assert.deepEqual(db.statements[0].bindings, [
    "paid",
    "cus_1",
    "sub_1",
    NOW.toISOString(),
    "acct_1",
  ]);
  assert.deepEqual(db.statements[1].bindings, ["free", null, null, NOW.toISOString(), "acct_1"]);
});

test("account lookups bind exactly one parameter each", async () => {
  const db = fakeD1([
    { id: "acct_1", email: "ada@example.com", tier: "paid", stripe_customer_id: "cus_1", stripe_subscription_id: "sub_1" },
    { id: "acct_1", email: "ada@example.com", tier: "free", stripe_customer_id: null, stripe_subscription_id: null },
    { id: "acct_1", email: "ada@example.com", tier: "free", stripe_customer_id: "cus_1", stripe_subscription_id: null },
  ]);
  const store = d1Store(db.binding, () => NOW);

  const byId = await store.findAccountById("acct_1");
  assert.equal(byId?.tier, "paid");
  assert.equal(byId?.stripeCustomerId, "cus_1");
  assert.match(db.sqlSeen()[0], /FROM accounts WHERE id = \?$/);

  await store.findAccountByEmail("ada@example.com");
  assert.match(db.sqlSeen()[1], /FROM accounts WHERE email = \?$/);
  assert.deepEqual(db.statements[1].bindings, ["ada@example.com"]);

  await store.findAccountByStripeCustomerId("cus_1");
  assert.match(db.sqlSeen()[2], /FROM accounts WHERE stripe_customer_id = \?$/);
  assert.deepEqual(db.statements[2].bindings, ["cus_1"]);
});

test("memoryStore mirrors the same contract", async () => {
  const store = memoryStore();
  const account = await store.createAccount({
    id: "acct_1",
    email: "ada@example.com",
    tier: "free",
  });
  assert.deepEqual(account, {
    id: "acct_1",
    email: "ada@example.com",
    tier: "free",
    stripeCustomerId: null,
    stripeSubscriptionId: null,
  });

  await assert.rejects(
    store.createAccount({ id: "acct_2", email: "ada@example.com", tier: "free" }),
    /already exists/,
    "the email UNIQUE constraint is modelled too",
  );

  await store.insertKey({ keyHash: HASH, keyPrefix: "csk_live_x…", accountId: "acct_1" });
  assert.equal(await store.countActiveKeys("acct_1"), 1);
  store.revokeKey(HASH);
  assert.equal(await store.countActiveKeys("acct_1"), 0);
  assert.equal((await store.findKeyByHash(HASH))?.revoked, true);

  await store.setTier("acct_1", "paid", { customerId: "cus_1", subscriptionId: "sub_1" });
  assert.equal((await store.findAccountByStripeCustomerId("cus_1"))?.tier, "paid");
  await store.setTier("acct_1", "free");
  const after = await store.findAccountById("acct_1");
  assert.equal(after?.tier, "free");
  assert.equal(after?.stripeCustomerId, "cus_1", "ids survive a downgrade");

  // Mutating a returned copy must not corrupt the store.
  after!.tier = "paid";
  assert.equal((await store.findAccountById("acct_1"))?.tier, "free");
});
