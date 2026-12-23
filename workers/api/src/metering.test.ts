import { test } from "node:test";
import assert from "node:assert/strict";

import { TIER_DAILY_QUOTA } from "./env.ts";
import {
  bumpDailyCounter,
  consumeQuota,
  nextUtcMidnight,
  quotaHeaders,
  readUsage,
  secondsUntilUtcMidnight,
  usageKey,
  utcDay,
} from "./metering.ts";
import { fakeKv } from "./testing/fakes.ts";

const HASH = "a".repeat(64);

test("day bucketing and reset arithmetic are UTC", () => {
  assert.equal(utcDay(new Date("2026-08-01T00:00:00.000Z")), "2026-08-01");
  assert.equal(utcDay(new Date("2026-08-01T23:59:59.999Z")), "2026-08-01");
  assert.equal(utcDay(new Date("2026-08-02T00:00:00.000Z")), "2026-08-02");

  assert.equal(
    nextUtcMidnight(new Date("2026-08-01T13:45:00.000Z")).toISOString(),
    "2026-08-02T00:00:00.000Z",
  );
  // Exactly at midnight the next reset is a full day away, never zero.
  assert.equal(
    nextUtcMidnight(new Date("2026-08-01T00:00:00.000Z")).toISOString(),
    "2026-08-02T00:00:00.000Z",
  );
  assert.equal(secondsUntilUtcMidnight(new Date("2026-08-01T23:59:59.000Z")), 1);
  assert.equal(secondsUntilUtcMidnight(new Date("2026-08-01T12:00:00.000Z")), 43_200);
});

test("consumeQuota increments and self-expires the bucket", async () => {
  const kv = fakeKv();
  const now = new Date("2026-08-01T12:00:00.000Z");

  const first = await consumeQuota(kv.binding, HASH, "free", now);
  assert.equal(first.allowed, true);
  assert.equal(first.quota.used, 1);
  assert.equal(first.quota.limit, TIER_DAILY_QUOTA.free);
  assert.equal(first.quota.remaining, TIER_DAILY_QUOTA.free - 1);
  assert.equal(first.quota.resetsAt, "2026-08-02T00:00:00.000Z");

  const key = usageKey(HASH, "2026-08-01");
  assert.equal(kv.store.get(key), "1");
  const ttl = kv.ttls.get(key)!;
  assert.ok(ttl > 43_200 && ttl <= 43_200 + 3600, `ttl outlives the day (got ${ttl})`);

  const second = await consumeQuota(kv.binding, HASH, "free", now);
  assert.equal(second.quota.used, 2);
  assert.equal(kv.store.get(key), "2");
});

test("quota is per key and per day", async () => {
  const kv = fakeKv();
  const other = "b".repeat(64);
  await consumeQuota(kv.binding, HASH, "free", new Date("2026-08-01T01:00:00.000Z"));
  await consumeQuota(kv.binding, other, "free", new Date("2026-08-01T01:00:00.000Z"));
  await consumeQuota(kv.binding, HASH, "free", new Date("2026-08-02T01:00:00.000Z"));

  assert.equal(kv.store.get(usageKey(HASH, "2026-08-01")), "1");
  assert.equal(kv.store.get(usageKey(other, "2026-08-01")), "1");
  assert.equal(kv.store.get(usageKey(HASH, "2026-08-02")), "1", "the new day starts at zero");
});

test("at the limit consumeQuota refuses and does not write", async () => {
  const now = new Date("2026-08-01T18:00:00.000Z");
  const kv = fakeKv({ [usageKey(HASH, "2026-08-01")]: String(TIER_DAILY_QUOTA.free) });

  const result = await consumeQuota(kv.binding, HASH, "free", now);
  assert.equal(result.allowed, false);
  assert.equal(result.quota.remaining, 0);
  assert.equal(result.quota.retryAfterSeconds, 6 * 3600);
  assert.deepEqual(
    kv.ops.filter((op) => op.startsWith("put")),
    [],
    "an over-quota request must not inflate the counter",
  );
});

test("a paid key gets the paid limit on the same counter", async () => {
  const now = new Date("2026-08-01T09:00:00.000Z");
  const kv = fakeKv({ [usageKey(HASH, "2026-08-01")]: String(TIER_DAILY_QUOTA.free) });

  const result = await consumeQuota(kv.binding, HASH, "paid", now);
  assert.equal(result.allowed, true, "the free ceiling must not apply to a paid key");
  assert.equal(result.quota.limit, TIER_DAILY_QUOTA.paid);
  assert.equal(result.quota.used, TIER_DAILY_QUOTA.free + 1);
});

test("readUsage never consumes quota", async () => {
  const kv = fakeKv({ [usageKey(HASH, "2026-08-01")]: "17" });
  const state = await readUsage(kv.binding, HASH, "free", new Date("2026-08-01T06:00:00.000Z"));
  assert.equal(state.used, 17);
  assert.equal(state.remaining, TIER_DAILY_QUOTA.free - 17);
  assert.deepEqual(
    kv.ops.filter((op) => op.startsWith("put")),
    [],
  );
});

test("a corrupt counter value degrades to zero rather than throwing", async () => {
  const kv = fakeKv({ [usageKey(HASH, "2026-08-01")]: "not-a-number" });
  const state = await readUsage(kv.binding, HASH, "free", new Date("2026-08-01T06:00:00.000Z"));
  assert.equal(state.used, 0);
});

test("quotaHeaders reports limit, remaining, and a unix reset", async () => {
  const kv = fakeKv();
  const { quota } = await consumeQuota(
    kv.binding,
    HASH,
    "free",
    new Date("2026-08-01T12:00:00.000Z"),
  );
  const headers = quotaHeaders(quota);
  assert.equal(headers["x-ratelimit-limit"], String(TIER_DAILY_QUOTA.free));
  assert.equal(headers["x-ratelimit-remaining"], String(TIER_DAILY_QUOTA.free - 1));
  assert.equal(
    headers["x-ratelimit-reset"],
    String(Date.parse("2026-08-02T00:00:00.000Z") / 1000),
  );
});

test("bumpDailyCounter enforces an arbitrary daily limit", async () => {
  const kv = fakeKv();
  const now = new Date("2026-08-01T22:00:00.000Z");
  for (let i = 1; i <= 3; i++) {
    const result = await bumpDailyCounter(kv.binding, "issue:ip:day", 3, now);
    assert.deepEqual([result.allowed, result.used], [true, i]);
  }
  const blocked = await bumpDailyCounter(kv.binding, "issue:ip:day", 3, now);
  assert.equal(blocked.allowed, false);
  assert.equal(blocked.retryAfterSeconds, 2 * 3600);
  assert.equal(kv.store.get("issue:ip:day"), "3", "a blocked bump must not increment");
});
