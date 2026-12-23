/**
 * Per-key usage metering against Workers KV.
 *
 * Model: one counter per (key hash, UTC day), written with an `expirationTtl`
 * so the bucket deletes itself shortly after the day it describes. There is no
 * sweeper, no cron, and no unbounded key growth — the reset IS the expiry.
 *
 * CONSISTENCY TRADE-OFF (stated here because it is a real, accepted defect, not
 * an oversight): KV is eventually consistent and offers no atomic increment, so
 * two requests that read the same counter concurrently both write `n + 1` and
 * one increment is lost. A client hammering in parallel can therefore overshoot
 * its daily quota by roughly its concurrency. That is acceptable: the quota is a
 * cost-control and fairness mechanism, not a payment meter, and the failure mode
 * is "a burst of a few extra free requests", not lost money. The alternative
 * (Durable Object or D1 per request) puts a strongly-consistent write on the hot
 * path of every request to buy accuracy nobody needs. See docs/api-billing.md.
 *
 * Over-quota requests are NOT counted. Once the limit is reached the counter
 * stops moving, so a client that keeps hammering after its 429 cannot inflate
 * its own number (which would otherwise make `GET /v1/usage` nonsense and make
 * usage-based billing, if it ever arrives, punish the wrong behaviour).
 */
import type { Tier } from "./env.ts";
import { TIER_DAILY_QUOTA } from "./env.ts";

/** Extra TTL beyond the day boundary, so a clock skew cannot expire a live bucket. */
const TTL_GRACE_SECONDS = 3600;

/** KV's minimum accepted expirationTtl. */
const MIN_KV_TTL_SECONDS = 60;

export interface QuotaState {
  tier: Tier;
  /** Requests allowed per UTC day for this tier. */
  limit: number;
  /** Requests already counted today (after this request, when consuming). */
  used: number;
  remaining: number;
  /** ISO-8601 instant the counter resets (next UTC midnight). */
  resetsAt: string;
  /** Seconds until the reset — the value used for `Retry-After`. */
  retryAfterSeconds: number;
  /** The UTC day the counter covers, `YYYY-MM-DD`. */
  day: string;
}

/** `YYYY-MM-DD` in UTC. Deliberately UTC everywhere: a local-time reset would
 * make the documented limit depend on where the caller sits. */
export function utcDay(now: Date): string {
  return now.toISOString().slice(0, 10);
}

export function nextUtcMidnight(now: Date): Date {
  const next = new Date(now);
  next.setUTCHours(24, 0, 0, 0);
  return next;
}

export function secondsUntilUtcMidnight(now: Date): number {
  return Math.max(1, Math.ceil((nextUtcMidnight(now).getTime() - now.getTime()) / 1000));
}

/** KV key for a usage bucket. Namespaced so unrelated counters can share the binding. */
export function usageKey(keyHash: string, day: string): string {
  return `usage:${keyHash}:${day}`;
}

async function readCount(kv: KVNamespace, key: string): Promise<number> {
  const raw = await kv.get(key);
  if (raw === null) return 0;
  const n = Number.parseInt(raw, 10);
  // An unparseable value can only come from something other than this module
  // writing the bucket. Treat it as 0 rather than throwing: a 500 on every
  // request would be a worse outcome than one day of unmetered traffic for one
  // key, and the bucket self-heals at the next write.
  return Number.isFinite(n) && n >= 0 ? n : 0;
}

function quotaState(tier: Tier, used: number, now: Date): QuotaState {
  const limit = TIER_DAILY_QUOTA[tier];
  return {
    tier,
    limit,
    used,
    remaining: Math.max(0, limit - used),
    resetsAt: nextUtcMidnight(now).toISOString(),
    retryAfterSeconds: secondsUntilUtcMidnight(now),
    day: utcDay(now),
  };
}

/** Read today's usage without consuming any. Used by `GET /v1/usage`. */
export async function readUsage(
  kv: KVNamespace,
  keyHash: string,
  tier: Tier,
  now: Date,
): Promise<QuotaState> {
  const used = await readCount(kv, usageKey(keyHash, utcDay(now)));
  return quotaState(tier, used, now);
}

/**
 * Count one request against the key's daily quota.
 *
 * `allowed: false` means the caller is already at or over the limit — the
 * counter was left untouched and the route must answer 429.
 */
export async function consumeQuota(
  kv: KVNamespace,
  keyHash: string,
  tier: Tier,
  now: Date,
): Promise<{ allowed: boolean; quota: QuotaState }> {
  const day = utcDay(now);
  const key = usageKey(keyHash, day);
  const used = await readCount(kv, key);
  const limit = TIER_DAILY_QUOTA[tier];

  if (used >= limit) {
    return { allowed: false, quota: quotaState(tier, used, now) };
  }

  await kv.put(key, String(used + 1), {
    expirationTtl: Math.max(MIN_KV_TTL_SECONDS, secondsUntilUtcMidnight(now) + TTL_GRACE_SECONDS),
  });

  return { allowed: true, quota: quotaState(tier, used + 1, now) };
}

/**
 * Generic day-bucketed counter, used for the per-IP key-issuance cap.
 * Same eventual-consistency caveat as above, same reason it is tolerable.
 */
export async function bumpDailyCounter(
  kv: KVNamespace,
  key: string,
  limit: number,
  now: Date,
): Promise<{ allowed: boolean; used: number; retryAfterSeconds: number }> {
  const retryAfterSeconds = secondsUntilUtcMidnight(now);
  const used = await readCount(kv, key);
  if (used >= limit) return { allowed: false, used, retryAfterSeconds };
  await kv.put(key, String(used + 1), {
    expirationTtl: Math.max(MIN_KV_TTL_SECONDS, retryAfterSeconds + TTL_GRACE_SECONDS),
  });
  return { allowed: true, used: used + 1, retryAfterSeconds };
}

/**
 * Rate-limit headers for metered responses. `X-RateLimit-*` is the de-facto
 * convention clients already parse; they are emitted on success AND on the 429
 * so a caller never has to guess how much it has left.
 */
export function quotaHeaders(quota: QuotaState): Record<string, string> {
  return {
    "x-ratelimit-limit": String(quota.limit),
    "x-ratelimit-remaining": String(quota.remaining),
    // Unix seconds, matching the prevailing convention for this header.
    "x-ratelimit-reset": String(Math.floor(Date.parse(quota.resetsAt) / 1000)),
  };
}
