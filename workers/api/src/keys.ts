/**
 * API key generation, hashing, and the `POST /v1/keys` issuance route.
 *
 * Issuance is Phase-1 deliberate-minimum: submit an email, get a key once, in
 * the response body. There is no verification link, because sending mail means
 * adopting a THIRD credential type (a transactional email provider) on top of
 * Cloudflare and Stripe, and DESIGN.md §7 argues for keeping the always-on
 * surface minimal. This is the same trust level as a GitHub PAT or an OpenAI key
 * at signup: the email is a contact string, not a proven identity. What the lack
 * of verification costs — cheap key minting — is bounded by the two caps in
 * env.ts, not hand-waved. Rationale + upgrade path: docs/api-billing.md.
 */
import type { Tier } from "./env.ts";
import { MAX_ACTIVE_KEYS_PER_ACCOUNT, MAX_KEYS_PER_IP_PER_DAY, TIER_DAILY_QUOTA } from "./env.ts";
import { errorResponse, jsonResponse, readJsonBody } from "./http.ts";
import { bumpDailyCounter, utcDay } from "./metering.ts";
import type { AccountStore } from "./store.ts";

/**
 * Key shape: `csk_live_<43 chars base64url>` — 32 bytes of CSPRNG entropy.
 *
 * The `csk_live_` prefix is not decoration: it makes a leaked key greppable in
 * logs and pastebins (the same reason Stripe/GitHub prefix theirs), and leaves
 * room for a future `csk_test_` without ambiguity.
 */
export const KEY_PREFIX = "csk_live_";
const KEY_ENTROPY_BYTES = 32;

/** Characters of the raw key kept for display. Prefix + 6 chars: enough to tell
 * two keys apart, far too little to guess the remaining ~200 bits. */
const DISPLAY_CHARS = 6;

function base64url(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
}

function hex(buffer: ArrayBuffer): string {
  return [...new Uint8Array(buffer)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export function generateApiKey(): string {
  return KEY_PREFIX + base64url(crypto.getRandomValues(new Uint8Array(KEY_ENTROPY_BYTES)));
}

export function generateAccountId(): string {
  return "acct_" + hex(crypto.getRandomValues(new Uint8Array(12)).buffer as ArrayBuffer);
}

/** SHA-256 hex of the raw key — the only form that is ever persisted. */
export async function hashApiKey(rawKey: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(rawKey));
  return hex(digest);
}

/** Non-secret display fragment, e.g. `csk_live_ab3f9c…`. */
export function keyDisplayPrefix(rawKey: string): string {
  const body = rawKey.startsWith(KEY_PREFIX) ? rawKey.slice(KEY_PREFIX.length) : rawKey;
  return KEY_PREFIX + body.slice(0, DISPLAY_CHARS) + "…";
}

/**
 * Email normalisation and a shape check.
 *
 * Deliberately permissive: a regex that tries to be RFC 5322-correct rejects
 * valid addresses, and since nothing here depends on deliverability the only job
 * is to reject obvious junk and keep one address from creating two accounts by
 * changing case.
 */
export function normalizeEmail(raw: string): string {
  return raw.trim().toLowerCase();
}

export function isPlausibleEmail(email: string): boolean {
  if (email.length < 3 || email.length > 254) return false;
  if (/\s/.test(email)) return false;
  const at = email.indexOf("@");
  if (at <= 0 || at !== email.lastIndexOf("@")) return false;
  const domain = email.slice(at + 1);
  return domain.includes(".") && !domain.startsWith(".") && !domain.endsWith(".");
}

export interface IssueKeyDeps {
  store: AccountStore;
  kv: KVNamespace;
  now: Date;
  /** Client IP for the issuance cap; `null` disables the cap (e.g. local dev). */
  clientIp: string | null;
  /** Overridable for deterministic tests. */
  generateKey?: () => string;
  generateId?: () => string;
}

export interface IssuedKeyBody {
  /** The raw key. Returned EXACTLY ONCE, here, and never retrievable again. */
  key: string;
  key_prefix: string;
  email: string;
  tier: Tier;
  daily_quota: number;
  created_at: string;
  warning: string;
}

/**
 * `POST /v1/keys` — body `{ "email": "you@example.com" }`.
 *
 * 201 with the raw key on success. 400 on a bad email, 409 when the account
 * already holds the maximum number of active keys, 429 when the per-IP daily
 * issuance cap is hit.
 */
export async function handleIssueKey(request: Request, deps: IssueKeyDeps): Promise<Response> {
  const body = await readJsonBody(request);
  if (!body.ok) return body.response;

  const rawEmail = body.value.email;
  if (typeof rawEmail !== "string") {
    return errorResponse(400, "invalid_email", 'Field "email" is required and must be a string.');
  }
  const email = normalizeEmail(rawEmail);
  if (!isPlausibleEmail(email)) {
    return errorResponse(400, "invalid_email", "That does not look like an email address.");
  }

  // Per-IP cap, checked after input validation (a typo should not cost someone
  // one of their five daily attempts) but before any account or key is written,
  // so a capped address cannot mint anything.
  if (deps.clientIp) {
    const cap = await bumpDailyCounter(
      deps.kv,
      `issue:${deps.clientIp}:${utcDay(deps.now)}`,
      MAX_KEYS_PER_IP_PER_DAY,
      deps.now,
    );
    if (!cap.allowed) {
      return errorResponse(
        429,
        "issuance_rate_limited",
        `Too many keys issued from this address today (limit ${MAX_KEYS_PER_IP_PER_DAY}). ` +
          "Existing keys keep working; try again after the UTC day rolls over.",
        { limit: MAX_KEYS_PER_IP_PER_DAY, retry_after_seconds: cap.retryAfterSeconds },
        { "retry-after": String(cap.retryAfterSeconds) },
      );
    }
  }

  const generateKey = deps.generateKey ?? generateApiKey;
  const generateId = deps.generateId ?? generateAccountId;

  let account = await deps.store.findAccountByEmail(email);
  if (account) {
    const active = await deps.store.countActiveKeys(account.id);
    if (active >= MAX_ACTIVE_KEYS_PER_ACCOUNT) {
      return errorResponse(
        409,
        "key_limit_reached",
        `This email already has ${active} active keys (maximum ${MAX_ACTIVE_KEYS_PER_ACCOUNT}). ` +
          "Revoke one before issuing another.",
        { limit: MAX_ACTIVE_KEYS_PER_ACCOUNT },
      );
    }
  } else {
    account = await deps.store.createAccount({ id: generateId(), email, tier: "free" });
  }

  const rawKey = generateKey();
  await deps.store.insertKey({
    keyHash: await hashApiKey(rawKey),
    keyPrefix: keyDisplayPrefix(rawKey),
    accountId: account.id,
  });

  const payload: IssuedKeyBody = {
    key: rawKey,
    key_prefix: keyDisplayPrefix(rawKey),
    email: account.email,
    tier: account.tier,
    daily_quota: TIER_DAILY_QUOTA[account.tier],
    created_at: deps.now.toISOString(),
    warning:
      "Store this key now. Only its hash is saved, so it cannot be shown again — " +
      "if you lose it, issue a new one.",
  };

  return jsonResponse(payload, { status: 201 });
}

/** Best-effort client IP, as Cloudflare presents it. */
export function clientIpOf(request: Request): string | null {
  return request.headers.get("cf-connecting-ip") ?? request.headers.get("x-forwarded-for") ?? null;
}
