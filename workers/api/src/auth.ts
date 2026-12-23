/**
 * Bearer-key authentication and the metering wrapper every paid-surface route
 * goes through.
 *
 * Auth is hash-lookup only: the presented key is SHA-256'd and matched against
 * `api_keys.key_hash`. No raw key is stored, compared, or logged anywhere, so
 * there is no timing-attack surface worth defending (the attacker would have to
 * find a SHA-256 preimage) and no secret to leak from the database.
 *
 * A revoked key answers 401 with a DIFFERENT code than an unknown key. That is
 * deliberate: "revoked" tells an operator whose key was cancelled that the
 * cancellation is what happened, instead of sending them hunting for a typo.
 * It leaks only the existence of a key the caller already holds.
 */
import type { Env } from "./env.ts";
import { errorResponse } from "./http.ts";
import { hashApiKey } from "./keys.ts";
import { consumeQuota, quotaHeaders } from "./metering.ts";
import type { AccountStore, KeyRecord } from "./store.ts";

/** The authenticated caller. */
export interface Principal {
  accountId: string;
  email: string;
  tier: KeyRecord["account"]["tier"];
  keyHash: string;
  keyPrefix: string;
}

const WWW_AUTHENTICATE = { "www-authenticate": 'Bearer realm="censusapi"' };

/**
 * Pull the key out of `Authorization: Bearer <key>`.
 *
 * The scheme match is case-insensitive (RFC 9110 says scheme names are), and a
 * missing/short/extra-token header returns null rather than throwing — a
 * malformed header is a 401, never a 500.
 */
export function extractBearerToken(request: Request): string | null {
  const header = request.headers.get("authorization");
  if (!header) return null;
  const match = /^Bearer[ \t]+(\S+)[ \t]*$/i.exec(header.trim());
  return match ? match[1] : null;
}

export type AuthResult =
  | { ok: true; principal: Principal }
  | { ok: false; response: Response };

export async function authenticate(request: Request, store: AccountStore): Promise<AuthResult> {
  const token = extractBearerToken(request);
  if (!token) {
    return {
      ok: false,
      response: errorResponse(
        401,
        "missing_key",
        "Send your API key as: Authorization: Bearer <key>. Get one from POST /v1/keys.",
        {},
        WWW_AUTHENTICATE,
      ),
    };
  }

  const record = await store.findKeyByHash(await hashApiKey(token));
  if (!record) {
    return {
      ok: false,
      response: errorResponse(
        401,
        "invalid_key",
        "That API key is not recognised.",
        {},
        WWW_AUTHENTICATE,
      ),
    };
  }
  if (record.revoked) {
    return {
      ok: false,
      response: errorResponse(
        401,
        "key_revoked",
        "That API key has been revoked. Issue a new one from POST /v1/keys.",
        {},
        WWW_AUTHENTICATE,
      ),
    };
  }

  return {
    ok: true,
    principal: {
      accountId: record.account.id,
      email: record.account.email,
      tier: record.account.tier,
      keyHash: record.keyHash,
      keyPrefix: record.keyPrefix,
    },
  };
}

export interface MeteredContext {
  principal: Principal;
  env: Env;
  store: AccountStore;
  now: Date;
}

/**
 * Authenticate, count one request against the key's daily quota, then run the
 * handler. Every data-serving route is expected to go through here — that is
 * what makes "the quota is what the docs say" true by construction rather than
 * by each route remembering to check.
 *
 * Ordering matters and is asserted in the tests: auth failures never touch the
 * counter (an attacker guessing keys must not be able to burn a victim's quota),
 * and an over-quota caller is rejected before the handler runs (so a 429 costs
 * no D1/R2 work).
 */
export async function withMetering(
  request: Request,
  deps: { env: Env; store: AccountStore; kv: KVNamespace; now: Date },
  handler: (ctx: MeteredContext) => Promise<Response> | Response,
): Promise<Response> {
  const auth = await authenticate(request, deps.store);
  if (!auth.ok) return auth.response;

  const { allowed, quota } = await consumeQuota(
    deps.kv,
    auth.principal.keyHash,
    auth.principal.tier,
    deps.now,
  );

  if (!allowed) {
    return errorResponse(
      429,
      "quota_exceeded",
      `Daily quota of ${quota.limit} requests exhausted for this key. ` +
        `Resets at ${quota.resetsAt}. Bulk data is CC0 and unmetered if you need volume.`,
      {
        limit: quota.limit,
        used: quota.used,
        resets_at: quota.resetsAt,
        retry_after_seconds: quota.retryAfterSeconds,
      },
      { "retry-after": String(quota.retryAfterSeconds), ...quotaHeaders(quota) },
    );
  }

  const response = await handler({
    principal: auth.principal,
    env: deps.env,
    store: deps.store,
    now: deps.now,
  });

  // Headers are attached here rather than in each handler, so no route can
  // return a metered response that lies about (or omits) the remaining quota.
  const withHeaders = new Response(response.body, response);
  for (const [name, value] of Object.entries(quotaHeaders(quota))) {
    withHeaders.headers.set(name, value);
  }
  return withHeaders;
}
