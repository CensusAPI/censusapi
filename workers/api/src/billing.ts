/**
 * Stripe billing, behind the `BILLING_ENABLED` flag.
 *
 * WHY NO STRIPE SDK: the Stripe Node SDK is a large dependency built around
 * Node's http stack, and everything needed here is two form-encoded POSTs and an
 * HMAC check. A ~100-line `fetch` client keeps the Worker bundle small, keeps
 * `fetch` injectable (so the tests below drive the real code paths against a
 * mock instead of the network), and removes an npm supply-chain surface from the
 * one module that touches money. If subscription management grows past this,
 * revisit — and say so here.
 *
 * FLAG SEMANTICS: with `BILLING_ENABLED` unset or not exactly `"true"`, both
 * routes answer 503 before reading any credential. That is what lets the Worker
 * ship and run today, with the billing code present, reviewed, and unit-tested,
 * while no Stripe account exists. Turning it on is an operator step that also
 * needs the STRIPE_* secrets — see docs/cloudflare.md.
 */
import type { Env, Tier } from "./env.ts";
import { billingEnabled } from "./env.ts";
import { errorResponse, jsonResponse } from "./http.ts";
import type { AccountStore } from "./store.ts";
import type { Principal } from "./auth.ts";

const STRIPE_API_BASE = "https://api.stripe.com/v1";

/** Stripe rejects timestamps outside its own replay window; mirror the documented 5 minutes. */
export const WEBHOOK_TOLERANCE_SECONDS = 300;

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface CheckoutSession {
  id: string;
  url: string;
}

export interface StripeClient {
  createCheckoutSession(params: {
    priceId: string;
    accountId: string;
    email: string;
    successUrl: string;
    cancelUrl: string;
    customerId?: string | null;
  }): Promise<CheckoutSession>;
}

/** Flatten nested params into Stripe's bracket form (`line_items[0][price]`). */
function formEncode(params: Record<string, string | number | undefined | null>): string {
  const body = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null) continue;
    body.set(key, String(value));
  }
  return body.toString();
}

export function stripeClient(options: {
  secretKey: string;
  fetchImpl?: FetchLike;
  idempotencyKey?: () => string;
}): StripeClient {
  const doFetch: FetchLike = options.fetchImpl ?? ((input, init) => fetch(input, init));
  const newIdempotencyKey = options.idempotencyKey ?? (() => crypto.randomUUID());

  return {
    async createCheckoutSession(params) {
      const response = await doFetch(`${STRIPE_API_BASE}/checkout/sessions`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${options.secretKey}`,
          "content-type": "application/x-www-form-urlencoded",
          // Guards against a double-click or a Worker retry creating two
          // subscriptions for the same upgrade attempt.
          "idempotency-key": newIdempotencyKey(),
        },
        body: formEncode({
          mode: "subscription",
          "line_items[0][price]": params.priceId,
          "line_items[0][quantity]": 1,
          success_url: params.successUrl,
          cancel_url: params.cancelUrl,
          // How the webhook maps a completed session back to our account
          // without trusting anything client-supplied.
          client_reference_id: params.accountId,
          customer: params.customerId ?? undefined,
          // Stripe rejects customer_email together with customer.
          customer_email: params.customerId ? undefined : params.email,
          "metadata[account_id]": params.accountId,
        }),
      });

      const payload = (await response.json().catch(() => null)) as
        | { id?: string; url?: string; error?: { message?: string } }
        | null;

      if (!response.ok || !payload?.id || !payload?.url) {
        const detail = payload?.error?.message ?? `HTTP ${response.status}`;
        throw new Error(`Stripe checkout session creation failed: ${detail}`);
      }
      return { id: payload.id, url: payload.url };
    },
  };
}

/* -------------------------------------------------------------------------- */
/* POST /v1/billing/checkout                                                  */
/* -------------------------------------------------------------------------- */

export interface CheckoutDeps {
  env: Env;
  principal: Principal;
  store: AccountStore;
  /** Injected in tests; built from `env.STRIPE_SECRET_KEY` in production. */
  stripe?: StripeClient;
  fetchImpl?: FetchLike;
}

function billingDisabledResponse(): Response {
  return errorResponse(
    503,
    "billing_disabled",
    "Paid tiers are not live yet. The free tier is the only tier, and bulk data is CC0 " +
      "and unmetered — see https://censusapi.org/data.",
    {},
    { "retry-after": "86400" },
  );
}

/**
 * Start a Stripe Checkout session for the authenticated account.
 *
 * 503 `billing_disabled` when the flag is off (the default), 503
 * `billing_unconfigured` when the flag is on but a secret is missing — a
 * distinct code, because "we haven't launched" and "the operator half-finished
 * the setup" need different responses from whoever is reading the logs.
 */
export async function handleCreateCheckoutSession(
  request: Request,
  deps: CheckoutDeps,
): Promise<Response> {
  if (!billingEnabled(deps.env)) return billingDisabledResponse();

  const priceId = deps.env.STRIPE_PRICE_ID;
  const secretKey = deps.env.STRIPE_SECRET_KEY;
  if (!secretKey || !priceId) {
    return errorResponse(
      503,
      "billing_unconfigured",
      "Billing is enabled but not fully configured on the server.",
    );
  }

  if (deps.principal.tier === "paid") {
    return errorResponse(409, "already_paid", "This account is already on the paid tier.");
  }

  // Reuse the Stripe customer if this account has upgraded before, so a
  // re-subscribe does not create a duplicate customer record.
  const account = await deps.store.findAccountById(deps.principal.accountId);
  const origin = new URL(request.url).origin;
  const stripe =
    deps.stripe ?? stripeClient({ secretKey, fetchImpl: deps.fetchImpl });

  let session: CheckoutSession;
  try {
    session = await stripe.createCheckoutSession({
      priceId,
      accountId: deps.principal.accountId,
      email: deps.principal.email,
      customerId: account?.stripeCustomerId ?? null,
      successUrl: `${origin}/account?upgrade=success`,
      cancelUrl: `${origin}/account?upgrade=cancelled`,
    });
  } catch (error) {
    return errorResponse(502, "stripe_error", (error as Error).message);
  }

  return jsonResponse({ checkout_url: session.url, session_id: session.id });
}

/* -------------------------------------------------------------------------- */
/* Webhook signature verification                                             */
/* -------------------------------------------------------------------------- */

/** Parsed `Stripe-Signature` header: `t=<unix>,v1=<hex>[,v1=<hex>…]`. */
export function parseSignatureHeader(header: string): { timestamp: number | null; v1: string[] } {
  let timestamp: number | null = null;
  const v1: string[] = [];
  for (const part of header.split(",")) {
    const [key, value] = part.split("=", 2);
    if (!key || value === undefined) continue;
    if (key.trim() === "t") {
      const parsed = Number.parseInt(value, 10);
      timestamp = Number.isFinite(parsed) ? parsed : null;
    } else if (key.trim() === "v1") {
      // More than one v1 appears during a signing-secret rotation; any match wins.
      v1.push(value.trim());
    }
  }
  return { timestamp, v1 };
}

async function hmacSha256Hex(secret: string, message: string): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(message));
  return [...new Uint8Array(signature)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Length-independent, branch-free-ish comparison. Prevents leaking the expected
 * signature one byte at a time through response timing. */
function timingSafeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

export type SignatureFailure =
  | "missing_signature"
  | "malformed_signature"
  | "timestamp_out_of_tolerance"
  | "signature_mismatch";

/**
 * Verify Stripe's `v1` signature scheme: HMAC-SHA256 over `<t>.<raw body>` with
 * the endpoint signing secret, plus a replay window on `t`.
 *
 * The RAW body text must be passed — re-serialising the parsed JSON changes
 * bytes and breaks the HMAC. This is the most common way webhook verification is
 * silently wrong, so the caller reads text once and parses afterwards.
 */
export async function verifyStripeSignature(args: {
  payload: string;
  header: string | null;
  secret: string;
  now: Date;
  toleranceSeconds?: number;
}): Promise<{ ok: true } | { ok: false; reason: SignatureFailure }> {
  if (!args.header) return { ok: false, reason: "missing_signature" };

  const { timestamp, v1 } = parseSignatureHeader(args.header);
  if (timestamp === null || v1.length === 0) return { ok: false, reason: "malformed_signature" };

  const tolerance = args.toleranceSeconds ?? WEBHOOK_TOLERANCE_SECONDS;
  const skew = Math.abs(Math.floor(args.now.getTime() / 1000) - timestamp);
  if (skew > tolerance) return { ok: false, reason: "timestamp_out_of_tolerance" };

  const expected = await hmacSha256Hex(args.secret, `${timestamp}.${args.payload}`);
  return v1.some((candidate) => timingSafeEqual(candidate, expected))
    ? { ok: true }
    : { ok: false, reason: "signature_mismatch" };
}

/* -------------------------------------------------------------------------- */
/* POST /v1/billing/webhook                                                   */
/* -------------------------------------------------------------------------- */

interface StripeEvent {
  id?: string;
  type?: string;
  data?: { object?: Record<string, unknown> };
}

/** Subscription statuses that mean "keep the paid tier". */
const PAID_STATUSES = new Set(["active", "trialing", "past_due"]);

function stringOrNull(value: unknown): string | null {
  return typeof value === "string" && value !== "" ? value : null;
}

export interface WebhookDeps {
  env: Env;
  store: AccountStore;
  now: Date;
  toleranceSeconds?: number;
}

/**
 * Handle a Stripe webhook.
 *
 * Deliberate response policy: an event we do not care about gets **200
 * `handled: false`**, never a 4xx. Stripe retries non-2xx for days and
 * eventually disables the endpoint, so answering "unknown event type" with an
 * error would turn an event we chose to ignore into an outage of the events we
 * do care about. Only a signature failure is a 400.
 */
export async function handleStripeWebhook(request: Request, deps: WebhookDeps): Promise<Response> {
  if (!billingEnabled(deps.env)) return billingDisabledResponse();

  const secret = deps.env.STRIPE_WEBHOOK_SECRET;
  if (!secret) {
    return errorResponse(
      503,
      "billing_unconfigured",
      "Billing is enabled but no webhook signing secret is configured.",
    );
  }

  // Read the raw text BEFORE parsing — the signature covers these exact bytes.
  const payload = await request.text();
  const verified = await verifyStripeSignature({
    payload,
    header: request.headers.get("stripe-signature"),
    secret,
    now: deps.now,
    toleranceSeconds: deps.toleranceSeconds,
  });
  if (!verified.ok) {
    return errorResponse(400, verified.reason, "Webhook signature verification failed.");
  }

  let event: StripeEvent;
  try {
    event = JSON.parse(payload) as StripeEvent;
  } catch {
    return errorResponse(400, "invalid_json", "Webhook body is not valid JSON.");
  }

  const object = event.data?.object ?? {};
  let handled = false;
  let tier: Tier | null = null;

  switch (event.type) {
    case "checkout.session.completed": {
      // client_reference_id is what we set when creating the session, so the
      // mapping back to an account never trusts client-supplied data.
      const accountId =
        stringOrNull(object.client_reference_id) ??
        stringOrNull((object.metadata as Record<string, unknown> | undefined)?.account_id);
      if (accountId) {
        await deps.store.setTier(accountId, "paid", {
          customerId: stringOrNull(object.customer),
          subscriptionId: stringOrNull(object.subscription),
        });
        handled = true;
        tier = "paid";
      }
      break;
    }

    case "customer.subscription.deleted": {
      const account = await accountForSubscriptionEvent(deps.store, object);
      if (account) {
        await deps.store.setTier(account.id, "free");
        handled = true;
        tier = "free";
      }
      break;
    }

    case "customer.subscription.updated": {
      const account = await accountForSubscriptionEvent(deps.store, object);
      const status = stringOrNull(object.status);
      if (account && status) {
        // `past_due` deliberately keeps access: Stripe is still retrying the
        // charge, and cutting a paying customer off mid-dunning is worse than
        // serving a few extra days.
        tier = PAID_STATUSES.has(status) ? "paid" : "free";
        await deps.store.setTier(account.id, tier, {
          subscriptionId: stringOrNull(object.id),
        });
        handled = true;
      }
      break;
    }

    default:
      break;
  }

  return jsonResponse({
    received: true,
    handled,
    event_type: event.type ?? null,
    tier,
  });
}

/**
 * Resolve the account a subscription event belongs to.
 *
 * Primary path is the Stripe customer id we stored at checkout. The metadata
 * fallback covers the ordering hazard where a subscription event arrives before
 * (or instead of) the `checkout.session.completed` that would have recorded the
 * customer id — Stripe does not guarantee event order.
 */
async function accountForSubscriptionEvent(store: AccountStore, object: Record<string, unknown>) {
  const customerId = stringOrNull(object.customer);
  if (customerId) {
    const byCustomer = await store.findAccountByStripeCustomerId(customerId);
    if (byCustomer) return byCustomer;
  }
  const accountId = stringOrNull(
    (object.metadata as Record<string, unknown> | undefined)?.account_id,
  );
  return accountId ? await store.findAccountById(accountId) : null;
}
