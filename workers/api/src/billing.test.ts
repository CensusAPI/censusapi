/**
 * Billing tests. Every Stripe interaction here is mocked: `stripeClient` is
 * driven through an injected `fetch` (so the real request construction —
 * form encoding, auth header, idempotency key — is the thing under test), and
 * webhook signatures are produced with an independent HMAC implementation rather
 * than by calling the verifier's own helper. No test makes a network call.
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  WEBHOOK_TOLERANCE_SECONDS,
  handleCreateCheckoutSession,
  handleStripeWebhook,
  parseSignatureHeader,
  stripeClient,
  verifyStripeSignature,
} from "./billing.ts";
import type { Principal } from "./auth.ts";
import type { Env } from "./env.ts";
import type { Account } from "./store.ts";
import { memoryStore } from "./store.ts";
import { fakeEnv } from "./testing/fakes.ts";

const NOW = new Date("2026-08-01T12:00:00.000Z");
const WEBHOOK_SECRET = "whsec_test_secret";

const PRINCIPAL: Principal = {
  accountId: "acct_1",
  email: "ada@example.com",
  tier: "free",
  keyHash: "a".repeat(64),
  keyPrefix: "csk_live_abc123…",
};

const ACCOUNT: Account = {
  id: "acct_1",
  email: "ada@example.com",
  tier: "free",
  stripeCustomerId: null,
  stripeSubscriptionId: null,
};

function billingEnv(overrides: Partial<Env> = {}): Env {
  return fakeEnv({
    BILLING_ENABLED: "true",
    STRIPE_SECRET_KEY: "sk_test_123",
    STRIPE_PRICE_ID: "price_123",
    STRIPE_WEBHOOK_SECRET: WEBHOOK_SECRET,
    ...overrides,
  });
}

/** Independent HMAC-SHA256, so the verifier is not tested against itself. */
async function signPayload(payload: string, timestamp: number, secret = WEBHOOK_SECRET) {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const mac = await crypto.subtle.sign(
    "HMAC",
    key,
    new TextEncoder().encode(`${timestamp}.${payload}`),
  );
  const hex = [...new Uint8Array(mac)].map((b) => b.toString(16).padStart(2, "0")).join("");
  return `t=${timestamp},v1=${hex}`;
}

function checkoutRequest(): Request {
  return new Request("https://censusapi.org/v1/billing/checkout", { method: "POST" });
}

function webhookRequest(payload: string, signature: string | null): Request {
  return new Request("https://censusapi.org/v1/billing/webhook", {
    method: "POST",
    headers: signature ? { "stripe-signature": signature } : {},
    body: payload,
  });
}

async function errorOf(response: Response): Promise<Record<string, unknown>> {
  const body = (await response.json()) as { error: Record<string, unknown> };
  return body.error;
}

/* ------------------------------ the flag --------------------------------- */

test("with BILLING_ENABLED unset both billing routes are unreachable", async () => {
  const env = fakeEnv(); // no BILLING_ENABLED at all — the shipped default
  const store = memoryStore({ accounts: [ACCOUNT] });

  const checkout = await handleCreateCheckoutSession(checkoutRequest(), {
    env,
    principal: PRINCIPAL,
    store,
  });
  assert.equal(checkout.status, 503);
  assert.equal((await errorOf(checkout)).code, "billing_disabled");

  const webhook = await handleStripeWebhook(
    webhookRequest("{}", await signPayload("{}", 1_785_000_000)),
    { env, store, now: NOW },
  );
  assert.equal(webhook.status, 503);
  assert.equal((await errorOf(webhook)).code, "billing_disabled");

  assert.equal(store.accounts()[0].tier, "free", "a disabled webhook must change nothing");
});

test('only the exact string "true" enables billing', async () => {
  const store = memoryStore({ accounts: [ACCOUNT] });
  for (const value of ["false", "1", "TRUE", "yes", ""]) {
    const response = await handleCreateCheckoutSession(checkoutRequest(), {
      env: billingEnv({ BILLING_ENABLED: value }),
      principal: PRINCIPAL,
      store,
    });
    assert.equal(response.status, 503, `BILLING_ENABLED=${JSON.stringify(value)}`);
    assert.equal((await errorOf(response)).code, "billing_disabled");
  }
});

test("enabled but missing secrets is a distinct 503", async () => {
  const store = memoryStore({ accounts: [ACCOUNT] });
  const halfConfigured: Partial<Env>[] = [
    { STRIPE_SECRET_KEY: undefined },
    { STRIPE_PRICE_ID: undefined },
  ];
  for (const missing of halfConfigured) {
    const response = await handleCreateCheckoutSession(checkoutRequest(), {
      env: billingEnv(missing),
      principal: PRINCIPAL,
      store,
    });
    assert.equal(response.status, 503);
    assert.equal((await errorOf(response)).code, "billing_unconfigured");
  }

  const webhook = await handleStripeWebhook(webhookRequest("{}", "t=1,v1=x"), {
    env: billingEnv({ STRIPE_WEBHOOK_SECRET: undefined }),
    store,
    now: NOW,
  });
  assert.equal(webhook.status, 503);
  assert.equal((await errorOf(webhook)).code, "billing_unconfigured");
});

/* --------------------------- checkout sessions ---------------------------- */

test("stripeClient posts a correctly formed Checkout session request", async () => {
  const calls: Array<{ url: string; init: RequestInit }> = [];
  const client = stripeClient({
    secretKey: "sk_test_123",
    idempotencyKey: () => "idem_fixed",
    fetchImpl: async (url, init) => {
      calls.push({ url, init: init ?? {} });
      return new Response(JSON.stringify({ id: "cs_test_1", url: "https://checkout.example/x" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    },
  });

  const session = await client.createCheckoutSession({
    priceId: "price_123",
    accountId: "acct_1",
    email: "ada@example.com",
    successUrl: "https://censusapi.org/account?upgrade=success",
    cancelUrl: "https://censusapi.org/account?upgrade=cancelled",
  });

  assert.deepEqual(session, { id: "cs_test_1", url: "https://checkout.example/x" });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "https://api.stripe.com/v1/checkout/sessions");
  assert.equal(calls[0].init.method, "POST");

  const headers = calls[0].init.headers as Record<string, string>;
  assert.equal(headers.authorization, "Bearer sk_test_123");
  assert.equal(headers["content-type"], "application/x-www-form-urlencoded");
  assert.equal(headers["idempotency-key"], "idem_fixed");

  const body = new URLSearchParams(String(calls[0].init.body));
  assert.equal(body.get("mode"), "subscription");
  assert.equal(body.get("line_items[0][price]"), "price_123");
  assert.equal(body.get("line_items[0][quantity]"), "1");
  assert.equal(body.get("client_reference_id"), "acct_1");
  assert.equal(body.get("metadata[account_id]"), "acct_1");
  assert.equal(body.get("customer_email"), "ada@example.com");
  assert.equal(body.get("customer"), null, "no customer id yet, so the field is omitted");
  assert.equal(body.get("success_url"), "https://censusapi.org/account?upgrade=success");
});

test("an existing Stripe customer is reused instead of emailed", async () => {
  let body = "";
  const client = stripeClient({
    secretKey: "sk_test_123",
    fetchImpl: async (_url, init) => {
      body = String(init?.body);
      return new Response(JSON.stringify({ id: "cs_2", url: "https://checkout.example/y" }));
    },
  });
  await client.createCheckoutSession({
    priceId: "price_123",
    accountId: "acct_1",
    email: "ada@example.com",
    customerId: "cus_existing",
    successUrl: "https://x/s",
    cancelUrl: "https://x/c",
  });
  const params = new URLSearchParams(body);
  assert.equal(params.get("customer"), "cus_existing");
  assert.equal(params.get("customer_email"), null, "Stripe rejects both together");
});

test("a Stripe error surfaces as 502, not a crash", async () => {
  const store = memoryStore({ accounts: [ACCOUNT] });
  const response = await handleCreateCheckoutSession(checkoutRequest(), {
    env: billingEnv(),
    principal: PRINCIPAL,
    store,
    stripe: {
      createCheckoutSession: async () => {
        throw new Error("Stripe checkout session creation failed: No such price");
      },
    },
  });
  assert.equal(response.status, 502);
  const error = await errorOf(response);
  assert.equal(error.code, "stripe_error");
  assert.match(String(error.message), /No such price/);
});

test("stripeClient rejects a non-2xx or malformed Stripe response", async () => {
  const client = stripeClient({
    secretKey: "sk_test_123",
    fetchImpl: async () =>
      new Response(JSON.stringify({ error: { message: "No such price: price_123" } }), {
        status: 400,
      }),
  });
  await assert.rejects(
    client.createCheckoutSession({
      priceId: "price_123",
      accountId: "acct_1",
      email: "ada@example.com",
      successUrl: "https://x/s",
      cancelUrl: "https://x/c",
    }),
    /No such price/,
  );
});

test("checkout returns the session URL and derives redirects from the request origin", async () => {
  const store = memoryStore({ accounts: [ACCOUNT] });
  const seen: Array<{ successUrl: string; cancelUrl: string; accountId: string }> = [];

  const response = await handleCreateCheckoutSession(
    new Request("https://censusapi.example/v1/billing/checkout", { method: "POST" }),
    {
      env: billingEnv(),
      principal: PRINCIPAL,
      store,
      stripe: {
        createCheckoutSession: async (params) => {
          seen.push(params);
          return { id: "cs_3", url: "https://checkout.stripe.com/c/pay/cs_3" };
        },
      },
    },
  );

  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {
    checkout_url: "https://checkout.stripe.com/c/pay/cs_3",
    session_id: "cs_3",
  });
  assert.equal(seen.length, 1);
  assert.equal(seen[0].accountId, "acct_1");
  assert.equal(seen[0].successUrl, "https://censusapi.example/account?upgrade=success");
  assert.equal(seen[0].cancelUrl, "https://censusapi.example/account?upgrade=cancelled");
});

test("an already-paid account cannot start a second checkout", async () => {
  const store = memoryStore({ accounts: [{ ...ACCOUNT, tier: "paid" }] });
  const response = await handleCreateCheckoutSession(checkoutRequest(), {
    env: billingEnv(),
    principal: { ...PRINCIPAL, tier: "paid" },
    store,
    stripe: {
      createCheckoutSession: async () => {
        throw new Error("must not be called");
      },
    },
  });
  assert.equal(response.status, 409);
  assert.equal((await errorOf(response)).code, "already_paid");
});

/* --------------------------- signature verification ---------------------- */

test("parseSignatureHeader handles rotation (multiple v1) and junk", () => {
  assert.deepEqual(parseSignatureHeader("t=123,v1=aa,v1=bb"), { timestamp: 123, v1: ["aa", "bb"] });
  assert.deepEqual(parseSignatureHeader("t=123,v0=zz"), { timestamp: 123, v1: [] });
  assert.deepEqual(parseSignatureHeader("nonsense"), { timestamp: null, v1: [] });
  assert.deepEqual(parseSignatureHeader("t=abc,v1=aa"), { timestamp: null, v1: ["aa"] });
});

test("verifyStripeSignature accepts a genuine signature", async () => {
  const payload = JSON.stringify({ id: "evt_1", type: "ping" });
  const ts = Math.floor(NOW.getTime() / 1000);
  const result = await verifyStripeSignature({
    payload,
    header: await signPayload(payload, ts),
    secret: WEBHOOK_SECRET,
    now: NOW,
  });
  assert.deepEqual(result, { ok: true });
});

test("verifyStripeSignature rejects tampering, wrong secrets, staleness, and junk", async () => {
  const payload = JSON.stringify({ id: "evt_1", type: "ping" });
  const ts = Math.floor(NOW.getTime() / 1000);
  const good = await signPayload(payload, ts);

  const cases: Array<[string, Awaited<ReturnType<typeof verifyStripeSignature>>]> = [];

  cases.push([
    "tampered body",
    await verifyStripeSignature({
      payload: payload.replace("ping", "pong"),
      header: good,
      secret: WEBHOOK_SECRET,
      now: NOW,
    }),
  ]);
  cases.push([
    "wrong secret",
    await verifyStripeSignature({ payload, header: good, secret: "whsec_other", now: NOW }),
  ]);
  for (const [label, result] of cases) {
    assert.deepEqual(result, { ok: false, reason: "signature_mismatch" }, label);
  }

  assert.deepEqual(
    await verifyStripeSignature({ payload, header: null, secret: WEBHOOK_SECRET, now: NOW }),
    { ok: false, reason: "missing_signature" },
  );
  assert.deepEqual(
    await verifyStripeSignature({ payload, header: "garbage", secret: WEBHOOK_SECRET, now: NOW }),
    { ok: false, reason: "malformed_signature" },
  );

  // Replay: a signature that was valid an hour ago is refused now.
  const stale = await signPayload(payload, ts - WEBHOOK_TOLERANCE_SECONDS - 1);
  assert.deepEqual(
    await verifyStripeSignature({ payload, header: stale, secret: WEBHOOK_SECRET, now: NOW }),
    { ok: false, reason: "timestamp_out_of_tolerance" },
  );
  // …and a signature from the future is refused too (clock-skew abuse).
  const future = await signPayload(payload, ts + WEBHOOK_TOLERANCE_SECONDS + 1);
  assert.deepEqual(
    await verifyStripeSignature({ payload, header: future, secret: WEBHOOK_SECRET, now: NOW }),
    { ok: false, reason: "timestamp_out_of_tolerance" },
  );
  // Inside the window is fine.
  const recent = await signPayload(payload, ts - WEBHOOK_TOLERANCE_SECONDS + 5);
  assert.deepEqual(
    await verifyStripeSignature({ payload, header: recent, secret: WEBHOOK_SECRET, now: NOW }),
    { ok: true },
  );
});

test("a rotated secret still verifies when either v1 matches", async () => {
  const payload = JSON.stringify({ id: "evt_1" });
  const ts = Math.floor(NOW.getTime() / 1000);
  const oldSig = (await signPayload(payload, ts, "whsec_old")).split("v1=")[1];
  const newSig = (await signPayload(payload, ts, WEBHOOK_SECRET)).split("v1=")[1];
  const result = await verifyStripeSignature({
    payload,
    header: `t=${ts},v1=${oldSig},v1=${newSig}`,
    secret: WEBHOOK_SECRET,
    now: NOW,
  });
  assert.deepEqual(result, { ok: true });
});

/* ------------------------------ webhook events --------------------------- */

async function postEvent(
  event: unknown,
  store = memoryStore({ accounts: [ACCOUNT] }),
  options: { signature?: string; now?: Date } = {},
) {
  const payload = JSON.stringify(event);
  const now = options.now ?? NOW;
  const signature =
    options.signature ?? (await signPayload(payload, Math.floor(now.getTime() / 1000)));
  const response = await handleStripeWebhook(webhookRequest(payload, signature), {
    env: billingEnv(),
    store,
    now,
  });
  return { response, store };
}

test("an unsigned or badly signed webhook is a 400 and changes nothing", async () => {
  const { response, store } = await postEvent(
    {
      id: "evt_1",
      type: "checkout.session.completed",
      data: { object: { client_reference_id: "acct_1", customer: "cus_1", subscription: "sub_1" } },
    },
    memoryStore({ accounts: [ACCOUNT] }),
    { signature: "t=1785000000,v1=deadbeef" },
  );
  assert.equal(response.status, 400);
  assert.equal(store.accounts()[0].tier, "free", "an unverified event must never upgrade a tier");
});

test("checkout.session.completed upgrades the account and records Stripe ids", async () => {
  const { response, store } = await postEvent({
    id: "evt_2",
    type: "checkout.session.completed",
    data: { object: { client_reference_id: "acct_1", customer: "cus_1", subscription: "sub_1" } },
  });

  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {
    received: true,
    handled: true,
    event_type: "checkout.session.completed",
    tier: "paid",
  });
  const account = store.accounts()[0];
  assert.equal(account.tier, "paid");
  assert.equal(account.stripeCustomerId, "cus_1");
  assert.equal(account.stripeSubscriptionId, "sub_1");
});

test("checkout.session.completed falls back to metadata.account_id", async () => {
  const { response, store } = await postEvent({
    id: "evt_3",
    type: "checkout.session.completed",
    data: { object: { metadata: { account_id: "acct_1" }, customer: "cus_9" } },
  });
  assert.equal(response.status, 200);
  assert.equal(store.accounts()[0].tier, "paid");
});

test("a session with no account reference is acknowledged but not applied", async () => {
  const { response, store } = await postEvent({
    id: "evt_4",
    type: "checkout.session.completed",
    data: { object: { customer: "cus_unknown" } },
  });
  assert.equal(response.status, 200, "never 4xx a signed event — Stripe would retry for days");
  assert.equal(((await response.json()) as { handled: boolean }).handled, false);
  assert.equal(store.accounts()[0].tier, "free");
});

test("customer.subscription.deleted downgrades the matching account", async () => {
  const store = memoryStore({
    accounts: [{ ...ACCOUNT, tier: "paid", stripeCustomerId: "cus_1", stripeSubscriptionId: "sub_1" }],
  });
  const { response } = await postEvent(
    {
      id: "evt_5",
      type: "customer.subscription.deleted",
      data: { object: { id: "sub_1", customer: "cus_1", status: "canceled" } },
    },
    store,
  );
  assert.equal(response.status, 200);
  assert.equal(((await response.json()) as { tier: string }).tier, "free");
  assert.equal(store.accounts()[0].tier, "free");
});

test("customer.subscription.updated maps status to tier", async () => {
  for (const [status, expected] of [
    ["active", "paid"],
    ["trialing", "paid"],
    // Dunning: Stripe is still retrying the charge, so access is kept.
    ["past_due", "paid"],
    ["canceled", "free"],
    ["unpaid", "free"],
    ["incomplete_expired", "free"],
  ] as const) {
    const store = memoryStore({
      accounts: [{ ...ACCOUNT, tier: "paid", stripeCustomerId: "cus_1" }],
    });
    const { response } = await postEvent(
      {
        id: "evt_6",
        type: "customer.subscription.updated",
        data: { object: { id: "sub_1", customer: "cus_1", status } },
      },
      store,
    );
    assert.equal(response.status, 200, status);
    assert.equal(store.accounts()[0].tier, expected, `status ${status}`);
    assert.equal(store.accounts()[0].stripeSubscriptionId, "sub_1");
  }
});

test("an event type we do not handle is acknowledged with 200", async () => {
  const { response, store } = await postEvent({
    id: "evt_7",
    type: "invoice.payment_succeeded",
    data: { object: { customer: "cus_1" } },
  });
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {
    received: true,
    handled: false,
    event_type: "invoice.payment_succeeded",
    tier: null,
  });
  assert.equal(store.accounts()[0].tier, "free");
});

test("a signed but non-JSON body is a 400", async () => {
  const payload = "not json";
  const response = await handleStripeWebhook(
    webhookRequest(payload, await signPayload(payload, Math.floor(NOW.getTime() / 1000))),
    { env: billingEnv(), store: memoryStore({ accounts: [ACCOUNT] }), now: NOW },
  );
  assert.equal(response.status, 400);
  assert.equal((await errorOf(response)).code, "invalid_json");
});
