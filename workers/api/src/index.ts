/**
 * Worker entry point for the censusapi Cloudflare project.
 *
 * ROUTING (the thing that is easy to break — see docs/cloudflare.md "Serving the
 * website"): Cloudflare matches STATIC ASSETS FIRST. A request matching a file in
 * site/dist is served by the assets handler and never reaches this Worker; only
 * unmatched paths arrive here, and this Worker's response is FINAL. Therefore:
 *
 *   - Every new route MUST be registered ABOVE the final
 *     `return env.ASSETS.fetch(request)`.
 *   - That final line MUST stay. It is what applies
 *     `not_found_handling: "single-page-application"` to client routes like
 *     /data, /api, and /account. Returning a bare 404 here instead would 404
 *     every direct hit, refresh, and bookmark of a client route — while in-app
 *     navigation kept working, which makes the bug easy to miss in a browser.
 *
 * SURFACE (issue #11): keys, metering, and billing. There is intentionally no
 * search endpoint: there are no transcriptions to search yet (DESIGN.md §6
 * phasing), and inventing one would be the exact overclaiming this project
 * refuses to do. `GET /v1/ping` exists so the metered path is real and
 * exercisable end to end before search arrives; when search lands it goes
 * through the same `withMetering` wrapper and inherits the quota by construction.
 *
 *   GET  /healthz               unmetered, no key — deployment liveness
 *   POST /v1/keys               unmetered, no key — issue a key for an email
 *   GET  /v1/usage              key required, NOT metered — today's usage
 *   GET  /v1/ping               key required, METERED — costs one request
 *   POST /v1/billing/checkout   key required, flag-gated — Stripe Checkout URL
 *   POST /v1/billing/webhook    Stripe-signed, flag-gated — tier upgrades
 *   /v1/*                       JSON 404 (an API client must never get the HTML shell)
 *   everything else             the SPA, via env.ASSETS.fetch()
 */
import { authenticate, withMetering } from "./auth.ts";
import { handleCreateCheckoutSession, handleStripeWebhook } from "./billing.ts";
import type { Env } from "./env.ts";
import { TIER_DAILY_QUOTA, billingEnabled } from "./env.ts";
import { errorResponse, jsonResponse, methodNotAllowed } from "./http.ts";
import { clientIpOf, handleIssueKey } from "./keys.ts";
import { readUsage } from "./metering.ts";
import type { AccountStore } from "./store.ts";
import { d1Store } from "./store.ts";

export type { Env };

/**
 * Per-request dependencies. Everything the routes touch is injected here so the
 * whole surface can be driven in tests with in-memory fakes and a frozen clock —
 * `fetch()` at the bottom is the only place that binds them to real infrastructure.
 */
export interface RouterDeps {
  env: Env;
  store: AccountStore;
  kv: KVNamespace;
  now: Date;
}

export async function route(request: Request, deps: RouterDeps): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname;
  const method = request.method.toUpperCase();

  if (path === "/healthz") {
    if (method !== "GET" && method !== "HEAD") return methodNotAllowed(["GET", "HEAD"]);
    return jsonResponse({
      status: "ok",
      service: "censusapi",
      phase: "0",
      billing_enabled: billingEnabled(deps.env),
    });
  }

  if (path === "/v1/keys") {
    if (method !== "POST") return methodNotAllowed(["POST"]);
    return handleIssueKey(request, {
      store: deps.store,
      kv: deps.kv,
      now: deps.now,
      clientIp: clientIpOf(request),
    });
  }

  if (path === "/v1/usage") {
    if (method !== "GET") return methodNotAllowed(["GET"]);
    // Deliberately NOT metered: checking your remaining quota must not consume
    // it, or the account page would spend a user's allowance just by loading.
    const auth = await authenticate(request, deps.store);
    if (!auth.ok) return auth.response;
    const quota = await readUsage(deps.kv, auth.principal.keyHash, auth.principal.tier, deps.now);
    return jsonResponse({
      key_prefix: auth.principal.keyPrefix,
      email: auth.principal.email,
      tier: quota.tier,
      day: quota.day,
      limit: quota.limit,
      used: quota.used,
      remaining: quota.remaining,
      resets_at: quota.resetsAt,
      billing_enabled: billingEnabled(deps.env),
      tier_quotas: TIER_DAILY_QUOTA,
    });
  }

  if (path === "/v1/ping") {
    if (method !== "GET") return methodNotAllowed(["GET"]);
    return withMetering(request, deps, ({ principal, now }) =>
      jsonResponse({
        pong: true,
        tier: principal.tier,
        key_prefix: principal.keyPrefix,
        at: now.toISOString(),
        note:
          "This endpoint exists to exercise metering: it counts against your daily quota " +
          "exactly like a real query will. See the X-RateLimit-* headers.",
      }),
    );
  }

  if (path === "/v1/billing/checkout") {
    if (method !== "POST") return methodNotAllowed(["POST"]);
    // Authenticated but NOT metered: being rate-limited out of paying us money
    // would be a self-inflicted wound.
    const auth = await authenticate(request, deps.store);
    if (!auth.ok) return auth.response;
    return handleCreateCheckoutSession(request, {
      env: deps.env,
      principal: auth.principal,
      store: deps.store,
    });
  }

  if (path === "/v1/billing/webhook") {
    if (method !== "POST") return methodNotAllowed(["POST"]);
    // No API key here: the caller is Stripe, authenticated by its HMAC signature.
    return handleStripeWebhook(request, {
      env: deps.env,
      store: deps.store,
      now: deps.now,
    });
  }

  if (path === "/v1" || path.startsWith("/v1/")) {
    return errorResponse(
      404,
      "not_found",
      `No such endpoint: ${method} ${path}. See https://censusapi.org/api for what exists.`,
    );
  }

  // Not a Worker route: hand the request back to the static-assets handler so
  // the SPA shell (and `not_found_handling`) applies. NEW ROUTES GO ABOVE THIS
  // LINE — never below it, and never replacing it. See the header comment.
  return deps.env.ASSETS.fetch(request);
}

export default {
  fetch(request: Request, env: Env): Promise<Response> {
    return route(request, {
      env,
      store: d1Store(env.CENSUS_DB),
      kv: env.API_METERING,
      now: new Date(),
    });
  },
};
