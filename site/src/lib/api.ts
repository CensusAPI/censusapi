/**
 * Browser client for the censusapi Worker (`workers/api/src/`).
 *
 * Same-origin by design: the SPA and the API are served by the SAME Worker
 * (wrangler.jsonc `assets` + `main`), so relative paths work and no CORS headers
 * are needed. Nothing here talks to a third-party host.
 *
 * Key handling posture, stated plainly because it is a real trade-off: the raw
 * key is kept in `localStorage`. It has to be — the browser needs it to call the
 * API on the user's behalf, and the server cannot return it a second time (only
 * its hash is stored, see docs/api-billing.md). The mitigations are that it is
 * displayed masked, that revealing it is an explicit action, and that "Forget
 * this key" removes it locally. This is the same posture as any dashboard that
 * shows you an API token.
 */

/** Machine-readable error envelope every /v1 route returns. */
export interface ApiError {
  code: string;
  message: string;
  [key: string]: unknown;
}

export type ApiResult<T> =
  | { ok: true; data: T }
  | { ok: false; status: number; error: ApiError };

export interface IssuedKey {
  /** The raw key. Returned exactly once, by POST /v1/keys, and never again. */
  key: string;
  key_prefix: string;
  email: string;
  tier: "free" | "paid";
  daily_quota: number;
  created_at: string;
  warning: string;
}

export interface Usage {
  key_prefix: string;
  email: string;
  tier: "free" | "paid";
  day: string;
  limit: number;
  used: number;
  remaining: number;
  resets_at: string;
  billing_enabled: boolean;
  tier_quotas: Record<string, number>;
}

export interface CheckoutSession {
  checkout_url: string;
  session_id: string;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<ApiResult<T>> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    // A network failure is presented in the same shape as an API error so the UI
    // has exactly one error path to render.
    return {
      ok: false,
      status: 0,
      error: { code: "network_error", message: "Could not reach the API. Check your connection." },
    };
  }

  const body: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    const error =
      body && typeof body === "object" && "error" in body
        ? (body as { error: ApiError }).error
        : { code: "unexpected_error", message: `Request failed (HTTP ${response.status}).` };
    return { ok: false, status: response.status, error };
  }

  return { ok: true, data: body as T };
}

export function issueKey(email: string): Promise<ApiResult<IssuedKey>> {
  return request<IssuedKey>("/v1/keys", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ email }),
  });
}

export function fetchUsage(key: string): Promise<ApiResult<Usage>> {
  // GET /v1/usage is deliberately not metered — polling it does not spend quota.
  return request<Usage>("/v1/usage", { headers: { authorization: `Bearer ${key}` } });
}

export function startCheckout(key: string): Promise<ApiResult<CheckoutSession>> {
  return request<CheckoutSession>("/v1/billing/checkout", {
    method: "POST",
    headers: { authorization: `Bearer ${key}` },
  });
}

/* ------------------------------ local storage ----------------------------- */

const STORAGE_KEY = "censusapi.apikey.v1";

export interface StoredKey {
  key: string;
  keyPrefix: string;
  email: string;
  issuedAt: string;
}

export function loadStoredKey(): StoredKey | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredKey>;
    if (typeof parsed.key !== "string" || !parsed.key) return null;
    return {
      key: parsed.key,
      keyPrefix: parsed.keyPrefix ?? maskKey(parsed.key),
      email: parsed.email ?? "",
      issuedAt: parsed.issuedAt ?? "",
    };
  } catch {
    // Private-mode / disabled storage, or a value from an older shape. Either
    // way: behave as if no key is stored rather than breaking the page.
    return null;
  }
}

export function saveStoredKey(value: StoredKey): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
  } catch {
    // Non-fatal: the key is still displayed in the page for this session.
  }
}

export function clearStoredKey(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Nothing to do — if storage is unavailable there is nothing stored.
  }
}

/** `csk_live_JNdlcd…············` — shows the same fragment the server stores. */
export function maskKey(key: string): string {
  const prefix = "csk_live_";
  const body = key.startsWith(prefix) ? key.slice(prefix.length) : key;
  return `${prefix}${body.slice(0, 6)}${"•".repeat(Math.min(24, Math.max(0, body.length - 6)))}`;
}
