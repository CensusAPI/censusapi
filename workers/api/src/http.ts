/**
 * Response helpers shared by every /v1 route.
 *
 * One error envelope for the whole API, so a client (or an agent — DESIGN.md §8
 * is explicit that agents are first-class consumers) can branch on a stable
 * machine-readable `error.code` instead of parsing prose:
 *
 *   { "error": { "code": "quota_exceeded", "message": "…" } }
 */

export interface ApiErrorBody {
  error: {
    code: string;
    message: string;
    /** Optional structured detail; present only where documented. */
    [key: string]: unknown;
  };
}

const JSON_HEADERS: Record<string, string> = {
  "content-type": "application/json; charset=utf-8",
  // Metering and key material must never be cached by a shared cache.
  "cache-control": "no-store",
};

export function jsonResponse(
  body: unknown,
  init: { status?: number; headers?: Record<string, string> } = {},
): Response {
  return new Response(JSON.stringify(body, null, 2) + "\n", {
    status: init.status ?? 200,
    headers: { ...JSON_HEADERS, ...(init.headers ?? {}) },
  });
}

export function errorResponse(
  status: number,
  code: string,
  message: string,
  extra: Record<string, unknown> = {},
  headers: Record<string, string> = {},
): Response {
  return jsonResponse({ error: { code, message, ...extra } }, { status, headers });
}

/** 405 with the `Allow` header RFC 9110 requires. */
export function methodNotAllowed(allowed: string[]): Response {
  const allow = allowed.join(", ");
  return errorResponse(
    405,
    "method_not_allowed",
    `Method not allowed. Allowed: ${allow}.`,
    {},
    { allow },
  );
}

/**
 * Parse a JSON request body, tolerating a missing/odd content-type but not
 * malformed JSON. Returns an error Response rather than throwing so route
 * handlers stay linear.
 */
export async function readJsonBody(
  request: Request,
): Promise<{ ok: true; value: Record<string, unknown> } | { ok: false; response: Response }> {
  let raw: string;
  try {
    raw = await request.text();
  } catch {
    return {
      ok: false,
      response: errorResponse(400, "invalid_body", "Could not read the request body."),
    };
  }

  if (raw.trim() === "") {
    return {
      ok: false,
      response: errorResponse(400, "invalid_body", "A JSON request body is required."),
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return {
      ok: false,
      response: errorResponse(400, "invalid_json", "The request body is not valid JSON."),
    };
  }

  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    return {
      ok: false,
      response: errorResponse(400, "invalid_json", "The request body must be a JSON object."),
    };
  }

  return { ok: true, value: parsed as Record<string, unknown> };
}
