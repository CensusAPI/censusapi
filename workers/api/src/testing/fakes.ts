/**
 * Test doubles for the Cloudflare bindings.
 *
 * Nothing here is bundled into the Worker: wrangler/esbuild only follows imports
 * reachable from `main` (workers/api/src/index.ts), and only the *.test.ts files
 * import this module.
 *
 * The KV/D1 fakes implement exactly the surface the production code uses and are
 * cast to the real binding types at the boundary. That cast is the honest cost of
 * not spinning up workerd for a unit test; the route tests that matter run
 * against these, and `wrangler dev --local` (docs/cloudflare.md) is what proves
 * the real bindings behave the same.
 */
import type { Env } from "../env.ts";

/* -------------------------------- KV ------------------------------------- */

export interface FakeKv {
  binding: KVNamespace;
  /** Raw contents, for assertions. */
  store: Map<string, string>;
  /** expirationTtl seen per key, for assertions about self-expiring buckets. */
  ttls: Map<string, number | undefined>;
  /** Every operation in order, so tests can assert "no write happened". */
  ops: string[];
  seed(key: string, value: string): void;
}

export function fakeKv(initial: Record<string, string> = {}): FakeKv {
  const store = new Map<string, string>(Object.entries(initial));
  const ttls = new Map<string, number | undefined>();
  const ops: string[] = [];

  const binding = {
    async get(key: string): Promise<string | null> {
      ops.push(`get ${key}`);
      return store.get(key) ?? null;
    },
    async put(key: string, value: string, options?: { expirationTtl?: number }): Promise<void> {
      ops.push(`put ${key}=${value}`);
      store.set(key, value);
      ttls.set(key, options?.expirationTtl);
    },
    async delete(key: string): Promise<void> {
      ops.push(`delete ${key}`);
      store.delete(key);
    },
  };

  return {
    binding: binding as unknown as KVNamespace,
    store,
    ttls,
    ops,
    seed(key, value) {
      store.set(key, value);
    },
  };
}

/* -------------------------------- D1 ------------------------------------- */

export interface RecordedStatement {
  sql: string;
  bindings: unknown[];
  /** "first" | "run" | "all" */
  kind: string;
}

export interface FakeD1 {
  binding: D1Database;
  statements: RecordedStatement[];
  /** Queued results, consumed in order by `first()`. `undefined` ⇒ null row. */
  firstResults: unknown[];
  /** Normalised (whitespace-collapsed) SQL of every statement, for assertions. */
  sqlSeen(): string[];
}

function normalizeSql(sql: string): string {
  return sql.replace(/\s+/g, " ").trim();
}

export function fakeD1(firstResults: unknown[] = []): FakeD1 {
  const statements: RecordedStatement[] = [];
  const queue = [...firstResults];

  const prepare = (sql: string) => {
    const make = (bindings: unknown[]) => ({
      bind(...next: unknown[]) {
        return make(next);
      },
      async first<T>(): Promise<T | null> {
        statements.push({ sql, bindings, kind: "first" });
        const value = queue.shift();
        return (value ?? null) as T | null;
      },
      async run() {
        statements.push({ sql, bindings, kind: "run" });
        return { success: true, meta: {} };
      },
      async all<T>() {
        statements.push({ sql, bindings, kind: "all" });
        return { results: [] as T[], success: true, meta: {} };
      },
    });
    return make([]);
  };

  return {
    binding: { prepare } as unknown as D1Database,
    statements,
    firstResults: queue,
    sqlSeen: () => statements.map((s) => normalizeSql(s.sql)),
  };
}

/* ------------------------------- Env ------------------------------------- */

export const ASSETS_FALLBACK_MARKER = "assets-fallback";

/**
 * A minimal Env. `ASSETS.fetch` returns a recognisable marker body so a route
 * test can assert "this path fell through to the SPA" without a real asset
 * handler — the single most important routing invariant in this Worker.
 */
export function fakeEnv(overrides: Partial<Env> = {}): Env {
  return {
    API_METERING: fakeKv().binding,
    CENSUS_DATA: {} as unknown as R2Bucket,
    CENSUS_DB: fakeD1().binding,
    ASSETS: {
      async fetch(): Promise<Response> {
        return new Response(ASSETS_FALLBACK_MARKER, {
          status: 200,
          headers: { "content-type": "text/html" },
        });
      },
    } as unknown as Fetcher,
    ...overrides,
  } as Env;
}
