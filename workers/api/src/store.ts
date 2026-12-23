/**
 * Account + API-key persistence.
 *
 * The Worker talks to this interface, never to D1 directly, for two reasons:
 * the routes stay unit-testable without a database (see memoryStore below,
 * used by the auth/metering/route tests), and the SQL lives in exactly one
 * place where its shape can be asserted (store.test.ts drives the D1 adapter
 * against a recording fake and checks the statements and bindings).
 *
 * SECURITY INVARIANT: a raw API key is NEVER persisted. Only its SHA-256 hash
 * reaches this layer — `AccountStore` has no method that accepts a raw key.
 * A database leak therefore exposes no usable credential, the same reason
 * passwords are stored hashed. `keyPrefix` is a deliberately short,
 * non-secret display fragment (see keys.ts) so a user can tell two keys apart
 * in the UI without the full secret existing anywhere but their clipboard.
 */
import type { Tier } from "./env.ts";

export interface Account {
  id: string;
  email: string;
  tier: Tier;
  stripeCustomerId: string | null;
  stripeSubscriptionId: string | null;
}

/** An authenticated key, joined with the account that owns it. */
export interface KeyRecord {
  keyHash: string;
  keyPrefix: string;
  revoked: boolean;
  account: Account;
}

export interface AccountStore {
  /** Look up a key by hash, including revoked keys (the caller distinguishes 401 reasons). */
  findKeyByHash(keyHash: string): Promise<KeyRecord | null>;
  findAccountById(accountId: string): Promise<Account | null>;
  findAccountByEmail(email: string): Promise<Account | null>;
  findAccountByStripeCustomerId(customerId: string): Promise<Account | null>;
  createAccount(account: { id: string; email: string; tier: Tier }): Promise<Account>;
  countActiveKeys(accountId: string): Promise<number>;
  insertKey(key: { keyHash: string; keyPrefix: string; accountId: string }): Promise<void>;
  setTier(
    accountId: string,
    tier: Tier,
    stripe?: { customerId?: string | null; subscriptionId?: string | null },
  ): Promise<void>;
}

/* -------------------------------------------------------------------------- */
/* D1 implementation                                                          */
/* -------------------------------------------------------------------------- */

/** Row shape returned by the key+account join. Column names match 0001_init.sql. */
interface KeyRow {
  key_hash: string;
  key_prefix: string;
  revoked_at: string | null;
  account_id: string;
  email: string;
  tier: string;
  stripe_customer_id: string | null;
  stripe_subscription_id: string | null;
}

interface AccountRow {
  id: string;
  email: string;
  tier: string;
  stripe_customer_id: string | null;
  stripe_subscription_id: string | null;
}

const KEY_JOIN_COLUMNS = `k.key_hash, k.key_prefix, k.revoked_at,
         a.id AS account_id, a.email, a.tier,
         a.stripe_customer_id, a.stripe_subscription_id`;

const ACCOUNT_COLUMNS = `id, email, tier, stripe_customer_id, stripe_subscription_id`;

function accountFromRow(row: AccountRow): Account {
  return {
    id: row.id,
    email: row.email,
    // A tier value outside the enum means someone hand-edited the database;
    // fail closed to `free` rather than trusting it for quota purposes.
    tier: row.tier === "paid" ? "paid" : "free",
    stripeCustomerId: row.stripe_customer_id,
    stripeSubscriptionId: row.stripe_subscription_id,
  };
}

export function d1Store(db: D1Database, now: () => Date = () => new Date()): AccountStore {
  const timestamp = () => now().toISOString();

  return {
    async findKeyByHash(keyHash) {
      const row = await db
        .prepare(
          `SELECT ${KEY_JOIN_COLUMNS}
           FROM api_keys k JOIN accounts a ON a.id = k.account_id
           WHERE k.key_hash = ?`,
        )
        .bind(keyHash)
        .first<KeyRow>();
      if (!row) return null;
      return {
        keyHash: row.key_hash,
        keyPrefix: row.key_prefix,
        revoked: row.revoked_at !== null,
        account: accountFromRow({
          id: row.account_id,
          email: row.email,
          tier: row.tier,
          stripe_customer_id: row.stripe_customer_id,
          stripe_subscription_id: row.stripe_subscription_id,
        }),
      };
    },

    async findAccountById(accountId) {
      const row = await db
        .prepare(`SELECT ${ACCOUNT_COLUMNS} FROM accounts WHERE id = ?`)
        .bind(accountId)
        .first<AccountRow>();
      return row ? accountFromRow(row) : null;
    },

    async findAccountByEmail(email) {
      const row = await db
        .prepare(`SELECT ${ACCOUNT_COLUMNS} FROM accounts WHERE email = ?`)
        .bind(email)
        .first<AccountRow>();
      return row ? accountFromRow(row) : null;
    },

    async findAccountByStripeCustomerId(customerId) {
      const row = await db
        .prepare(`SELECT ${ACCOUNT_COLUMNS} FROM accounts WHERE stripe_customer_id = ?`)
        .bind(customerId)
        .first<AccountRow>();
      return row ? accountFromRow(row) : null;
    },

    async createAccount({ id, email, tier }) {
      const ts = timestamp();
      await db
        .prepare(
          `INSERT INTO accounts (id, email, tier, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?)`,
        )
        .bind(id, email, tier, ts, ts)
        .run();
      return {
        id,
        email,
        tier,
        stripeCustomerId: null,
        stripeSubscriptionId: null,
      };
    },

    async countActiveKeys(accountId) {
      const row = await db
        .prepare(
          `SELECT COUNT(*) AS n FROM api_keys
           WHERE account_id = ? AND revoked_at IS NULL`,
        )
        .bind(accountId)
        .first<{ n: number }>();
      return row?.n ?? 0;
    },

    async insertKey({ keyHash, keyPrefix, accountId }) {
      await db
        .prepare(
          `INSERT INTO api_keys (key_hash, key_prefix, account_id, created_at)
           VALUES (?, ?, ?, ?)`,
        )
        .bind(keyHash, keyPrefix, accountId, timestamp())
        .run();
    },

    async setTier(accountId, tier, stripe) {
      // COALESCE so a webhook that omits (say) the subscription id does not
      // blank out an id we already have.
      await db
        .prepare(
          `UPDATE accounts
           SET tier = ?,
               stripe_customer_id = COALESCE(?, stripe_customer_id),
               stripe_subscription_id = COALESCE(?, stripe_subscription_id),
               updated_at = ?
           WHERE id = ?`,
        )
        .bind(
          tier,
          stripe?.customerId ?? null,
          stripe?.subscriptionId ?? null,
          timestamp(),
          accountId,
        )
        .run();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* In-memory implementation (tests, and `wrangler dev` sanity work)           */
/* -------------------------------------------------------------------------- */

export interface MemoryStore extends AccountStore {
  /** Test/inspection escape hatch: the accounts currently held. */
  accounts(): Account[];
  keys(): KeyRecord[];
  revokeKey(keyHash: string): void;
}

export function memoryStore(seed: { accounts?: Account[]; keys?: KeyRecord[] } = {}): MemoryStore {
  const accounts = new Map<string, Account>();
  const keys = new Map<string, { keyPrefix: string; revoked: boolean; accountId: string }>();

  for (const account of seed.accounts ?? []) accounts.set(account.id, { ...account });
  for (const key of seed.keys ?? []) {
    accounts.set(key.account.id, { ...key.account });
    keys.set(key.keyHash, {
      keyPrefix: key.keyPrefix,
      revoked: key.revoked,
      accountId: key.account.id,
    });
  }

  const record = (keyHash: string): KeyRecord | null => {
    const key = keys.get(keyHash);
    if (!key) return null;
    const account = accounts.get(key.accountId);
    if (!account) return null;
    return {
      keyHash,
      keyPrefix: key.keyPrefix,
      revoked: key.revoked,
      account: { ...account },
    };
  };

  return {
    accounts: () => [...accounts.values()].map((a) => ({ ...a })),
    keys: () => [...keys.keys()].map((h) => record(h)!).filter(Boolean),
    revokeKey(keyHash) {
      const key = keys.get(keyHash);
      if (key) key.revoked = true;
    },

    async findKeyByHash(keyHash) {
      return record(keyHash);
    },
    async findAccountById(accountId) {
      const account = accounts.get(accountId);
      return account ? { ...account } : null;
    },
    async findAccountByEmail(email) {
      const account = [...accounts.values()].find((a) => a.email === email);
      return account ? { ...account } : null;
    },
    async findAccountByStripeCustomerId(customerId) {
      return [...accounts.values()].find((a) => a.stripeCustomerId === customerId) ?? null;
    },
    async createAccount({ id, email, tier }) {
      if ([...accounts.values()].some((a) => a.email === email)) {
        throw new Error(`account already exists for ${email}`);
      }
      const account: Account = {
        id,
        email,
        tier,
        stripeCustomerId: null,
        stripeSubscriptionId: null,
      };
      accounts.set(id, account);
      return { ...account };
    },
    async countActiveKeys(accountId) {
      return [...keys.values()].filter((k) => k.accountId === accountId && !k.revoked).length;
    },
    async insertKey({ keyHash, keyPrefix, accountId }) {
      keys.set(keyHash, { keyPrefix, revoked: false, accountId });
    },
    async setTier(accountId, tier, stripe) {
      const account = accounts.get(accountId);
      if (!account) return;
      account.tier = tier;
      if (stripe?.customerId != null) account.stripeCustomerId = stripe.customerId;
      if (stripe?.subscriptionId != null) account.stripeSubscriptionId = stripe.subscriptionId;
    },
  };
}
