import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { Check, Copy, Eye, EyeOff, Trash2 } from "lucide-react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { PageHeading, PageShell } from "@/components/page-shell";
import {
  clearStoredKey,
  fetchUsage,
  issueKey,
  loadStoredKey,
  maskKey,
  saveStoredKey,
  startCheckout,
  type ApiError,
  type StoredKey,
  type Usage,
} from "@/lib/api";
import { repoPath } from "@/lib/site";

/**
 * /account — issue an API key, see what it has spent today, and (once billing is
 * live) upgrade.
 *
 * Everything on this page is driven by the API's own responses rather than by
 * hard-coded copy: the quota numbers come from `GET /v1/usage`, and whether the
 * upgrade CTA can do anything comes from the server's answer to
 * `POST /v1/billing/checkout`. That is deliberate — it means this page cannot
 * drift into claiming a tier or a limit that the Worker does not actually
 * enforce (see the `site/src/lib/site.ts` header note on honesty).
 *
 * The key lives in localStorage because the browser needs it to call the API and
 * the server cannot re-issue it (only the hash is stored). It is shown masked,
 * with an explicit reveal. See docs/api-billing.md.
 */
export default function AccountPage() {
  const [stored, setStored] = useState<StoredKey | null>(null);
  const [freshKey, setFreshKey] = useState<string | null>(null);
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [usage, setUsage] = useState<Usage | null>(null);
  const [revealed, setRevealed] = useState(false);
  const [copied, setCopied] = useState(false);
  const [upgradeNote, setUpgradeNote] = useState<string | null>(null);
  const [searchParams] = useSearchParams();

  useEffect(() => {
    setStored(loadStoredKey());
  }, []);

  const refreshUsage = useCallback(async (key: string) => {
    const result = await fetchUsage(key);
    if (result.ok) {
      setUsage(result.data);
      setError(null);
      return;
    }
    setUsage(null);
    // A stored key the server no longer accepts is worse than no key: say so
    // instead of silently showing an empty panel.
    setError(result.error);
  }, []);

  useEffect(() => {
    if (stored) void refreshUsage(stored.key);
  }, [stored, refreshUsage]);

  async function onIssue(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    const result = await issueKey(email.trim());
    setBusy(false);
    if (!result.ok) {
      setError(result.error);
      return;
    }
    const record: StoredKey = {
      key: result.data.key,
      keyPrefix: result.data.key_prefix,
      email: result.data.email,
      issuedAt: result.data.created_at,
    };
    saveStoredKey(record);
    setFreshKey(result.data.key);
    setRevealed(true);
    setStored(record);
    setEmail("");
  }

  async function onCopy(key: string) {
    try {
      await navigator.clipboard.writeText(key);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard permission denied — the key is on screen to select manually.
      setRevealed(true);
    }
  }

  function onForget() {
    clearStoredKey();
    setStored(null);
    setUsage(null);
    setFreshKey(null);
    setRevealed(false);
    setError(null);
  }

  async function onUpgrade() {
    if (!stored) return;
    setBusy(true);
    setUpgradeNote(null);
    const result = await startCheckout(stored.key);
    setBusy(false);
    if (result.ok) {
      window.location.href = result.data.checkout_url;
      return;
    }
    setUpgradeNote(result.error.message);
  }

  const upgradeStatus = searchParams.get("upgrade");

  return (
    <PageShell>
      <PageHeading
        eyebrow="Account"
        title="Get an API key"
        lede={
          <>
            One key, one email, no password and no account to manage. The free
            tier is metered per key per day, and the numbers below are read from
            the API itself — they are the limits actually being enforced, not
            marketing copy.
          </>
        }
      />

      {upgradeStatus === "success" ? (
        <p className="mt-8 max-w-3xl rounded-md border border-green-600/40 bg-green-600/5 px-4 py-3 text-sm">
          Checkout completed. Your tier updates as soon as Stripe's webhook
          arrives — reload this page in a moment if it still shows free.
        </p>
      ) : null}
      {upgradeStatus === "cancelled" ? (
        <p className="text-muted-foreground mt-8 max-w-3xl rounded-md border px-4 py-3 text-sm">
          Checkout cancelled. Nothing was charged and your key is unchanged.
        </p>
      ) : null}

      <section className="mt-10 grid max-w-3xl gap-4">
        {!stored ? (
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Issue a key</CardTitle>
              <CardDescription>
                The email is a contact string, not a verified identity — there is
                no confirmation link to click. It exists so a key can be
                associated with someone, and so one address cannot mint an
                unlimited number of keys.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <form onSubmit={onIssue} className="flex flex-wrap items-center gap-3">
                <label className="sr-only" htmlFor="account-email">
                  Email address
                </label>
                <input
                  id="account-email"
                  type="email"
                  required
                  autoComplete="email"
                  placeholder="you@example.com"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  className="border-input bg-background focus-visible:ring-ring/50 h-9 min-w-64 flex-1 rounded-md border px-3 text-sm outline-none focus-visible:ring-[3px]"
                />
                <Button type="submit" disabled={busy}>
                  {busy ? "Issuing…" : "Issue key"}
                </Button>
              </form>
              <p className="text-muted-foreground mt-3 text-xs">
                The key is shown once. Only its SHA-256 hash is stored, so it
                cannot be recovered or re-sent — if you lose it, issue another.
              </p>
            </CardContent>
          </Card>
        ) : (
          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-start justify-between gap-3">
                <CardTitle className="text-base">Your API key</CardTitle>
                <Button variant="ghost" size="sm" onClick={onForget}>
                  <Trash2 aria-hidden="true" />
                  Forget this key
                </Button>
              </div>
              <CardDescription>
                {stored.email ? `Issued for ${stored.email}. ` : null}
                Stored in this browser only.
              </CardDescription>
            </CardHeader>
            <CardContent>
              {freshKey ? (
                <p className="mb-3 rounded-md border border-amber-500/40 bg-amber-500/5 px-3 py-2 text-sm">
                  This is the only time this key is displayed in full. Copy it
                  now — the server kept only its hash.
                </p>
              ) : null}

              <div className="flex flex-wrap items-center gap-2">
                <code className="bg-muted min-w-0 flex-1 truncate rounded-md px-3 py-2 font-mono text-sm">
                  {revealed ? stored.key : maskKey(stored.key)}
                </code>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setRevealed((value) => !value)}
                  aria-pressed={revealed}
                >
                  {revealed ? <EyeOff aria-hidden="true" /> : <Eye aria-hidden="true" />}
                  {revealed ? "Hide" : "Reveal"}
                </Button>
                <Button variant="outline" size="sm" onClick={() => void onCopy(stored.key)}>
                  {copied ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
                  {copied ? "Copied" : "Copy"}
                </Button>
              </div>

              <p className="text-muted-foreground mt-4 text-sm leading-relaxed">
                Send it as a bearer token:
              </p>
              <pre className="bg-muted mt-2 overflow-x-auto rounded-md p-3 font-mono text-xs">
{`curl -H "Authorization: Bearer ${revealed ? stored.key : maskKey(stored.key)}" \\
  https://censusapi.org/v1/usage`}
              </pre>
            </CardContent>
          </Card>
        )}

        {error ? (
          <Card className="border-destructive/40">
            <CardHeader>
              <CardTitle className="text-base">
                {error.code === "key_revoked" || error.code === "invalid_key"
                  ? "This key is no longer valid"
                  : "That did not work"}
              </CardTitle>
              <CardDescription className="font-mono text-xs">{error.code}</CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              {error.message}
            </CardContent>
          </Card>
        ) : null}

        {usage ? (
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Usage today</CardTitle>
              <CardDescription>
                UTC day {usage.day} · resets {new Date(usage.resets_at).toUTCString()}
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex items-baseline gap-2">
                <span className="text-3xl font-semibold tracking-tight">{usage.used}</span>
                <span className="text-muted-foreground text-sm">
                  of {usage.limit} requests ({usage.remaining} left)
                </span>
              </div>
              <div className="bg-muted mt-3 h-2 w-full overflow-hidden rounded-full">
                <div
                  className="bg-primary h-full"
                  style={{
                    width: `${Math.min(100, Math.round((usage.used / Math.max(1, usage.limit)) * 100))}%`,
                  }}
                />
              </div>
              <dl className="text-muted-foreground mt-4 grid gap-1 text-sm sm:grid-cols-2">
                <div>
                  <dt className="inline font-medium">Tier: </dt>
                  <dd className="inline">{usage.tier}</dd>
                </div>
                <div>
                  <dt className="inline font-medium">Key: </dt>
                  <dd className="inline font-mono text-xs">{usage.key_prefix}</dd>
                </div>
              </dl>
              <p className="text-muted-foreground mt-4 text-xs leading-relaxed">
                Reading this page does not consume quota — <code className="font-mono">GET
                /v1/usage</code> is deliberately unmetered. Over-quota requests return{" "}
                <code className="font-mono">429</code> with a{" "}
                <code className="font-mono">Retry-After</code> header and are not counted.
              </p>
            </CardContent>
          </Card>
        ) : null}

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Need more than the free tier?</CardTitle>
            <CardDescription>
              {usage
                ? `Free is ${usage.tier_quotas.free ?? "—"} requests per key per day; paid is ${
                    usage.tier_quotas.paid ?? "—"
                  }.`
                : "Paid volume is for commercial and batch use."}
            </CardDescription>
          </CardHeader>
          <CardContent className="text-muted-foreground text-sm leading-relaxed">
            <p>
              Before paying anything, consider that you may not need to: the bulk
              data is CC0, complete, and unmetered, and a local copy answers
              everything the hosted API can.{" "}
              <Link className="underline underline-offset-4" to="/data">
                See the data page
              </Link>
              .
            </p>
            <div className="mt-4 flex flex-wrap items-center gap-3">
              <Button
                variant="outline"
                size="sm"
                onClick={() => void onUpgrade()}
                disabled={!stored || busy}
              >
                Upgrade to paid
              </Button>
              {!stored ? (
                <span className="text-xs">Issue a key first.</span>
              ) : null}
            </div>
            {upgradeNote ? (
              <p className="mt-3 rounded-md border px-3 py-2 text-xs leading-relaxed">
                {upgradeNote}
              </p>
            ) : null}
          </CardContent>
        </Card>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">How the limits work</h2>
        <dl className="mt-6 space-y-5 leading-relaxed">
          <div>
            <dt className="font-medium">Per key, per UTC day</dt>
            <dd className="text-muted-foreground mt-1">
              Counters reset at midnight UTC, not at your local midnight, so the
              published limit means the same thing wherever you are. Requests that
              exceed the limit are refused with{" "}
              <code className="font-mono text-xs">429</code> and are not counted,
              so hammering cannot inflate your own number.
            </dd>
          </div>
          <div>
            <dt className="font-medium">The key is a secret; we keep only its hash</dt>
            <dd className="text-muted-foreground mt-1">
              Keys are stored as SHA-256 hashes, the same principle as passwords.
              A dump of our database contains nothing you could authenticate with.
              The trade-off is that we genuinely cannot show you the key again.
            </dd>
          </div>
          <div>
            <dt className="font-medium">Sharing a key splits it</dt>
            <dd className="text-muted-foreground mt-1">
              The quota is per key, so sharing one means sharing one allowance.
              There is no device or IP fingerprinting — that would punish CI and
              shared offices to deter something that costs us nothing.
            </dd>
          </div>
          <div>
            <dt className="font-medium">Written down, in full</dt>
            <dd className="text-muted-foreground mt-1">
              The design — storage schema, consistency trade-offs, the Stripe flow,
              and the abuse cases this does and does not stop — is in{" "}
              <a
                className="hover:text-foreground font-mono text-xs underline underline-offset-4"
                href={repoPath("docs/api-billing.md")}
                target="_blank"
                rel="noreferrer"
              >
                docs/api-billing.md
              </a>
              .
            </dd>
          </div>
        </dl>
      </section>
    </PageShell>
  );
}
