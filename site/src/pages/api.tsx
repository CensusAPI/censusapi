import { Link } from "react-router";
import { TIER_QUOTAS } from "@/lib/site";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { PageHeading, PageShell } from "@/components/page-shell";
import { StatusBadge } from "@/components/status-badge";
import { repoPath } from "@/lib/site";

export default function ApiPage() {
  return (
    <PageShell>
      <PageHeading
        eyebrow="API"
        title="Keys and metering work. There is no search endpoint yet."
        lede={
          <>
            You can get an API key today and watch it meter, because the keys,
            quotas, and usage accounting are built. What does not exist is a
            search endpoint. You can{" "}
            <a className="underline underline-offset-4" href="/search">
              search one district on this site
            </a>{" "}
            and download it, but not through the API.
          </>
        }
      />

      <section className="mt-10 grid max-w-3xl gap-4">
        <Card>
          <CardHeader>
            <div className="flex items-start justify-between gap-3">
              <CardTitle className="text-base">
                <code className="font-mono text-sm">POST /v1/keys</code>
              </CardTitle>
              <StatusBadge state="done" />
            </div>
            <CardDescription>
              Issue a key. No key required, and no email confirmation to click.
            </CardDescription>
          </CardHeader>
          <CardContent className="text-muted-foreground text-sm leading-relaxed">
            <p>
              Send <code className="font-mono text-xs">{`{"email": "you@example.com"}`}</code>{" "}
              and get a freshly generated key back <em>once</em>. Only its SHA-256
              hash is stored, so it can never be re-sent — the same reason a lost
              password is reset rather than recovered.
            </p>
            <p className="mt-3">
              Easiest route:{" "}
              <Link className="underline underline-offset-4" to="/account">
                the account page
              </Link>{" "}
              does this for you and shows the usage the key has spent.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-start justify-between gap-3">
              <CardTitle className="text-base">
                <code className="font-mono text-sm">GET /v1/usage</code>
              </CardTitle>
              <StatusBadge state="done" />
            </div>
            <CardDescription>
              Requires a key. Deliberately <em>not</em> metered.
            </CardDescription>
          </CardHeader>
          <CardContent className="text-muted-foreground text-sm leading-relaxed">
            <p>
              Reports today's usage, your limit, what is left, and the exact
              instant the counter resets. Checking your remaining quota must not
              consume it, so this endpoint is free to poll.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-start justify-between gap-3">
              <CardTitle className="text-base">
                <code className="font-mono text-sm">GET /v1/ping</code>
              </CardTitle>
              <StatusBadge state="done" />
            </div>
            <CardDescription>
              Requires a key and <em>costs</em> one request.
            </CardDescription>
          </CardHeader>
          <CardContent className="text-muted-foreground text-sm leading-relaxed">
            <p>
              It exists so the metered path is real and callable before search
              arrives: it counts against your daily quota exactly like a real
              query will, and returns the{" "}
              <code className="font-mono text-xs">X-RateLimit-*</code> headers. It
              carries no census data. When search lands it goes through the same
              metering wrapper, so it inherits the quota by construction rather
              than by anyone remembering to add a check.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-start justify-between gap-3">
              <CardTitle className="text-base">
                <code className="font-mono text-sm">GET /healthz</code>
              </CardTitle>
              <StatusBadge state="done" />
            </div>
            <CardDescription>No key, not metered.</CardDescription>
          </CardHeader>
          <CardContent className="text-muted-foreground text-sm leading-relaxed">
            <p>
              A small JSON object reporting service status, phase, and whether
              billing is enabled. It exists so a deployment can be verified end to
              end; it carries no census data. Any path the Worker does not own
              falls through to this website.
            </p>
            <p className="mt-3">
              Source:{" "}
              <a
                className="hover:text-foreground font-mono text-xs underline underline-offset-4"
                href={repoPath("workers/api/src/index.ts")}
                target="_blank"
                rel="noreferrer"
              >
                workers/api/src/index.ts
              </a>
            </p>
          </CardContent>
        </Card>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">
          The rate limits, as enforced
        </h2>
        <p className="text-muted-foreground mt-3 leading-relaxed">
          DESIGN.md promises documented honest rate limits, so these are the
          numbers the Worker actually applies — one table drives the enforcement,
          the response headers, and{" "}
          <code className="font-mono text-xs">/v1/usage</code> together, so the
          published figure cannot drift from the enforced one.
        </p>
        <dl className="mt-6 space-y-5 leading-relaxed">
          <div>
            <dt className="font-medium">
              Free tier — {TIER_QUOTAS.free} requests per key per UTC day
            </dt>
            <dd className="text-muted-foreground mt-1">
              Sized for hobbyist genealogy: chasing one family line through a
              county is a heavy session and lands well inside it. Counters reset at
              midnight UTC, not your local midnight, so the number means the same
              thing wherever you are.
            </dd>
          </div>
          <div>
            <dt className="font-medium">
              Paid tier — {TIER_QUOTAS.paid.toLocaleString("en-US")} per key per
              UTC day, not purchasable yet
            </dt>
            <dd className="text-muted-foreground mt-1">
              The code path exists and is tested; the Stripe account does not, so{" "}
              <code className="font-mono text-xs">/v1/billing/checkout</code>{" "}
              currently answers 503. Free is the only tier today.
            </dd>
          </div>
          <div>
            <dt className="font-medium">Exceeding the limit</dt>
            <dd className="text-muted-foreground mt-1">
              HTTP <code className="font-mono text-xs">429</code> with{" "}
              <code className="font-mono text-xs">Retry-After</code>. Refused
              requests are <em>not</em> counted, so hammering after a 429 cannot
              inflate your own number. An invalid or revoked key gets{" "}
              <code className="font-mono text-xs">401</code> and never touches
              anyone's counter.
            </dd>
          </div>
          <div>
            <dt className="font-medium">If the free tier is not enough</dt>
            <dd className="text-muted-foreground mt-1">
              Download the bulk data instead of scraping the API. It is CC0,
              complete, unmetered, and needs no key — see{" "}
              <Link className="underline underline-offset-4" to="/data">
                the data page
              </Link>
              . The full design, including the storage and consistency trade-offs,
              is in{" "}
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

      <Separator className="my-12" />

      <section>
        <h2 className="text-2xl font-semibold tracking-tight">
          What is planned, and the order it arrives in
        </h2>
        <p className="text-muted-foreground mt-3 max-w-3xl leading-relaxed">
          Nothing below is available yet. It is published here so the design is
          reviewable before it ships, and so the shape of the eventual API is not
          a surprise.
        </p>

        <div className="mt-6 grid gap-4 sm:grid-cols-2">
          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">
                  Paid tier and billing
                </CardTitle>
                <StatusBadge state="in-progress" />
              </div>
              <CardDescription>
                Built and disabled until a Stripe account exists.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              Stripe Checkout, webhook-driven tier upgrades, and the paid quota are
              written and unit-tested, but ship behind a disabled flag: no Stripe
              account exists yet, so the upgrade endpoint answers 503 and nothing
              can be charged. Turning it on is a deliberate, separate step.
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">Name search</CardTitle>
                <StatusBadge state="planned" />
              </div>
              <CardDescription>
                One district is searchable on this site, not yet through the API.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              Fuzzy person lookup returning scored candidates with per-cell
              confidence, stable person and page identifiers, and a provenance
              link back to the exact source image and line. Endpoints get
              documented here once they exist and are stable.
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">Batch endpoints</CardTitle>
                <StatusBadge state="planned" />
              </div>
              <CardDescription>Paid tier.</CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              Hundreds of names in, scored candidates out — the shape research and
              commercial workloads actually need, and the thing worth charging for
              instead of charging for the corpus.
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">MCP server</CardTitle>
                <StatusBadge state="planned" />
              </div>
              <CardDescription>Agent-first, not agent-tolerant.</CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              A Model Context Protocol server so an agent can search records
              directly as a tool call, with the same confidence and provenance
              fields the HTTP API returns.
            </CardContent>
          </Card>
        </div>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">
          Meanwhile, use the bulk data
        </h2>
        <p className="text-muted-foreground mt-3 leading-relaxed">
          The API will never be the only way in. Bulk releases are CC0 and
          complete, so anything the hosted service can answer, a local copy can
          answer too — see <Link className="underline underline-offset-4" to="/data">the data page</Link>{" "}
          for what exists today versus what is planned. Machine-readable project
          state, for agents, is at{" "}
          <a
            className="hover:text-foreground font-mono text-xs underline underline-offset-4"
            href="/llms.txt"
          >
            /llms.txt
          </a>
          .
        </p>
      </section>
    </PageShell>
  );
}
