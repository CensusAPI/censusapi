import { Link } from "react-router";
import { ArrowRight, ExternalLink } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { PageShell } from "@/components/page-shell";
import { StatusBadge } from "@/components/status-badge";
import { NonAffiliationNotice } from "@/components/non-affiliation-notice";
import {
  PHASE_0,
  PHASE_0_STATUS,
  SITE,
  repoIssue,
  repoPath,
  REREAD,
} from "@/lib/site";

export default function HomePage() {
  return (
    <PageShell>
      {/* Mission — DESIGN.md §1 */}
      <section className="max-w-3xl">
        <p className="text-muted-foreground mb-3 font-mono text-xs tracking-widest uppercase">
          Phase 0 · in progress
        </p>
        <h1 className="text-4xl font-semibold tracking-tight sm:text-5xl">
          Every name in the US census, open to everyone.
        </h1>
        <p className="text-muted-foreground mt-5 text-lg leading-relaxed">
          {SITE.mission}
        </p>
        <p className="text-muted-foreground mt-4 leading-relaxed">
          The historical population schedules are public-domain records, but no
          complete, openly licensed, name-searchable index of them exists.
          Ancestry's index is its moat. FamilySearch is free but login-walled,
          with no bulk data. IPUMS has full-count transcriptions with names, but
          the names are restricted-license only. CensusAPI is building the
          missing piece and giving it away.
        </p>
        <div className="mt-8 flex flex-wrap gap-3">
          <Button asChild>
            <Link to="/search">
              Search the first district
              <ArrowRight aria-hidden="true" />
            </Link>
          </Button>
          <Button asChild variant="outline">
            <Link to="/data">Bulk data (CC0)</Link>
          </Button>
          <Button asChild variant="outline">
            <Link to="/api">API status</Link>
          </Button>
          <Button asChild variant="ghost">
            <a href={SITE.repoUrl} target="_blank" rel="noreferrer">
              Follow along on GitHub
              <ExternalLink aria-hidden="true" />
            </a>
          </Button>
        </div>
      </section>

      {/* Non-affiliation disclaimer — DESIGN.md §8, deliberately above the fold. */}
      <NonAffiliationNotice className="mt-10 max-w-3xl" />

      <Separator className="my-14" />

      {/* Phase-0 status — real, verifiable state. */}
      <section>
        <h2 className="text-2xl font-semibold tracking-tight">
          Where the project actually is
        </h2>
        <p className="text-muted-foreground mt-3 max-w-3xl leading-relaxed">
          Phase 0 takes a single 1940 enumeration district end-to-end — image to
          cells to rows to households to graded Parquet — to produce the error
          rate and cost-per-page that decide whether the rest is worth doing.
          Status below reflects what is committed to the repository today.
        </p>

        <div className="mt-8 grid gap-4 sm:grid-cols-2">
          {PHASE_0_STATUS.map((item) => (
            <Card key={item.title}>
              <CardHeader>
                <div className="flex items-start justify-between gap-3">
                  <CardTitle className="text-base leading-snug">
                    {item.title}
                  </CardTitle>
                  <StatusBadge state={item.state} />
                </div>
              </CardHeader>
              <CardContent className="text-muted-foreground text-sm leading-relaxed">
                <p>{item.detail}</p>
                {item.issue ? (
                  <p className="mt-3">
                    <a
                      className="hover:text-foreground underline underline-offset-4"
                      href={repoIssue(item.issue)}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Tracking issue #{item.issue}
                    </a>
                  </p>
                ) : null}
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* The concrete first work unit. */}
      <section className="mt-12">
        <Card>
          <CardHeader>
            <CardTitle>
              First work unit: ED {PHASE_0.ed}, {PHASE_0.county} ({PHASE_0.year})
            </CardTitle>
            <CardDescription>
              {PHASE_0.township} — chosen because a documented family-tree
              household inside it gives free, eyeball-verifiable ground truth.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <dl className="grid gap-x-8 gap-y-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <dt className="text-muted-foreground">Images fetched</dt>
                <dd className="mt-1 font-medium">
                  {PHASE_0.imageCount} ({PHASE_0.schedulePages} schedule pages +{" "}
                  {PHASE_0.edDescriptionSheets} ED-description sheet)
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Source</dt>
                <dd className="mt-1 font-medium">
                  NARA{" "}
                  <code className="font-mono text-xs">s3://nara-1940-census</code>{" "}
                  (public, anonymous)
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Roll / frames</dt>
                <dd className="mt-1 font-mono text-xs font-medium">
                  {PHASE_0.roll} · {PHASE_0.frames}
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Transcription</dt>
                <dd className="mt-1 font-medium">
                  Names, ages and birthplaces are searchable as an unchecked preview
                </dd>
              </div>
            </dl>
            <p className="text-muted-foreground mt-6 text-sm leading-relaxed">
              Every image is SHA256-pinned in a committed manifest —{" "}
              <a
                className="hover:text-foreground font-mono text-xs underline underline-offset-4"
                href={repoPath(PHASE_0.manifestPath)}
                target="_blank"
                rel="noreferrer"
              >
                {PHASE_0.manifestPath}
              </a>{" "}
              — and the full write-up, including why this district was chosen and
              the exact bucket layout, is in{" "}
              <a
                className="hover:text-foreground font-mono text-xs underline underline-offset-4"
                href={repoPath(PHASE_0.writeupPath)}
                target="_blank"
                rel="noreferrer"
              >
                {PHASE_0.writeupPath}
              </a>
              .
            </p>
          </CardContent>
        </Card>
      </section>

      {/* What changed in the latest read. */}
      <section className="mt-14">
        <h2 className="text-2xl font-semibold tracking-tight">
          The latest read is more accurate
        </h2>
        <p className="text-muted-foreground mt-3 max-w-3xl leading-relaxed">
          In December 2026 we re-read the whole district. Two things changed:
          newer vision models, and a fix to how cells are cut out of the page.
          The microfilm pages are slightly tilted, so some cells used to show
          part of the line above.
        </p>

        <div className="mt-8 grid gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="text-base leading-snug">
                Correct out of {REREAD.checkedCells} check cells
              </CardTitle>
              <CardDescription>
                Six columns with a fixed set of answers, such as class of
                worker and highest grade completed. The check answers were written by an AI
                model working from the page images, not by a person.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <dl className="divide-y text-sm">
                {REREAD.rows.map((row) => (
                  <div
                    key={row.name}
                    className="flex items-baseline justify-between gap-4 py-2"
                  >
                    <dt className="text-muted-foreground">{row.name}</dt>
                    <dd className="font-medium tabular-nums">{row.correct}</dd>
                  </div>
                ))}
              </dl>
              <p className="text-muted-foreground mt-4 text-sm leading-relaxed">
                Names are still the hard part. The two December models agree on{" "}
                {REREAD.readersAgreePct}% of all cells but give the same name
                only {REREAD.namesAgreePct}% of the time, and we do not yet have
                a measured accuracy for names.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base leading-snug">
                What the crop fix does
              </CardTitle>
              <CardDescription>
                Three “class of worker” cells, as the model saw them.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-3 gap-4">
                {REREAD.examples.map((ex) => (
                  <div key={ex.id} className="space-y-3">
                    {(["before", "after"] as const).map((when) => (
                      <figure key={when}>
                        <img
                          src={`/images/crop-${ex.id}-${when}.png`}
                          alt={`Census cell crop ${when} the fix, read as ${ex[when]}`}
                          width={180}
                          height={180}
                          className="w-full rounded border"
                        />
                        <figcaption className="text-muted-foreground mt-1 text-xs">
                          {when === "before" ? "August" : "December"}:{" "}
                          <span className="text-foreground font-medium">
                            {ex[when]}
                          </span>
                        </figcaption>
                      </figure>
                    ))}
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        </div>
        <p className="text-muted-foreground mt-4 text-sm">
          <a
            className="hover:text-foreground underline underline-offset-4"
            href={repoPath(REREAD.writeupPath)}
            target="_blank"
            rel="noreferrer"
          >
            Full results and limits
          </a>
        </p>
      </section>

      {/* How the transcription is meant to stay affordable. */}
      <section className="mt-14">
        <h2 className="text-2xl font-semibold tracking-tight">
          How it stays affordable
        </h2>
        <p className="text-muted-foreground mt-3 max-w-3xl leading-relaxed">
          A tiered transcription ladder, with one enumeration district as the
          unit of work: independent, idempotent, and — for 1940 — objectively
          gradeable against a free human index. Every model generation moves
          volume down the ladder, and a re-run touches only the uncertain cells,
          never the settled majority.
        </p>
        <ol className="mt-6 grid gap-4 sm:grid-cols-3">
          {[
            {
              tier: "Tier 1",
              label: "Read everything, near-free",
              body: "Conventional OCR or a small fine-tuned vision model reads every cell. The 1940 form is fixed and printed, so layout is known per year.",
            },
            {
              tier: "Tier 2",
              label: "Re-read only the doubtful cells",
              body: "A capable vision model handles just the low-confidence cells — mostly names and places, the parts that actually matter.",
            },
            {
              tier: "Tier 3",
              label: "Adjudicate disagreements",
              body: "A frontier model (later, a human correction queue) sees only the cells where two independent reads disagree.",
            },
          ].map((t) => (
            <li key={t.tier}>
              <Card className="h-full">
                <CardHeader>
                  <p className="text-muted-foreground font-mono text-xs tracking-widest uppercase">
                    {t.tier}
                  </p>
                  <CardTitle className="text-base leading-snug">
                    {t.label}
                  </CardTitle>
                </CardHeader>
                <CardContent className="text-muted-foreground text-sm leading-relaxed">
                  {t.body}
                </CardContent>
              </Card>
            </li>
          ))}
        </ol>
      </section>

      {/* Agent-first pitch. */}
      <section className="mt-14 max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">
          Built for agents as well as people
        </h2>
        <p className="text-muted-foreground mt-3 leading-relaxed">
          Most genealogy sites serve <code className="font-mono text-xs">Disallow: /</code>{" "}
          to AI crawlers, which makes genealogy a natural agent workload with no
          legitimate data source. The plan here is the opposite: stable person and
          page identifiers, per-cell confidence in every response, documented and
          honest rate limits, an MCP server, and a machine-readable{" "}
          <a
            className="hover:text-foreground font-mono text-xs underline underline-offset-4"
            href="/llms.txt"
          >
            /llms.txt
          </a>{" "}
          describing the whole surface.
        </p>
      </section>
    </PageShell>
  );
}
