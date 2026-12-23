import { Link } from "react-router";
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
import { PHASE_0, repoPath } from "@/lib/site";

export default function DataPage() {
  return (
    <PageShell>
      <PageHeading
        eyebrow="Bulk data"
        title="The data is CC0. Forever. No gate."
        lede={
          <>
            Every transcription, index, and accuracy table this project produces
            is released into the public domain under CC0 1.0 — no account, no API
            key, no login, no click-through licence, no non-commercial clause, and
            no takebacks.
          </>
        }
      />

      <section className="mt-10 max-w-3xl space-y-4 leading-relaxed">
        <p>
          This is a deliberate, permanent product decision, not an introductory
          offer: <strong>sell the service, never the data</strong>. Hosted search,
          batch endpoints, and commercial API volume are what may eventually cost
          money. The corpus itself is a public good, and the copy you download is
          as complete as the copy that powers the API.
        </p>
        <p className="text-muted-foreground">
          The reason is practical as much as ethical. An open corpus keeps allies
          — archivists, records-access advocates, demography labs, genealogy
          societies — and it removes any incentive to fork out of resentment. It
          also means the work survives this project: if CensusAPI disappears
          tomorrow, the data does not.
        </p>
      </section>

      <Separator className="my-12" />

      <section>
        <h2 className="text-2xl font-semibold tracking-tight">
          What you can download today
        </h2>
        <div className="mt-6 grid gap-4 sm:grid-cols-2">
          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">First district, preview</CardTitle>
                <StatusBadge state="in-progress" />
              </div>
              <CardDescription>
                Machine-read and unchecked. Many names are misspelled.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              <p>
                Name, relationship, sex, age and birthplace for the people of ED{" "}
                {PHASE_0.ed}, with other readings of each name and a link to the
                source page.
              </p>
              <p className="mt-3">
                <Link className="hover:text-foreground underline underline-offset-4" to="/search">
                  Search it
                </Link>
                , or download{" "}
                <a className="hover:text-foreground underline underline-offset-4" href="/preview/il-53-51/people.csv" download>
                  CSV
                </a>{" "}
                or{" "}
                <a className="hover:text-foreground underline underline-offset-4" href="/preview/il-53-51/people.json" download>
                  JSON
                </a>
                .
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">Image manifests</CardTitle>
                <StatusBadge state="done" />
              </div>
              <CardDescription>
                In the git repository right now, no credentials needed.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              <p>
                One JSON manifest per enumeration district: every source image
                key, byte size, and SHA256, plus provenance (bucket, region, how
                the district was enumerated, tool version). Enough to reproduce
                the exact input set for a transcription run, byte for byte.
              </p>
              <p className="mt-3">
                <a
                  className="hover:text-foreground font-mono text-xs underline underline-offset-4"
                  href={repoPath(PHASE_0.manifestPath)}
                  target="_blank"
                  rel="noreferrer"
                >
                  {PHASE_0.manifestPath}
                </a>{" "}
                — ED {PHASE_0.ed}, {PHASE_0.county}, {PHASE_0.imageCount} images.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">Source imagery</CardTitle>
                <StatusBadge state="done" />
              </div>
              <CardDescription>
                Already public — hosted by NARA, not by us.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              <p>
                The 1940 schedules live in the anonymous public bucket{" "}
                <code className="font-mono text-xs">s3://nara-1940-census</code>{" "}
                (region <code className="font-mono text-xs">us-east-2</code>), and
                1950 in <code className="font-mono text-xs">s3://nara-1950-census</code>.
                CensusAPI links to those images with provenance rather than
                re-hosting 15+ TB of them.
              </p>
              <p className="mt-3">
                The fetch tool in the repo (
                <code className="font-mono text-xs">scripts/fetch_1940_ed.py</code>
                ) pulls one district reproducibly and writes the manifest above.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">
                  Transcribed Parquet + accuracy tables
                </CardTitle>
                <StatusBadge state="planned" />
              </div>
              <CardDescription>
                The full release, with every column, is not published yet. Only one household has been checked by a person.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              <p>
                Planned shape, per district: versioned Parquet with one row per
                person, per-cell text, per-cell confidence and candidate
                alternates, household assembly, and provenance (model id, prompt
                version, image hash, timestamp). Accuracy tables ship alongside
                the data, per county, including where the pipeline is bad.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-start justify-between gap-3">
                <CardTitle className="text-base">
                  Hosted bulk release on R2
                </CardTitle>
                <StatusBadge state="planned" />
              </div>
              <CardDescription>
                Infrastructure code is in the repo; no public bucket exists yet.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-muted-foreground text-sm leading-relaxed">
              <p>
                Releases will be published to Cloudflare R2, which has zero
                egress fees — so full-corpus downloads cost this project nothing
                and can stay unmetered. Each release is a manifest listing every
                file with its SHA256 and byte count; the manifest uploads{" "}
                <em>last</em>, so a reader never sees a manifest pointing at
                objects that are not there yet.
              </p>
              <p className="mt-3">
                Uploader and format:{" "}
                <a
                  className="hover:text-foreground font-mono text-xs underline underline-offset-4"
                  href={repoPath("scripts/upload_r2.py")}
                  target="_blank"
                  rel="noreferrer"
                >
                  scripts/upload_r2.py
                </a>{" "}
                and{" "}
                <a
                  className="hover:text-foreground font-mono text-xs underline underline-offset-4"
                  href={repoPath("docs/cloudflare.md")}
                  target="_blank"
                  rel="noreferrer"
                >
                  docs/cloudflare.md
                </a>
                .
              </p>
            </CardContent>
          </Card>
        </div>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">
          Licence, in plain terms
        </h2>
        <dl className="mt-6 space-y-5 leading-relaxed">
          <div>
            <dt className="font-medium">Transcriptions and indexes — CC0 1.0</dt>
            <dd className="text-muted-foreground mt-1">
              Public-domain dedication. Copy, modify, redistribute, sell,
              fine-tune on it, mirror it, or fork the whole corpus. Attribution is
              appreciated and never required.
            </dd>
          </div>
          <div>
            <dt className="font-medium">Source images — already public domain</dt>
            <dd className="text-muted-foreground mt-1">
              Works of the US federal government held by NARA. This project adds
              no rights claim over them, and could not.
            </dd>
          </div>
          <div>
            <dt className="font-medium">Corrections come back in the open</dt>
            <dd className="text-muted-foreground mt-1">
              A correction mechanism is planned for a later phase. Corrections
              will be part of the same CC0 release, not a private layer that only
              the hosted service benefits from.
            </dd>
          </div>
          <div>
            <dt className="font-medium">Where CensusAPI stays honest</dt>
            <dd className="text-muted-foreground mt-1">
              Confidence is published rather than hidden. Machine transcription of
              handwritten microfilm will contain errors; the useful thing is
              knowing which cells to distrust, so per-cell confidence and
              measured per-column accuracy ship with the data.
            </dd>
          </div>
        </dl>
      </section>
    </PageShell>
  );
}
