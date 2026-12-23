import { Download, ExternalLink, FileWarning } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { PageHeading, PageShell } from "@/components/page-shell";
import {
  SITE,
  TECHNICAL_REPORTS,
  type TechnicalReport,
  repoPath,
} from "@/lib/site";

function ReportSection({ report }: { report: TechnicalReport }) {
  return (
    <article id={report.id} className="max-w-3xl">
      <p className="text-muted-foreground font-mono text-xs uppercase tracking-wider">
        {report.seriesLabel} · {report.version}
      </p>
      <h2 className="mt-2 text-2xl font-semibold tracking-tight sm:text-3xl">
        {report.title}
      </h2>
      <p className="text-muted-foreground mt-1.5 text-lg leading-snug">
        {report.subtitle}
      </p>

      <p className="text-muted-foreground mt-3 text-sm">
        {report.author} · {report.updated}
        {report.doi && report.doiUrl ? (
          <>
            {" "}
            · DOI{" "}
            <a
              className="hover:text-foreground font-mono text-xs underline underline-offset-4"
              href={report.doiUrl}
              target="_blank"
              rel="noreferrer"
            >
              {report.doi}
            </a>
          </>
        ) : null}
      </p>

      <div className="mt-6 flex flex-wrap gap-3">
        <Button asChild>
          <a href={report.pdfPath}>
            Download PDF
            <Download aria-hidden="true" />
          </a>
        </Button>
        {report.zenodoUrl && report.doi ? (
          <Button asChild variant="outline">
            <a href={report.zenodoUrl} target="_blank" rel="noreferrer">
              Zenodo ({report.doi})
              <ExternalLink aria-hidden="true" />
            </a>
          </Button>
        ) : null}
        <Button asChild variant="outline">
          <a
            href={repoPath(report.repoDir)}
            target="_blank"
            rel="noreferrer"
          >
            LaTeX source &amp; figures
            <ExternalLink aria-hidden="true" />
          </a>
        </Button>
      </div>

      <p className="text-muted-foreground mt-4 text-xs">
        {report.status}
        {report.doi && report.doiUrl && report.conceptDoi ? (
          <>
            {" "}
            Cite via{" "}
            <a
              className="hover:text-foreground font-mono underline underline-offset-4"
              href={report.doiUrl}
              target="_blank"
              rel="noreferrer"
            >
              {report.doi}
            </a>{" "}
            (concept DOI{" "}
            <code className="font-mono">{report.conceptDoi}</code>).
          </>
        ) : null}
      </p>

      <h3 className="mt-8 text-lg font-semibold tracking-tight">Abstract</h3>
      <div className="text-muted-foreground mt-3 space-y-4 leading-relaxed">
        {report.abstractParagraphs.map((paragraph, idx) => (
          <p key={idx}>{paragraph}</p>
        ))}
      </div>
    </article>
  );
}

/**
 * The CensusAPI Technical Report series (see TECHNICAL_REPORTS in lib/site.ts).
 * Status caveats render above the fold before any benchmark result is quoted.
 */
export default function PaperPage() {
  return (
    <PageShell>
      <PageHeading
        eyebrow="Research · Technical Report Series"
        title="CensusAPI Technical Reports"
        lede="Empirical measurements on 1940 census microfilm: model benchmarks, page-registration geometry, multi-row visual context, and local Apple-silicon serving."
      />

      {/* Preprint status — deliberately above the abstracts and downloads. */}
      <aside
        className="bg-muted/50 text-muted-foreground mt-8 max-w-3xl rounded-lg border p-4 text-sm"
        aria-label="Preprint status"
      >
        <p className="text-foreground mb-1 flex items-center gap-2 font-medium">
          <FileWarning className="size-4 shrink-0" aria-hidden="true" />
          Open technical-report preprints (CC BY 4.0, not peer-reviewed)
        </p>
        <p>
          Each report in the CensusAPI series documents reproducible
          measurements backed by committed run records in the repository and is
          archived on Zenodo under CC BY 4.0. Jump to{" "}
          {TECHNICAL_REPORTS.map((r, i) => (
            <span key={r.id}>
              {i > 0 ? " or " : null}
              <a
                className="text-foreground font-medium underline underline-offset-4"
                href={`#${r.id}`}
              >
                {r.seriesLabel}
              </a>
            </span>
          ))}
          .
        </p>
      </aside>

      {TECHNICAL_REPORTS.map((report) => (
        <div key={report.id}>
          <Separator className="my-12" />
          <ReportSection report={report} />
        </div>
      ))}

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">
          How these reports relate to the rest of the site
        </h2>
        <div className="text-muted-foreground mt-4 space-y-4 leading-relaxed">
          <p>
            These reports measure <em>models, geometry, and serving systems</em>{" "}
            on census microfilm benchmarks; they are the engineering groundwork
            for the transcription pipeline. So far the pipeline has published
            one district as an unchecked preview, and the{" "}
            <a
              className="hover:text-foreground underline underline-offset-4"
              href="/"
            >
              Phase-0 status
            </a>{" "}
            on the landing page remains the honest statement of where the
            corpus stands. Everything quoted here is reproducible from the{" "}
            <a
              className="hover:text-foreground underline underline-offset-4"
              href={SITE.repoUrl}
              target="_blank"
              rel="noreferrer"
            >
              repository
            </a>
            : evaluation harnesses, registration calibration reports, prompts,
            run records, and standalone LaTeX sources live alongside the code.
          </p>
        </div>
      </section>
    </PageShell>
  );
}
