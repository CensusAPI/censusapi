import { Download, ExternalLink, FileWarning } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { PageHeading, PageShell } from "@/components/page-shell";
import { PAPER, SITE, repoPath } from "@/lib/site";

/**
 * The research working draft (see PAPER in lib/site.ts). The page's one job
 * beyond hosting the PDF is to be unambiguous that this is a draft: the status
 * notice renders above the fold, before any result is quoted.
 */
export default function PaperPage() {
  return (
    <PageShell>
      <PageHeading
        eyebrow={`Research · ${PAPER.seriesLabel} · ${PAPER.version}`}
        title={PAPER.title}
        lede={PAPER.subtitle}
      />

      <p className="text-muted-foreground mt-4 text-sm">
        {PAPER.author} · {PAPER.updated} · DOI{" "}
        <a
          className="hover:text-foreground font-mono text-xs underline underline-offset-4"
          href={PAPER.doiUrl}
          target="_blank"
          rel="noreferrer"
        >
          {PAPER.doi}
        </a>
      </p>

      {/* Preprint status — deliberately above the abstract and the download. */}
      <aside
        className="bg-muted/50 text-muted-foreground mt-8 max-w-3xl rounded-lg border p-4 text-sm"
        aria-label="Preprint status"
      >
        <p className="text-foreground mb-1 flex items-center gap-2 font-medium">
          <FileWarning className="size-4 shrink-0" aria-hidden="true" />
          Open technical-report preprint (not peer-reviewed)
        </p>
        <p>
          {PAPER.status} Cite this version via{" "}
          <a
            className="hover:text-foreground font-mono text-xs underline underline-offset-4"
            href={PAPER.doiUrl}
            target="_blank"
            rel="noreferrer"
          >
            {PAPER.doi}
          </a>{" "}
          (or concept DOI{" "}
          <code className="font-mono text-xs">{PAPER.conceptDoi}</code> for the
          latest revision). Future measurements in the CensusAPI series will
          appear as numbered companion reports on Zenodo.
        </p>
      </aside>

      <div className="mt-8 flex flex-wrap gap-3">
        <Button asChild>
          <a href={PAPER.pdfPath}>
            Download PDF
            <Download aria-hidden="true" />
          </a>
        </Button>
        <Button asChild variant="outline">
          <a href={PAPER.zenodoUrl} target="_blank" rel="noreferrer">
            Zenodo ({PAPER.doi})
            <ExternalLink aria-hidden="true" />
          </a>
        </Button>
        <Button asChild variant="outline">
          <a
            href={repoPath(PAPER.repoDir)}
            target="_blank"
            rel="noreferrer"
          >
            LaTeX source &amp; figures
            <ExternalLink aria-hidden="true" />
          </a>
        </Button>
      </div>

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">Abstract</h2>
        <div className="text-muted-foreground mt-4 space-y-4 leading-relaxed">
          <p>
            Full-count historical censuses are locked behind a transcription
            problem: roughly 3.7 billion handwritten cells per decade, priced at
            frontier-API rates from a ~$100k optimized floor to $2.13M naive. We
            measure what the modern model spectrum actually delivers on 1940
            United States census microfilm, from a 24 MB census-trained CRNN to
            frontier vision–language models, under a common protocol. The
            domain-trained specialist wins on its own distribution — 93%
            edit-distance ≤ 1 on in-domain word snippets, against 70% for the
            best zero-shot open VLM (a figure that holds under two independent
            prompts) and ~83% for frontier APIs — yet it is structurally
            incapable on bordered cell crops and covers only four field types.
          </p>
          <p>
            Two LoRA fine-tunes of olmOCR-2-7B on confidence-filtered census
            crops close most of that gap: an $18 single-epoch run reaches 73.3%
            edit ≤ 1 on snippets, and a $48 scaled run (r=32, two epochs, 248k
            crops) reaches 86.7% on snippets — above the frontier APIs'
            cross-protocol ~83% — and 90.9% on a 2,000-sample held-out census
            test, while reading the raw bordered cells the CRNN scores 0% on
            (61.5% edit ≤ 1). The remaining 6.3-point snippet gap to the
            specialist is near-miss letterform confusion on hard cursive, two
            items on the 30-snippet benchmark.
          </p>
          <p>
            We also report a cautionary methodological result: a right-padding
            defect in an earlier evaluation harness silently zeroed short
            sequences, and the contaminated numbers reproduced exactly on rerun
            — reproducibility confirmed determinism, not validity; all numbers
            here are the corrected left-padded re-measurement. We chart a
            concrete path to close the remaining gap — index-aligned weak labels
            for all columns, classifier routing for mark-sense fields, and a
            two-tier deployment projected at $38.5–75.5k per decade against a
            measured $2.13M naive frontier-API baseline and its $97.7k optimized
            floor — and include a December 2026 postscript recording follow-up
            frontier-model retests, multi-row visual context, out-of-vocabulary
            limits on multi-word 1940 cells, and metered local Apple-silicon
            throughput.
          </p>
        </div>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">
          How this relates to the rest of the site
        </h2>
        <div className="text-muted-foreground mt-4 space-y-4 leading-relaxed">
          <p>
            The paper measures <em>models</em> on census handwriting benchmarks;
            it is the groundwork for choosing what will power the transcription
            pipeline. So far the pipeline has published one district, as an unchecked
            preview, and the{" "}
            <a
              className="hover:text-foreground underline underline-offset-4"
              href="/"
            >
              Phase-0 status
            </a>{" "}
            on the landing page remains the honest statement of where the
            project is. Everything the paper reports is reproducible from the{" "}
            <a
              className="hover:text-foreground underline underline-offset-4"
              href={SITE.repoUrl}
              target="_blank"
              rel="noreferrer"
            >
              repository
            </a>
            : evaluation harnesses, prompts, run records, and the LaTeX source
            live alongside the code.
          </p>
        </div>
      </section>
    </PageShell>
  );
}
