import type { ReactNode } from "react";
import { Separator } from "@/components/ui/separator";
import { PageHeading, PageShell } from "@/components/page-shell";
import { ECONOMICS as E, PHASE_0, REREAD, repoPath } from "@/lib/site";

const usd = (n: number, digits = 0) =>
  n.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

const num = (n: number) => n.toLocaleString("en-US");

/**
 * A single headline figure. Deliberately not a chart: these values span four
 * orders of magnitude and readers need the exact number, which is the case the
 * form heuristic sends to a stat tile rather than to bars.
 */
function Stat({
  value,
  label,
  sub,
}: {
  value: string;
  label: string;
  sub?: string;
}) {
  return (
    <div className="rounded-lg border p-5">
      <div className="text-3xl font-semibold tracking-tight tabular-nums">
        {value}
      </div>
      <div className="mt-1 text-sm font-medium">{label}</div>
      {sub ? (
        <div className="text-muted-foreground mt-1 text-xs leading-relaxed">
          {sub}
        </div>
      ) : null}
    </div>
  );
}

/** Wide tables must scroll in their own box rather than the page body. */
function TableWrap({ children }: { children: ReactNode }) {
  return (
    <div className="mt-6 overflow-x-auto">
      <table className="w-full min-w-[34rem] text-sm">{children}</table>
    </div>
  );
}

const TH = ({
  children,
  right,
}: {
  children: ReactNode;
  right?: boolean;
}) => (
  <th
    scope="col"
    className={`border-b py-2 pr-4 font-medium ${right ? "text-right" : "text-left"}`}
  >
    {children}
  </th>
);

const TD = ({
  children,
  right,
  strong,
}: {
  children: ReactNode;
  right?: boolean;
  strong?: boolean;
}) => (
  <td
    className={`border-b py-2 pr-4 ${right ? "text-right tabular-nums" : ""} ${
      strong ? "font-medium" : "text-muted-foreground"
    }`}
  >
    {children}
  </td>
);

function RepoLink({ path, children }: { path: string; children: ReactNode }) {
  return (
    <a
      className="hover:text-foreground font-mono text-xs underline underline-offset-4"
      href={repoPath(path)}
      target="_blank"
      rel="noreferrer"
    >
      {children}
    </a>
  );
}

export default function EconomicsPage() {
  return (
    <PageShell>
      <PageHeading
        eyebrow="Transcription economics"
        title="What it actually costs to read 3.7 million pages of handwriting"
        lede={
          <>
            Digitizing the 1940 census is not a hard research problem so much as
            an arithmetic one. The models can read the handwriting. The question
            is what it costs to make them do it{" "}
            <strong className="text-foreground">
              {E.nationalCells} times
            </strong>{" "}
            — and that number decides whether an open census index gets built at
            all. Every figure on this page is measured on real microfilm, or
            derived from a measurement by arithmetic shown here.
          </>
        }
      />

      <section className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          value={num(E.nationalPages)}
          label="Pages in the 1940 census"
          sub={`Roughly ${E.nationalPeople} people, handwritten by enumerators and photographed onto microfilm.`}
        />
        <Stat
          value={num(E.cellsPerPage)}
          label="Cells to read per page"
          sub="Measured, not assumed — the count that actually escalated to a reading model on a real district."
        />
        <Stat
          value={E.nationalCells}
          label="Total cells to transcribe"
          sub="The real unit of the problem. Per-cell price is what multiplies."
        />
        <Stat
          value={`${E.api.outputTokenSharePct}%`}
          label="Of API cost is the reply"
          sub="The rest is the images and the prompt. Shortening the reply saves the most."
        />
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl space-y-4 leading-relaxed">
        <h2 className="text-2xl font-semibold tracking-tight">
          The unit of work is a cell, not a page
        </h2>
        <p>
          A 1940 population schedule is a printed grid of 50 columns and 40 lines
          per side. Every person is a row; every fact about them — name, age,
          birthplace, occupation, income, where they lived in 1935 — is one
          handwritten cell. Cost scales with cells, so the first honest thing to
          do is count them.
        </p>
        <p className="text-muted-foreground">
          On the district we transcribed end to end — ED {PHASE_0.ed},{" "}
          {PHASE_0.county}, {E.ed.pages} pages — the pipeline found{" "}
          {num(E.ed.cellsTotal)} cells. Of the {num(E.ed.cellsReadable)} worth
          reading, {num(E.ed.cellsSettledTier1)} ({E.ed.tier1SharePct}%) were
          settled as blank by a cheap local check, and{" "}
          <strong className="text-foreground">
            {num(E.ed.cellsEscalated)}
          </strong>{" "}
          had to be read by a capable vision model. That is{" "}
          {num(E.cellsPerPage)} paid reads per page, and it is the number every
          projection below rests on.
        </p>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl space-y-4 leading-relaxed">
        <h2 className="text-2xl font-semibold tracking-tight">
          Conventional OCR contributes nothing to the reading
        </h2>
        <p>
          The intuitive way to make this cheap is a two-tier ladder: let ordinary
          OCR handle the easy cells and escalate only the hard ones. We measured
          it. Against the hand-verified household, conventional OCR (Tesseract)
          got <strong className="text-foreground">zero</strong> of 18 cells
          right. Not a tuning problem — sweeping page-segmentation modes and
          upscaling changed nothing. It is trained on print, and every valuable
          cell on this form is 1940 cursive on microfilm. Age{" "}
          <code className="font-mono text-xs">57</code> came back as{" "}
          <code className="font-mono text-xs">47</code> and{" "}
          <code className="font-mono text-xs">s°7</code>.
        </p>
        <p className="text-muted-foreground">
          It still earns its place, just not as a reader: it detects{" "}
          <em>which</em> cells have ink (settling {E.ed.tier1SharePct}% of them
          as blank for free), it registers the page geometry, and it finds
          household boundaries well enough to assemble {num(E.ed.households)}{" "}
          households from {num(E.ed.personRows)} person rows without reading a
          digit. But it moves no volume off the expensive tier. Essentially every
          written cell escalates — which is precisely why the arithmetic below is
          unforgiving.
        </p>
      </section>

      <Separator className="my-12" />

      <section>
        <h2 className="text-2xl font-semibold tracking-tight">
          Path A — commercial APIs
        </h2>
        <p className="text-muted-foreground mt-4 max-w-3xl leading-relaxed">
          Send each crop to a frontier vision model. This works today and is what
          produced our transcription of ED {PHASE_0.ed}. The rows below use
          tokens measured on that district, at list prices from December 2026.
          The first four use Claude Sonnet 5.6, each adding to the one above;
          the last uses Claude Haiku 5.5 with batch pricing and the shorter
          reply:
        </p>

        <TableWrap>
          <thead>
            <tr>
              <TH>Configuration</TH>
              <TH right>Checked</TH>
              <TH right>Per page</TH>
              <TH right>Illinois</TH>
              <TH right>1940 national</TH>
            </tr>
          </thead>
          <tbody>
            {[...E.api.ladder, E.api.small].map((row) => (
              <tr key={row.name}>
                <TD strong>{row.name}</TD>
                <TD right>{row.checked}</TD>
                <TD right>{usd(row.perPage, 3)}</TD>
                <TD right>{usd(row.illinois)}</TD>
                <TD right>{usd(row.national)}</TD>
              </tr>
            ))}
          </tbody>
        </TableWrap>

        <div className="mt-6 max-w-3xl space-y-4 leading-relaxed">
          <p>
            The full form costs{" "}
            <strong>{usd(E.api.ladder[0].national)}</strong> nationally at list
            price, far outside the {E.designEnvelope} envelope this project was
            designed around. Our own run cost more than the table shows:{" "}
            {usd(E.api.actualRunUsd, 2)} for {E.ed.pages} pages, or{" "}
            {usd(E.api.actualPerPage, 2)} a page, because the command-line tool
            we used also bills for prompt caching.
          </p>
          <p className="text-muted-foreground">
            An earlier version of this page put the full form at $0.57 a page.
            That was a projection, and it was too low: it assumed 25 tokens per
            reply, and the measured figure is 52.
          </p>
          <p className="text-muted-foreground">
            Three levers bring the cost down: batch pricing, a shorter reply,
            and reading only the columns people search. Together they reach{" "}
            <strong>{usd(E.api.leveredNational)}</strong>. The shorter reply
            scored 95 to 97 out of 103, in line with the standard reply. We have not run the batch service; that row is price
            arithmetic.
          </p>
          <p className="text-muted-foreground">
            The smallest model would read the full form for about{" "}
            {usd(E.api.small.national)}, but it gets roughly one check cell in
            four or five wrong. It may still be useful as a first pass, with a
            stronger model re-reading the doubtful cells.
          </p>
          <p className="text-muted-foreground">
            “Checked” is the number correct out of 103 cells in six
            fixed-answer columns, against answers written by an AI model rather
            than a person. It does not cover names. Method and token
            counts:{" "}
            <RepoLink path="docs/experiments/2026-12-22-two-reader-reread/README.md">
              docs/experiments/2026-12-22-two-reader-reread
            </RepoLink>
            .
          </p>
        </div>

        <h3 className="mt-10 text-xl font-semibold tracking-tight">
          Google Gemini — list-price estimates (not yet run)
        </h3>
        <p className="text-muted-foreground mt-3 max-w-3xl leading-relaxed">
          We have not yet run Google’s Gemini models on ED {PHASE_0.ed}, so
          there is no accuracy column below. The estimates project Google’s
          December 2026 Batch API rates (half of standard list price) onto the
          same measured district workload, using the terse{" "}
          <code className="font-mono text-xs">lines</code> reply (
          {E.google.outputTokensPerCell} output tokens per cell) and{" "}
          {E.google.batchSize} cells packed into one{" "}
          <code className="font-mono text-xs">high</code>-resolution composite
          image per request ({num(E.google.imageTokensPerSheetHigh)} image
          tokens per batch, or {E.google.packedInputTokensPerCell} input tokens
          per cell including the prompt):
        </p>

        <TableWrap>
          <thead>
            <tr>
              <TH>Model</TH>
              <TH right>Batch $/MTok</TH>
              <TH right>Per page</TH>
              <TH right>Illinois</TH>
              <TH right>1940 national</TH>
              <TH right>Indexed cols</TH>
            </tr>
          </thead>
          <tbody>
            {E.google.models.map((row) => (
              <tr key={row.modelId}>
                <TD strong>{row.name}</TD>
                <TD right>{row.batchRate}</TD>
                <TD right>{usd(row.perPage, 3)}</TD>
                <TD right>{usd(row.illinois)}</TD>
                <TD right>{usd(row.national)}</TD>
                <TD right>{usd(row.indexedNational)}</TD>
              </tr>
            ))}
          </tbody>
        </TableWrap>

        <div className="mt-6 max-w-3xl space-y-4 leading-relaxed">
          <p>
            <strong>Request shape decides the bill on Gemini.</strong> Unlike
            Claude, which scales small images down with pixel area, Gemini 3 and
            4 bill a fixed token floor per image part:{" "}
            {num(E.google.imageTokensPerCropLow)} tokens at{" "}
            <code className="font-mono text-xs">low</code> resolution and{" "}
            {num(E.google.imageTokensPerSheetHigh)} at the{" "}
            <code className="font-mono text-xs">high</code> default, regardless
            of how small a single cell crop is. Packing {E.google.batchSize}{" "}
            cells into one shared image — as the pipeline already does for
            ten-row name strips — puts{" "}
            <strong>Gemini Helium</strong> at{" "}
            {usd(E.google.models[2].perPage, 3)} a page (
            {usd(E.google.models[2].national)} full form,{" "}
            <strong>{usd(E.google.models[2].indexedNational)}</strong> for the
            indexed columns), roughly a third below Sonnet 5.6. Sending{" "}
            {E.google.batchSize} separate crop images instead raises Helium to{" "}
            {usd(E.google.heliumSeparateLow.perPage, 3)} a page (
            {usd(E.google.heliumSeparateLow.national)} full form) even at{" "}
            <code className="font-mono text-xs">low</code> resolution, and to{" "}
            {usd(E.google.heliumSeparateHigh.perPage, 3)} a page (
            {usd(E.google.heliumSeparateHigh.national)}) if left at the{" "}
            <code className="font-mono text-xs">high</code> default.
          </p>
          <p className="text-muted-foreground">
            The Flash-Lite models are the first commercial API options whose
            indexed-column projections ({usd(E.google.models[4].indexedNational)}{" "}
            to {usd(E.google.models[3].indexedNational)} nationally, or{" "}
            {usd(E.google.models[4].indexedIllinois)} to{" "}
            {usd(E.google.models[3].indexedIllinois)} for Illinois) fall inside
            the project’s original {E.designEnvelope} budget envelope. Whether
            they read 1940 microfilm cursive well enough to serve as a bulk
            reader — or as a cheap first pass ahead of Helium or Carbon on
            disagreements — has not been tested.
          </p>
          <p className="text-muted-foreground">
            Two billing caveats apply. First, Gemini bills thinking tokens at
            the output rate, and Gemini 4 defaults to{" "}
            <code className="font-mono text-xs">medium</code> (Carbon) or{" "}
            <code className="font-mono text-xs">high</code> (Neon, Helium)
            thinking while Flash-Lite defaults to{" "}
            <code className="font-mono text-xs">minimal</code>; the table
            assumes <code className="font-mono text-xs">minimal</code> or{" "}
            <code className="font-mono text-xs">low</code> thinking so total
            output stays near {E.google.outputTokensPerCell} tokens per cell.
            Second, Gemini 3.8 Flash carries a promotional batch rate of $0.375
            / $1.875 per MTok ({usd(E.google.flash38Intro.perPage, 3)}/page,{" "}
            {usd(E.google.flash38Intro.indexedNational)} indexed) through
            December 31, 2026, after which Google’s published schedule doubles
            it to $0.75 / $3.75 — identical to Gemini Helium.
          </p>
        </div>
      </section>

      <Separator className="my-12" />

      <section>
        <h2 className="text-2xl font-semibold tracking-tight">
          Path B — a fine-tuned open model on hardware you own
        </h2>
        <p className="text-muted-foreground mt-4 max-w-3xl leading-relaxed">
          Fine-tune an open vision model on census handwriting and run it
          locally. Then there is no per-cell price at all — only electricity and
          time. Measured on a single Apple M3 Ultra desktop at{" "}
          {E.local.cropsPerSecond} cells/second and{" "}
          {E.local.wattsMeasured} W (both metered, not estimated). These projections
          date from August, at 1,012 cells a page:
        </p>

        <TableWrap>
          <thead>
            <tr>
              <TH>Scope</TH>
              <TH right>Wall clock</TH>
              <TH right>Electricity</TH>
              <TH right>Same job via API</TH>
            </tr>
          </thead>
          <tbody>
            <tr>
              <TD strong>One district ({E.ed.pages} pages)</TD>
              <TD right>{E.local.edMinutes} min</TD>
              <TD right>{usd(E.local.edUsd, 3)}</TD>
              <TD right>~$17</TD>
            </tr>
            <tr>
              <TD strong>Illinois — all columns</TD>
              <TD right>{E.local.illinoisDays} days</TD>
              <TD right>{usd(E.local.illinoisUsd)}</TD>
              <TD right>{usd(E.api.ladder[2].illinois)}</TD>
            </tr>
            <tr className="bg-muted/40">
              <TD strong>Illinois — indexed columns only</TD>
              <TD right strong>
                {E.local.illinoisDaysSelective} days
              </TD>
              <TD right strong>
                {usd(E.local.illinoisUsdSelective)}
              </TD>
              <TD right strong>
                ~{usd(E.api.leveredIllinois)}
              </TD>
            </tr>
            <tr>
              <TD strong>1940 national</TD>
              <TD right>{E.local.nationalYears} years</TD>
              <TD right>{usd(E.local.nationalUsd)}</TD>
              <TD right>{usd(E.api.ladder[2].national)}</TD>
            </tr>
          </tbody>
        </TableWrap>

        <div className="mt-6 max-w-3xl space-y-4 leading-relaxed">
          <p>
            <strong>The constraint changes character.</strong> On hardware you
            already own, money stops being the limit — the Illinois pilot is{" "}
            {usd(E.local.illinoisUsdSelective)} to {usd(E.local.illinoisUsd)} of
            electricity, against about {usd(E.api.leveredIllinois)} for the
            optimized API path — and <em>wall-clock time</em> becomes the limit instead. The same
            pilot is three months to a year of continuous compute, against days
            on an API.
          </p>
          <p className="text-muted-foreground">
            So the real question for a project like this is not "can we afford
            it" but "is it urgent?" If it is not, patience is worth roughly{" "}
            {usd(E.api.leveredIllinois)} here. That also sets the honest limit: one desktop
            cannot do the whole country — {E.local.nationalYears} years is not a
            plan. National scale means many machines, rented GPUs, or a
            substantially faster serving stack.
          </p>
          <p className="text-muted-foreground">
            One consequence matters more than the projections: re-transcribing an
            entire district locally costs {usd(E.local.edUsd, 3)} and{" "}
            {E.local.edMinutes} minutes. Improving the model and re-reading the
            data is now something that can happen several times a day instead of
            being a budget decision — which is how this gets better over time.
          </p>
        </div>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl space-y-4 leading-relaxed">
        <h2 className="text-2xl font-semibold tracking-tight">
          What is still unresolved
        </h2>
        <p>
          Cost is only half the problem, and it is the half we have measured. The
          open question is accuracy at scale, and it is genuinely open.
        </p>
        <p className="text-muted-foreground">
          On the one household a person has verified, the December run reads 12
          of 13 cells exactly. On {REREAD.checkedCells} further cells checked by
          an AI model it gets 95 to 100 right, but those are fixed-answer
          columns, not names. Two strong models give the same name only{" "}
          {REREAD.namesAgreePct}% of the time. The fine-tuned local model is more uncertain
          still: it scores 91% on the academic benchmark it was trained toward
          and only 54% on our own bordered census cells, where the sample is 13
          cells and the uncertainty is wide enough that "barely works" and "works
          fine" are both inside it. Cheap inference does not make a model good
          enough, and we are not claiming it does.
        </p>
        <p className="text-muted-foreground">
          Closing that gap needs large-sample grading against a complete index
          rather than more arithmetic. Until then these are costs for a job whose
          quality is still being established — which is exactly why the accuracy
          tables will be published alongside the data, including where the
          pipeline is bad.
        </p>
      </section>

      <Separator className="my-12" />

      <section className="max-w-3xl">
        <h2 className="text-2xl font-semibold tracking-tight">
          Check the arithmetic yourself
        </h2>
        <p className="text-muted-foreground mt-4 leading-relaxed">
          Nothing here is an industry estimate. Every number traces to a run
          recorded in the repository, with the raw output committed alongside it.
        </p>
        <dl className="mt-6 space-y-4 leading-relaxed">
          <div>
            <dt className="font-medium">The live transcription run</dt>
            <dd className="text-muted-foreground mt-1">
              The December run, its costs and its limits:{" "}
              <RepoLink path="docs/experiments/2026-12-22-two-reader-reread/README.md">
                docs/experiments/2026-12-22-two-reader-reread
              </RepoLink>
              . The August run it replaces:{" "}
              <RepoLink path="docs/phase0.md">docs/phase0.md</RepoLink> §7.
            </dd>
          </div>
          <div>
            <dt className="font-medium">The local inference measurement</dt>
            <dd className="text-muted-foreground mt-1">
              Throughput sweep, metered power draw, and the projections above:{" "}
              <RepoLink path="docs/local-inference.md">
                docs/local-inference.md
              </RepoLink>
              , with raw results in{" "}
              <RepoLink path="eval/local">eval/local/</RepoLink>.
            </dd>
          </div>
          <div>
            <dt className="font-medium">Model comparisons</dt>
            <dd className="text-muted-foreground mt-1">
              Every engine tried on this imagery, including the failures:{" "}
              <RepoLink path="docs/tier2-model-matrix.md">
                docs/tier2-model-matrix.md
              </RepoLink>
              .
            </dd>
          </div>
          <div>
            <dt className="font-medium">The open accuracy gate</dt>
            <dd className="text-muted-foreground mt-1">
              Still to do: grading against the FamilySearch 1940 index, which
              covers every person in the district.
            </dd>
          </div>
        </dl>
      </section>
    </PageShell>
  );
}
