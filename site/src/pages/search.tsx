import { useDeferredValue, useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { Button } from "@/components/ui/button";
import { PageHeading, PageShell } from "@/components/page-shell";
import {
  PREVIEW_BASE,
  search,
  type Match,
  type Person,
  type Preview,
  type PreviewPage,
} from "@/lib/preview";

const EXAMPLES = ["Longbottom", "Glenn Ehlers", "Thorndyke"];
const STEP = 20;

/** A window onto the page strip, centred on one person's row. */
function Handwriting({ person, page, rows }: { person: Person; page: PreviewPage; rows: number }) {
  const shown = Math.min(1, page.row * rows);
  const top = Math.min(Math.max(0, person.y - shown / 2), 1 - shown);
  const rowTop = ((person.y - page.row / 2 - top) / shown) * 100;
  return (
    <div
      className="relative w-full overflow-hidden rounded-sm border bg-muted"
      style={{ aspectRatio: `${page.width} / ${page.height * shown}` }}
    >
      <img
        src={`${PREVIEW_BASE}/${page.image}`}
        width={page.width}
        height={page.height}
        loading="lazy"
        alt={`Census page, line ${person.line}: the handwritten entry read as ${person.given} ${person.surname}`}
        className="absolute inset-x-0 top-0 h-auto w-full"
        style={{ transform: `translateY(${-top * 100}%)` }}
      />
      <div className="absolute inset-x-0 top-0 bg-background/60" style={{ height: `${Math.max(0, rowTop)}%` }} />
      <div
        className="absolute inset-x-0 bottom-0 bg-background/60"
        style={{ height: `${Math.max(0, 100 - rowTop - (page.row / shown) * 100)}%` }}
      />
    </div>
  );
}

function facts(p: Person): string {
  const sex = p.sex === "F" ? "female" : p.sex === "M" ? "male" : "";
  return [
    p.relationship,
    sex,
    p.age && `age ${p.age}`,
    p.place_of_birth && `born in ${p.place_of_birth}`,
  ]
    .filter(Boolean)
    .join(", ");
}

function Result({ match, page }: { match: Match; page: PreviewPage }) {
  const [wide, setWide] = useState(false);
  const p = match.person;
  return (
    <li className="grid gap-4 border-t py-6 md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <div>
        <h3 className="text-lg font-semibold">
          {p.given} {p.surname}
        </h3>
        <p className="mt-1 text-sm">{facts(p)}</p>
        <p className="text-muted-foreground mt-2 text-sm">
          {p.inferred ? "Surname taken from a row above. " : ""}
          {p.also.length > 0 ? `Also read as ${p.also.join(", ")}.` : ""}
        </p>
      </div>
      <div>
        <Handwriting person={p} page={page} rows={wide ? 7 : 1.9} />
        <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-sm">
          <button
            type="button"
            className="cursor-pointer underline underline-offset-4"
            aria-expanded={wide}
            onClick={() => setWide(!wide)}
          >
            {wide ? "Show one row" : "Show the rows around it"}
          </button>
          <a className="underline underline-offset-4" href={page.source} target="_blank" rel="noreferrer">
            Full page at NARA, line {p.line}
          </a>
        </div>
      </div>
    </li>
  );
}

export default function SearchPage() {
  const [params, setParams] = useSearchParams();
  const text = params.get("q") ?? "";
  const query = useDeferredValue(text);
  const [data, setData] = useState<Preview | null>(null);
  const [failed, setFailed] = useState(false);
  const [limit, setLimit] = useState(STEP);

  useEffect(() => {
    const abort = new AbortController();
    fetch(`${PREVIEW_BASE}/people.json`, { signal: abort.signal })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: Preview) => setData(d))
      .catch(() => {
        if (!abort.signal.aborted) setFailed(true);
      });
    return () => abort.abort();
  }, []);

  const matches = useMemo(() => (data ? search(data.people, query) : []), [data, query]);
  const setText = (next: string) => {
    setLimit(STEP);
    setParams(next ? { q: next } : {}, { replace: true });
  };
  const asked = query.trim() !== "";

  return (
    <PageShell>
      <PageHeading
        eyebrow="Preview"
        title="Search one 1940 census district"
        lede="Names from Sullivan Township, Livingston County, Illinois (enumeration district 53-51), read from the handwritten pages by an AI model."
      />
      <p className="mt-4 max-w-3xl leading-relaxed">
        <strong>Many names are misspelled.</strong> A person has checked only one household, so
        compare each result with the handwriting beside it. The search allows for different
        spellings.
      </p>

      <form role="search" className="mt-8 max-w-xl" onSubmit={(e) => e.preventDefault()}>
        <label htmlFor="name" className="font-medium">
          Name
        </label>
        <input
          id="name"
          type="search"
          value={text}
          onChange={(e) => setText(e.target.value)}
          autoComplete="off"
          spellCheck={false}
          className="border-foreground/40 bg-background focus-visible:ring-foreground mt-2 block w-full rounded-md border px-3 py-2.5 text-lg outline-none focus-visible:ring-2"
        />
        <p className="text-muted-foreground mt-2 text-sm">
          First name, last name or both. Try{" "}
          {EXAMPLES.map((name, i) => (
            <span key={name}>
              {i > 0 ? (i === EXAMPLES.length - 1 ? " or " : ", ") : ""}
              <button
                type="button"
                className="text-foreground cursor-pointer underline underline-offset-4"
                onClick={() => setText(name)}
              >
                {name}
              </button>
            </span>
          ))}
          .
        </p>
      </form>

      <section className="mt-8" aria-label="Results">
        <p role="status" className="min-h-6">
          {failed
            ? "The names could not be loaded. Reload the page to try again."
            : !data
              ? "Loading names…"
              : !asked
                ? `${data.people.length} people on ${data.pages.length} pages.`
                : matches.length === 0
                  ? `No one with a name like “${query.trim()}” in this district. Try only the last name, or another spelling.`
                  : `${matches.length} ${matches.length === 1 ? "person" : "people"}, closest spelling first.`}
        </p>
        {data && matches.length > 0 ? (
          <>
            <ul className="mt-4">
              {matches.slice(0, limit).map((m) => (
                <Result key={m.person.id} match={m} page={data.pages[m.person.page]} />
              ))}
            </ul>
            {matches.length > limit ? (
              <Button variant="outline" onClick={() => setLimit(limit + STEP)}>
                Show {Math.min(STEP, matches.length - limit)} more
              </Button>
            ) : null}
          </>
        ) : null}
      </section>

      <section className="mt-14 max-w-3xl space-y-3 border-t pt-8 leading-relaxed">
        <h2 className="text-xl font-semibold tracking-tight">Use the data</h2>
        <p>
          Download all of it as{" "}
          <a className="underline underline-offset-4" href={`${PREVIEW_BASE}/people.csv`} download>
            CSV
          </a>{" "}
          or{" "}
          <a className="underline underline-offset-4" href={`${PREVIEW_BASE}/people.json`} download>
            JSON
          </a>
          . It is CC0, so you can use it for anything. Please keep the note that it is an unchecked
          machine reading.
        </p>
        <p className="text-muted-foreground">
          The page images are public records from the National Archives. The{" "}
          <Link className="underline underline-offset-4" to="/data">
            data page
          </Link>{" "}
          explains what else is available.
        </p>
      </section>
    </PageShell>
  );
}
