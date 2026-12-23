# censusapi.org — website

The public site for CensusAPI: Vite + React + TypeScript + Tailwind CSS v4 +
shadcn/ui, built to static files and served by the project's Cloudflare Worker.

This is a **self-contained npm project**. It has its own `package.json` and
`node_modules`, and is deliberately *not* wired into the repo-root `package.json`
(whose `npm test` runs the Python and Worker test suites). Run every command
below from `site/`, or with `npm --prefix site`.

## Commands

```bash
cd site
npm install          # or: npm --prefix site install
npm run dev          # local dev server with HMR (Vite), http://localhost:5173
npm run build        # tsc -b && vite build  ->  site/dist
npm run preview      # serve the production build locally
npm run lint         # oxlint
```

`npm run build` must stay green from a clean checkout — it is the only build the
deploy depends on.

From the repo root, `npm run site:build` wraps that: it runs `npm --prefix site
ci` first, unconditionally, so the installed tree always matches
`site/package-lock.json`. It deliberately does *not* check whether
`site/node_modules` merely exists — an existence check silently skips the
reinstall after the lockfile changes, and the build then runs against a stale
tree. `npm ci` costs ~2s here, which is not worth a staleness bug.

## Dependency audits

```bash
npm run site:audit        # from the repo root
```

`npm audit` alone is not a gate: it exits non-zero for as long as any advisory
is open, so an advisory that has been reviewed and judged not-applicable prints
`N high severity vulnerabilities` forever and teaches everyone to ignore audit
output. `npm run site:audit` (`scripts/audit-site.mjs`) turns it into a real
signal:

- Advisories reviewed and accepted as not-applicable live in
  `site/audit-exceptions.json`, each with its rationale. They are reported as
  accepted, with that rationale, and do not fail the run.
- Any **other** advisory at `moderate` or above fails (`--fail-on
  low|moderate|high|critical` to change the threshold). Exceptions are matched
  on advisory ID *and* package, so a different future advisory in an already-
  excepted package still fails.
- A stale exception — one npm no longer reports — also fails, so exceptions get
  deleted when the underlying dependency is fixed instead of accumulating.
- If `npm audit` cannot run at all (offline, registry error) the script exits
  `2`: inconclusive, not a pass.

`npm run site:build` passes `--no-audit` to the install step for the same
reason — the install-time summary is not a gate and was only ever noise.
`npm run site:audit` is the gate, and it runs as part of `npm run check:all`.

There is one accepted exception today: `GHSA-qwww-vcr4-c8h2` against
`react-router` — an RSC-mode CSRF bypass that this app cannot hit (static SPA,
no RSC, no loaders/actions/server runtime), and for which no patched 7.x exists.
See `site/audit-exceptions.json` for the full reasoning and issue #36 for the
tracked v8 migration that will remove it.

## How this is served

The repo root's `wrangler.jsonc` declares a static-assets binding:

```jsonc
"assets": {
  "directory": "./site/dist",
  "binding": "ASSETS",
  "not_found_handling": "single-page-application"
}
```

Cloudflare matches **static assets first**: a request for a real file in
`site/dist` (`/`, `/assets/*`, `/llms.txt`, `/favicon.svg`) is served by the
assets handler and never reaches the Worker. Only paths with no matching asset —
client routes like `/data`, `/api`, and `/account`, plus unknown paths — are
passed to the Worker (`workers/api/src/index.ts`), whose response is **final**.
The Worker answers `/healthz` and `/v1/*` itself and returns
`env.ASSETS.fetch(request)` for everything else, which is what applies `not_found_handling: "single-page-application"` and
serves `index.html` so the client-side router renders the page (including its own
404 page, under an HTTP 200).

Consequences worth remembering:

- **Build before validating or deploying.** `wrangler deploy --dry-run`
  (`npm run cf:validate` at the repo root) fails if `site/dist` does not exist.
  Order: `npm --prefix site run build`, then `npm run cf:validate`.
- **Changing `outDir`** in `vite.config.ts` means changing `assets.directory` in
  `wrangler.jsonc` too.
- **New Worker routes shadow site routes.** The API is namespaced under `/v1/*`
  exactly so it cannot shadow the `/api` docs page or the `/account` client
  route. If the Worker ever owned `/api`, the React `/api` page would stop being
  reachable. Pick paths deliberately. Add new
  routes *above* the final `env.ASSETS.fetch(request)` in the Worker, and never
  replace that fall-back with a plain 404 — doing so breaks every client route
  on a direct hit or refresh (in-app navigation keeps working, so the breakage
  is easy to miss in a browser).
- **`npm run dev` is the frontend workflow, but it cannot verify routing.** Vite
  has its own SPA fallback, so client routes resolve there regardless. To check
  how paths actually resolve on Cloudflare, run `npx wrangler dev --local` from
  the repo root after `npm run site:build` — it needs no credentials, and local
  mode simulates KV and D1 without validating the placeholder `API_METERING` /
  `CENSUS_DB` ids. See `docs/cloudflare.md` for the curl checklist (including
  applying the D1 migration locally, which the `/v1/*` routes need).
- **The `/account` page calls the API.** It is a static asset like every other
  page, but it issues keys and reads usage via same-origin `fetch` to `/v1/*`
  (`site/src/lib/api.ts`). Under `npm run dev` those calls 404, because Vite is
  not the Worker — use `wrangler dev` to exercise them.

Deploying for real (`npm run cf:deploy`) requires Cloudflare credentials and is
an operator step — see `docs/cloudflare.md`.

## Layout

```
site/
├─ public/
│  ├─ llms.txt            # agent-facing project summary, served at /llms.txt
│  ├─ papers/             # research working-draft PDF(s), served at /papers/*
│  └─ favicon.svg
├─ src/
│  ├─ App.tsx             # routes: /, /data, /api, /economics, /paper, /account, 404
│  ├─ main.tsx            # BrowserRouter mount
│  ├─ index.css           # Tailwind v4 entry + shadcn theme tokens (@theme inline)
│  ├─ components/
│  │  ├─ ui/              # shadcn/ui components (owned source, safe to edit)
│  │  └─ …                # site header/footer, page shell, status badge, disclaimer
│  ├─ lib/
│  │  ├─ site.ts          # the facts the site states publicly — single source of truth
│  │  ├─ api.ts           # same-origin client for the Worker's /v1/* endpoints
│  │  └─ utils.ts         # cn() helper
│  └─ pages/              # home, data, api, economics, paper, account, not-found
└─ components.json        # shadcn/ui CLI config (style: new-york, base color: stone)
```

Tailwind v4 is configured **CSS-first**: there is no `tailwind.config.js`; the
theme lives in `src/index.css` under `@theme inline`.

Add more shadcn/ui components as pages need them:

```bash
cd site && npx shadcn@latest add dialog table
```

## Content rules

`src/lib/site.ts` holds the project facts (Phase-0 progress, counts, paths) so
they are stated once. Two standing constraints on content, both from
`DESIGN.md` §8:

1. **Never claim unfinished work is done.** The status badges have exactly three
   states (`done` / `in-progress` / `planned`); `done` means merged and
   verifiable in the repository. The `/api` page documents that the API is not
   live rather than inventing endpoints.
2. **Keep the non-affiliation disclaimer prominent.** The Census Bureau
   disclaimer renders inline on the landing page (`NonAffiliationNotice`), not
   only in the footer.

When Phase-0 numbers change, update `src/lib/site.ts` and `public/llms.txt`
together — they state the same facts to humans and to agents.
