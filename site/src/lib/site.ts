/**
 * Single source of truth for the facts the site states publicly.
 *
 * Everything here is verifiable in the repository — keep it that way. The
 * project's positioning (DESIGN.md §8) is to publish honest numbers rather than
 * overclaim, so nothing in this file should describe work that is not done.
 */

export const SITE = {
  name: "CensusAPI",
  domain: "censusapi.org",
  repoUrl: "https://github.com/CensusAPI/censusapi",
  /** DESIGN.md §1 — the mission, in one sentence. */
  mission:
    "The first open, machine-readable, name-searchable index of historical US census records (1850–1950): CC0 bulk data plus a hosted API that welcomes both humans and AI agents.",
} as const;

/** Repo paths quoted on the site, resolved to their canonical GitHub blob URL. */
export function repoPath(path: string): string {
  return `${SITE.repoUrl}/blob/main/${path}`;
}

export function repoIssue(n: number): string {
  return `${SITE.repoUrl}/issues/${n}`;
}

/**
 * The research paper (papers/census-reader.{version} in the repo), hosted on
 * the site as a WORKING DRAFT — the audited terminal revision of the current
 * writing pass. Wording (and possibly numbers) may still change in future
 * passes. When a new draft is posted, update `version` and `repoDir` here and
 * replace the file behind `pdfPath` (the URL is deliberately version-less so
 * links do not rot).
 */
export interface TechnicalReport {
  id: string;
  seriesLabel: string;
  title: string;
  subtitle: string;
  author: string;
  version: string;
  updated: string;
  doi?: string;
  conceptDoi?: string;
  doiUrl?: string;
  zenodoUrl?: string;
  status: string;
  pdfPath: string;
  repoDir: string;
  abstractParagraphs: readonly string[];
}

export const PAPER: TechnicalReport = {
  id: "report-1",
  seriesLabel: "Technical Report #1",
  title: "The Path to an Open Census Reading Model",
  subtitle:
    "Why Scale Loses to Domain Data on 1940s Handwriting, and How to Close the Gap",
  author: "Robb Walters, CensusAPI Project",
  version: "v11",
  updated: "December 2026",
  doi: "10.5281/zenodo.25571265",
  conceptDoi: "10.5281/zenodo.25571264",
  doiUrl: "https://doi.org/10.5281/zenodo.25571265",
  zenodoUrl: "https://zenodo.org/records/25571265",
  status:
    "Published on Zenodo as CensusAPI Technical Report #1 (preprint, CC BY 4.0) — not peer-reviewed.",
  pdfPath: "/papers/census-reader-draft.pdf",
  repoDir: "papers/census-reader.11",
  abstractParagraphs: [
    "Full-count historical censuses are locked behind a transcription problem: roughly 3.7 billion handwritten cells per decade, priced at frontier-API rates from a ~$100k optimized floor to $2.13M naive. We measure what the modern model spectrum actually delivers on 1940 United States census microfilm, from a 24 MB census-trained CRNN to frontier vision–language models, under a common protocol. The domain-trained specialist wins on its own distribution — 93% edit-distance ≤ 1 on in-domain word snippets, against 70% for the best zero-shot open VLM (a figure that holds under two independent prompts) and ~83% for frontier APIs — yet it is structurally incapable on bordered cell crops and covers only four field types.",
    "Two LoRA fine-tunes of olmOCR-2-7B on confidence-filtered census crops close most of that gap: an $18 single-epoch run reaches 73.3% edit ≤ 1 on snippets, and a $48 scaled run (r=32, two epochs, 248k crops) reaches 86.7% on snippets — above the frontier APIs' cross-protocol ~83% — and 90.9% on a 2,000-sample held-out census test, while reading the raw bordered cells the CRNN scores 0% on (61.5% edit ≤ 1). The remaining 6.3-point snippet gap to the specialist is near-miss letterform confusion on hard cursive, two items on the 30-snippet benchmark.",
    "We also report a cautionary methodological result: a right-padding defect in an earlier evaluation harness silently zeroed short sequences, and the contaminated numbers reproduced exactly on rerun — reproducibility confirmed determinism, not validity; all numbers here are the corrected left-padded re-measurement. We chart a concrete path to close the remaining gap — index-aligned weak labels for all columns, classifier routing for mark-sense fields, and a two-tier deployment projected at $38.5–75.5k per decade against a measured $2.13M naive frontier-API baseline and its $97.7k optimized floor — and include a December 2026 postscript recording follow-up frontier-model retests, multi-row visual context, out-of-vocabulary limits on multi-word 1940 cells, and metered local Apple-silicon throughput.",
  ],
};

export const PAPER_2: TechnicalReport = {
  id: "report-2",
  seriesLabel: "Technical Report #2",
  title: "Geometry, Context, and Local Silicon",
  subtitle:
    "Systems Lessons from End-to-End 1940 Census Microfilm Transcription",
  author: "Robb Walters, CensusAPI Project",
  version: "v1",
  updated: "December 2026",
  doi: "10.5281/zenodo.25574451",
  conceptDoi: "10.5281/zenodo.25574450",
  doiUrl: "https://doi.org/10.5281/zenodo.25574451",
  zenodoUrl: "https://zenodo.org/records/25574451",
  status:
    "Published on Zenodo as CensusAPI Technical Report #2 (preprint, CC BY 4.0) — not peer-reviewed.",
  pdfPath: "/papers/census-pipeline-v1.pdf",
  repoDir: "papers/census-pipeline.1",
  abstractParagraphs: [
    "Isolated-crop handwriting benchmarks identify which model architectures can read 1940s cursive, but deploying an end-to-end transcription pipeline across complete NARA T627 microfilm schedules exposes systems bottlenecks that outweigh raw model scale. Across an 18-page 1940 enumeration district (ED 53-51, Livingston County, Illinois; 31,608 addressable cells, 17,287 written Tier-2 cells), out-of-county transfer sheets (ED 57-66, McLean County), and owned Apple-silicon hardware, we measure four effects.",
    "First, page geometry dominates downstream reading: rectilinear registration without page tilt left up to 88 px of vertical drift across a ~76 px row pitch, silently cropping right-hand columns from the neighboring person's row on 3 of 18 frames; fitting grid-free shear-variance tilt reconciled with RANSAC margin-numeral row phase raised blind single-model accuracy from 41/57 to 51/57 (p = 0.006), while replacing fixed grey thresholding with 85th-percentile paper-relative vertical rules and directional thin-ridge horizontal flank contrast (geom3) lifted row-rule detection on sparsely filled and blank trailing pages from 52%–76% to 96%–100%, cut median column-rule residual from 5.15 px to 1.56 px, and survived exposure shifts while rejecting 8/8 non-schedule controls. Second, visual context beats model generation on cursive names: across a five-month frontier VLM generation jump, closed-vocabulary accuracy rose from 72/103 to 95–97/103 (92.8% full-district two-reader agreement; 96/97 on check cells where both agree), yet isolated-word surname accuracy made zero generational progress (23–25/30 edit ≤ 1 vs. 28/30 for a 24 MB domain CRNN); supplying 10-row (name, relationship, sex) strips unclipped cross-row descenders and raised 100-name exact inter-model agreement from 66–68% to 79% at unchanged cost.",
    "Third, narrow domain specialization creates two transfer traps: a 25-column closed-vocabulary CNN reached 96.4% held-out agreement (98.8% at confidence ≥ 0.95) within one enumerator's hand, and single-character mark columns transferred cleanly to a new county (93.3%–100%), but handwritten word-code columns dropped by 26–34 points; similarly, a CENSUS-HWR single-word LoRA achieving 91.1% on its home test scored 0/14 on multi-word 1940 name cells due to middle-initial stripping and closed-vocabulary snapping (English → cook, 49 → h-2). Fourth, owned Apple silicon makes iterative re-reading free, but PyTorch MPS beats native MLX on variable-shape crops: an M3 Ultra (96 GB) sustains 7.28 crops/s at 101.8 W ($0.014 and 42 min per district; $43 and 88 days for an Illinois indexed pilot) with 99/100 exact prediction parity against A100 CUDA, whereas mlx-vlm loses every batch size ≥ 8 due to shape-grouped batch fragmentation and diverges to 56/100 exact match under converted LoRA weights.",
  ],
};

/** Newest first on /paper so readers land on the latest measurements, with Report #1 directly beneath. */
export const TECHNICAL_REPORTS: readonly TechnicalReport[] = [PAPER_2, PAPER];

/**
 * Daily per-key request quotas, mirroring `TIER_DAILY_QUOTA` in
 * `workers/api/src/env.ts` — the table the Worker actually enforces.
 *
 * Duplicated rather than imported because the site is a separate build with its
 * own tsconfig and no path into `workers/`. If these ever disagree, the Worker
 * is right and this is a bug: `GET /v1/usage` returns the live numbers, which is
 * why the /account page reads them from the API instead of from here.
 */
export const TIER_QUOTAS = {
  free: 100,
  paid: 25_000,
} as const;

/** Phase-0 progress as of the last commit — see docs/phase0.md. */
export const PHASE_0 = {
  ed: "53-51",
  county: "Livingston County, Illinois",
  township: "Sullivan Township outside Cullom Village",
  year: 1940,
  imageCount: 19,
  schedulePages: 18,
  edDescriptionSheets: 1,
  totalMegabytes: 56.3,
  manifestPath: "data/manifests/il-53-51.json",
  writeupPath: "docs/phase0.md",
  roll: "m-t0627-00837",
  frames: "01072–01089",
} as const;

/**
 * Transcription economics — the numbers behind the /economics page.
 *
 * Every figure here is either MEASURED on real imagery or derived from a
 * measurement by arithmetic stated on the page. Nothing is an industry estimate.
 * Sources: docs/experiments/2026-12-22-two-reader-reread (the current run over
 * ED 53-51 and its token counts), docs/phase0.md §7 (the August run),
 * docs/local-inference.md (the Apple-silicon throughput run), DESIGN.md §7,
 * and Google's Gemini Developer API pricing and media-resolution docs
 * (ai.google.dev/gemini-api/docs/pricing, checked 2026-12-23).
 *
 * Keep the honesty property: a cost claim on this page must be traceable to a
 * run recorded in the repository or to explicit token arithmetic over that
 * measured workload. If a number here cannot be sourced, delete it rather than
 * soften it.
 */
export const ECONOMICS = {
  /** DESIGN.md §7. The 1940 schedules, all states. */
  nationalPages: 3_700_000,
  /** 1940 US resident population — the number of people in those pages. */
  nationalPeople: "132 million",
  /**
   * Illinois, all 8,328 EDs: the page count projections multiply by.
   */
  illinoisPages: 219_590,
  illinoisEds: 8_328,

  /** Measured on ED 53-51: 17,287 escalated cells over 18 pages. */
  cellsPerPage: 960,
  /** cellsPerPage x nationalPages, i.e. the real unit count of the problem. */
  nationalCells: "3.6 billion",

  /** December 2026 run manifest — where the 31,608 cells of one ED landed. */
  ed: {
    pages: 18,
    cellsTotal: 31_608,
    cellsReadable: 25_056,
    cellsEscalated: 17_287,
    cellsSettledTier1: 7_769,
    tier1SharePct: 31.0,
    personRows: 720,
    households: 146,
  },

  /**
   * API path. Tokens per cell are measured (Sonnet 5.6, low effort, 12 cells per
   * request: 223 in, 52.4 out as JSON; 21.3 out as `lines`), then priced at list
   * price. Per page = 960.4 cells; Illinois and national multiply the unrounded
   * per-page figure. `checked` is correct out of 103 blind-labelled cells.
   * Batch API pricing is half of list; that path has not been run.
   */
  api: {
    /** What the run actually cost, through the CLI, which bills cache writes. */
    actualRunUsd: 24.49,
    actualPerPage: 1.36,
    /** Share of $/page that is the reply, i.e. output tokens, at list price. */
    outputTokenSharePct: 54,
    ladder: [
      { name: "Full form, as measured", checked: "95–100", perPage: 0.9318, illinois: 204_609, national: 3_447_576 },
      { name: "+ batch pricing (half price)", checked: "not run", perPage: 0.4659, illinois: 102_304, national: 1_723_788 },
      { name: "+ terser reply format", checked: "95–97", perPage: 0.3165, illinois: 69_504, national: 1_171_117 },
      { name: "+ read only indexed columns", checked: "—", perPage: 0.0929, illinois: 20_397, national: 343_673 },
    ],
    /** Haiku 5.5, batch + terse, full form. Far cheaper, clearly less accurate. */
    small: { name: "Smallest model, full form", checked: "72–82", perPage: 0.0231, illinois: 5_072, national: 85_460 },
    /** The last rung of the ladder. */
    leveredNational: 343_673,
    leveredIllinois: 20_397,
  },

  /**
   * Google Gemini Developer API list-price estimates (checked 2026-12-23 at
   * ai.google.dev/gemini-api/docs/pricing and /docs/media-resolution).
   *
   * NOT RUN on ED 53-51 — accuracy and thinking-token volume on census cursive
   * are unmeasured. Projected onto the measured ED 53-51 workload (17,287 / 18
   * = 960.39 cells/page full form; 5,073 / 18 = 281.83 cells/page for the 8
   * indexed columns), Batch API (50% off Standard), terse `lines` reply (21.3
   * output tokens/cell assuming `minimal` or `low` thinking), and 12 cells
   * packed into one `high`-resolution composite image per request (1,120 / 12 =
   * 93.33 image tokens + 80.50 measured prompt text tokens = 173.83 input
   * tokens/cell).
   */
  google: {
    batchSize: 12,
    imageTokensPerSheetHigh: 1_120,
    imageTokensPerCropLow: 280,
    promptTokensPerCell: 80.5,
    packedInputTokensPerCell: 173.8,
    separateLowInputTokensPerCell: 360.5,
    separateHighInputTokensPerCell: 1_200.5,
    outputTokensPerCell: 21.3,
    models: [
      {
        name: "Gemini Carbon",
        modelId: "gemini-4-carbon",
        batchRate: "$2.00 / $10.00",
        perPage: 0.5385,
        illinois: 118_240,
        national: 1_992_295,
        indexedIllinois: 34_698,
        indexedNational: 584_654,
      },
      {
        name: "Gemini Neon",
        modelId: "gemini-4-neon",
        batchRate: "$1.50 / $7.50",
        perPage: 0.4038,
        illinois: 88_680,
        national: 1_494_221,
        indexedIllinois: 26_024,
        indexedNational: 438_490,
      },
      {
        name: "Gemini Helium",
        modelId: "gemini-helium",
        batchRate: "$0.75 / $3.75",
        perPage: 0.2019,
        illinois: 44_340,
        national: 747_111,
        indexedIllinois: 13_012,
        indexedNational: 219_245,
      },
      {
        name: "Gemini 3.5 Flash-Lite",
        modelId: "gemini-3.5-flash-lite",
        batchRate: "$0.15 / $1.25",
        perPage: 0.0506,
        illinois: 11_114,
        national: 187_266,
        indexedIllinois: 3_261,
        indexedNational: 54_955,
      },
      {
        name: "Gemini 3.1 Flash-Lite",
        modelId: "gemini-3.1-flash-lite",
        batchRate: "$0.125 / $0.75",
        perPage: 0.0362,
        illinois: 7_951,
        national: 133_979,
        indexedIllinois: 2_333,
        indexedNational: 39_317,
      },
    ],
    heliumSeparateLow: {
      perPage: 0.3364,
      national: 1_244_592,
      indexedNational: 365_235,
    },
    heliumSeparateHigh: {
      perPage: 0.9414,
      national: 3_483_258,
      indexedNational: 1_022_188,
    },
    flash38Intro: {
      perPage: 0.101,
      national: 373_555,
      indexedNational: 109_623,
    },
  },

  /** docs/local-inference.md — M3 Ultra, olmOCR-2-7B + the X3 r=16 adapter. */
  local: {
    cropsPerSecond: 7.28,
    wattsMeasured: 101.8,
    secondsPerPage: 139,
    perPageUsd: 0.000788,
    edMinutes: 42,
    edUsd: 0.014,
    illinoisDays: 353,
    illinoisUsd: 173,
    illinoisDaysSelective: 88,
    illinoisUsdSelective: 43,
    nationalYears: 16.3,
    nationalUsd: 2_915,
  },

  /** DESIGN.md §7's original envelope, which the naive configuration misses. */
  designEnvelope: "$20,000–75,000",
} as const;

/**
 * The December 2026 re-read of ED 53-51.
 * Source: docs/experiments/2026-12-22-two-reader-reread/README.md.
 */
export const REREAD = {
  writeupPath: "docs/experiments/2026-12-22-two-reader-reread/README.md",
  checkedCells: 103,
  rows: [
    { name: "August run", correct: "83" },
    { name: "December, Sonnet 5.6", correct: "95–100" },
    { name: "December, Opus 5.6", correct: "98" },
  ],
  readersAgreePct: 93,
  namesAgreePct: 68,
  examples: [
    { id: 1, before: "PW", after: "NP" },
    { id: 2, before: "blank", after: "OA" },
    { id: 3, before: "OA", after: "blank" },
  ],
} as const;

/**
 * Status of each Phase-0 work item. `state` drives the badge; nothing may be
 * marked "done" that is not actually merged.
 */
export type StatusState = "done" | "in-progress" | "planned";

export interface StatusItem {
  title: string;
  state: StatusState;
  detail: string;
  /** Tracking issue, when the work is not finished. */
  issue?: number;
}

export const PHASE_0_STATUS: StatusItem[] = [
  {
    title: "One 1940 ED fetched, with provenance",
    state: "done",
    detail: `ED ${PHASE_0.ed} (${PHASE_0.county}) — ${PHASE_0.imageCount} images (${PHASE_0.schedulePages} schedule pages + ${PHASE_0.edDescriptionSheets} ED-description sheet, ${PHASE_0.totalMegabytes} MB) pulled from NARA's public S3 bucket. Every image is SHA256-pinned in a committed manifest, so a re-read years from now is a diff rather than a migration.`,
  },
  {
    title: "Tier-1 / Tier-2 OCR pipeline",
    state: "done",
    detail:
      "The full ED was re-read in December 2026 after fixing how cells are cut out of tilted pages. Two newer vision models each read all 17,287 written cells. On the one household a person has verified, each got 12 of 13 cells exactly right, up from 11 in August. That is a very small sample; large-sample grading is still to come. Names, ages and birthplaces from this district are searchable as an unchecked preview.",
  },
  {
    title: "Grading against the 1940 volunteer index",
    state: "planned",
    detail:
      "The FamilySearch 1940 index covers every person, making it a free answer key: per-column accuracy and per-cell confidence calibration get published with the data, not summarized away.",
  },
  {
    title: "API keys and per-key metering",
    state: "done",
    detail: `Issue a key with an email, and every metered request is counted against a per-key, per-UTC-day quota (${TIER_QUOTAS.free}/day free) with 429 + Retry-After on exceed. Only the SHA-256 hash of a key is stored. There is no search endpoint yet, and paid tiers ship disabled until a Stripe account exists.`,
  },
  {
    title: "Public bulk release on R2",
    state: "planned",
    detail:
      "Graded Parquet behind a release manifest, with zero-egress downloads. The uploader and manifest format are in the repo; no release has been published.",
  },
];
