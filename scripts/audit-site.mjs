#!/usr/bin/env node
// Reviewed `npm audit` gate for site/.
//
// `npm audit` on its own is not a gate: it prints "N high severity
// vulnerabilities" on every install and exits non-zero forever, which teaches
// everyone to ignore it. This wraps it so that only *unreviewed* advisories are
// failures. Advisories that have been looked at and judged not-applicable live
// in site/audit-exceptions.json with their rationale, and are reported here as
// accepted rather than as noise.
//
// Exit codes:
//   0  no unreviewed advisories (accepted exceptions are printed, not failed)
//   1  an unreviewed advisory at or above the fail threshold, or a stale
//      exception that no longer matches anything npm reports
//   2  `npm audit` could not be run (e.g. offline) — inconclusive, not a pass
//
// Usage: node scripts/audit-site.mjs [--fail-on low|moderate|high|critical]

import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import process from "node:process";

const SEVERITIES = ["info", "low", "moderate", "high", "critical"];

const repoRoot = path.resolve(import.meta.dirname, "..");
const siteDir = path.join(repoRoot, "site");
const exceptionsPath = path.join(siteDir, "audit-exceptions.json");

function parseArgs(argv) {
  let failOn = "moderate";
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === "--fail-on") {
      failOn = argv[i + 1];
      i += 1;
    } else if (argv[i].startsWith("--fail-on=")) {
      failOn = argv[i].slice("--fail-on=".length);
    } else {
      fail(`unknown argument: ${argv[i]}`);
    }
  }
  if (!SEVERITIES.includes(failOn)) {
    fail(`--fail-on must be one of ${SEVERITIES.join(", ")} (got "${failOn}")`);
  }
  return { failOn };
}

function fail(message) {
  console.error(`site:audit: ${message}`);
  process.exit(2);
}

/** Pull the GHSA id out of an advisory URL (…/advisories/GHSA-xxxx-yyyy-zzzz). */
function advisoryId(via) {
  const fromUrl = /\/advisories\/([A-Za-z0-9-]+)/.exec(via.url ?? "");
  return fromUrl ? fromUrl[1] : `npm-${via.source}`;
}

function runAudit() {
  // npm audit exits non-zero whenever it finds anything, so the exit code says
  // nothing on its own — only unparseable output means it truly failed to run.
  const result = spawnSync("npm", ["audit", "--json"], {
    cwd: siteDir,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  if (result.error) fail(`could not run npm audit: ${result.error.message}`);
  let report;
  try {
    report = JSON.parse(result.stdout);
  } catch {
    fail(
      `npm audit produced no parseable JSON (exit ${result.status}).\n${(result.stderr || result.stdout || "").trim()}`,
    );
  }
  if (report.error) {
    fail(`npm audit reported an error: ${report.error.summary ?? report.error.code}`);
  }
  return report;
}

/**
 * Flatten the report into one record per distinct advisory.
 *
 * `vulnerabilities[pkg].via` mixes two kinds of entries: objects (an actual
 * advisory against that package) and strings (this package is only affected
 * because it depends on the named one). Only the objects need review — the
 * string entries are downstream effects of an advisory already in the list,
 * which is why react-router-dom does not need its own exception.
 */
function collectAdvisories(report) {
  const vulnerabilities = Object.values(report.vulnerabilities ?? {});
  const advisories = new Map();

  for (const vuln of vulnerabilities) {
    for (const via of vuln.via ?? []) {
      if (typeof via !== "object") continue;
      const id = advisoryId(via);
      if (!advisories.has(id)) {
        advisories.set(id, {
          id,
          package: via.name,
          severity: via.severity ?? "unknown",
          title: via.title ?? "(no title)",
          range: via.range ?? "",
          url: via.url ?? "",
          affects: new Set(),
        });
      }
      advisories.get(id).affects.add(vuln.name);
    }
  }

  // Resolve the string `via` chains to a fixed point so the report names every
  // package pulled in by an advisory (react-router-dom as well as react-router),
  // without inventing a separate advisory for the dependents.
  const idsByPackage = new Map();
  for (const advisory of advisories.values()) {
    for (const name of advisory.affects) {
      if (!idsByPackage.has(name)) idsByPackage.set(name, new Set());
      idsByPackage.get(name).add(advisory.id);
    }
  }
  for (let changed = true; changed; ) {
    changed = false;
    for (const vuln of vulnerabilities) {
      for (const via of vuln.via ?? []) {
        if (typeof via === "object") continue;
        for (const id of idsByPackage.get(via) ?? []) {
          if (advisories.get(id).affects.has(vuln.name)) continue;
          advisories.get(id).affects.add(vuln.name);
          if (!idsByPackage.has(vuln.name)) idsByPackage.set(vuln.name, new Set());
          idsByPackage.get(vuln.name).add(id);
          changed = true;
        }
      }
    }
  }

  return [...advisories.values()];
}

function loadExceptions() {
  let raw;
  try {
    raw = readFileSync(exceptionsPath, "utf8");
  } catch (error) {
    if (error.code === "ENOENT") return [];
    throw error;
  }
  const parsed = JSON.parse(raw);
  const exceptions = parsed.exceptions ?? [];
  for (const exception of exceptions) {
    if (!exception.advisory || !exception.package) {
      fail(`${path.relative(repoRoot, exceptionsPath)}: every exception needs "advisory" and "package"`);
    }
    if (!Array.isArray(exception.rationale) || exception.rationale.length === 0) {
      fail(
        `${path.relative(repoRoot, exceptionsPath)}: exception ${exception.advisory} needs a non-empty "rationale" — an undocumented exception is just a suppression`,
      );
    }
  }
  return exceptions;
}

function describe(advisory) {
  return [
    `  ${advisory.id}  ${advisory.severity}  ${advisory.package}${advisory.range ? ` ${advisory.range}` : ""}`,
    `    ${advisory.title}`,
    advisory.url ? `    ${advisory.url}` : null,
    `    affects: ${[...advisory.affects].sort().join(", ")}`,
  ]
    .filter(Boolean)
    .join("\n");
}

const { failOn } = parseArgs(process.argv.slice(2));
const threshold = SEVERITIES.indexOf(failOn);
const exceptions = loadExceptions();
const advisories = collectAdvisories(runAudit());

const accepted = [];
const unreviewed = [];
const matchedExceptions = new Set();

for (const advisory of advisories) {
  // Match on advisory id *and* package: a different future advisory in
  // react-router must still fail rather than inherit this exemption.
  const exception = exceptions.find(
    (candidate) => candidate.advisory === advisory.id && candidate.package === advisory.package,
  );
  if (exception) {
    matchedExceptions.add(exception.advisory);
    accepted.push({ advisory, exception });
  } else {
    unreviewed.push(advisory);
  }
}

const stale = exceptions.filter((exception) => !matchedExceptions.has(exception.advisory));
const blocking = unreviewed.filter((advisory) => SEVERITIES.indexOf(advisory.severity) >= threshold);
const belowThreshold = unreviewed.filter((advisory) => SEVERITIES.indexOf(advisory.severity) < threshold);

console.log(`site:audit — ${advisories.length} advisor${advisories.length === 1 ? "y" : "ies"} reported by npm audit for site/`);

if (accepted.length > 0) {
  console.log(`\nAccepted (reviewed, documented in site/audit-exceptions.json): ${accepted.length}`);
  for (const { advisory, exception } of accepted) {
    console.log(describe(advisory));
    console.log(`    accepted ${exception.accepted ?? "(undated)"}: ${exception.rationale[0]}`);
    if (exception.revisit) console.log(`    revisit: ${exception.revisit}`);
  }
}

if (belowThreshold.length > 0) {
  console.log(`\nUnreviewed but below the --fail-on=${failOn} threshold: ${belowThreshold.length}`);
  for (const advisory of belowThreshold) console.log(describe(advisory));
}

if (stale.length > 0) {
  console.error(`\nStale exceptions (npm audit no longer reports these — delete them): ${stale.length}`);
  for (const exception of stale) console.error(`  ${exception.advisory}  ${exception.package}`);
}

if (blocking.length > 0) {
  console.error(`\nUnreviewed advisories at or above ${failOn}: ${blocking.length}`);
  for (const advisory of blocking) console.error(describe(advisory));
  console.error(
    "\nFix them, or — if they genuinely do not apply to this app — add an entry with its rationale to site/audit-exceptions.json.",
  );
}

if (blocking.length > 0 || stale.length > 0) process.exit(1);
console.log("\nOK: no unreviewed advisories at or above " + failOn + ".");
