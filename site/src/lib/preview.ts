/** The one-district search preview: data shape and name matching. */

export const PREVIEW_BASE = "/preview/il-53-51";

export interface PreviewPage {
  frame: string;
  image: string;
  width: number;
  height: number;
  /** One row's height as a share of the strip's height. */
  row: number;
  source: string;
}

export interface Person {
  id: string;
  page: number;
  line: number;
  /** The row's middle as a share of the strip's height. */
  y: number;
  surname: string;
  given: string;
  /** The page leaves the surname out; it comes from the row above. */
  inferred: boolean;
  relationship: string;
  sex: string;
  age: string;
  place_of_birth: string;
  confidence: number;
  /** Different spellings from two earlier readings. Searched, not shown as fact. */
  also: string[];
}

export interface Preview {
  ed: string;
  county: string;
  state: string;
  year: number;
  pages: PreviewPage[];
  people: Person[];
}

export interface Match {
  person: Person;
  score: number;
  /** An earlier reading matched better than the spelling shown. */
  via?: string;
}

const SHORT: Record<string, string> = {
  wm: "william", chas: "charles", geo: "george", thos: "thomas", jas: "james",
  jos: "joseph", robt: "robert", jno: "john", saml: "samuel", benj: "benjamin",
  edw: "edward", danl: "daniel", fredk: "frederick", richd: "richard",
};

const words = (text: string): string[] =>
  text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .split(/[^a-z]+/)
    .filter(Boolean)
    .map((w) => SHORT[w] ?? w);

/** Edit distance where swapping two neighbouring letters counts once. */
export function distance(a: string, b: string): number {
  const d = Array.from({ length: a.length + 1 }, (_, i) =>
    Array.from({ length: b.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)),
  );
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      const same = a[i - 1] === b[j - 1] ? 0 : 1;
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + same);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
      }
    }
  }
  return d[a.length][b.length];
}

/** 0 is identical; anything above LIMIT is not a match. */
const LIMIT = 0.4;

function wordCost(query: string, word: string, initials: boolean): number {
  if (query === word) return 0;
  // An initial says too little to be the only thing that matched.
  if (word.length === 1 && !initials) return 1;
  if (query.length === 1 || word.length === 1) return query[0] === word[0] ? 0.3 : 1;
  if (query.length >= 3 && word.startsWith(query)) return 0.1;
  return distance(query, word) / Math.max(query.length, word.length);
}

/** People whose name is close to every word typed, best first. */
export function search(people: readonly Person[], text: string): Match[] {
  const query = words(text);
  if (query.length === 0) return [];
  const found: Match[] = [];
  for (const person of people) {
    const shown = words(`${person.surname} ${person.given}`);
    const also = person.also.map((name) => ({ name, parts: words(name) }));
    let score = 0;
    let via: string | undefined;
    for (const q of query) {
      let best = Math.min(1, ...shown.map((w) => wordCost(q, w, query.length > 1)));
      for (const { name, parts } of also) {
        const cost = Math.min(1, ...parts.map((w) => wordCost(q, w, query.length > 1))) + 0.05;
        if (cost < best) {
          best = cost;
          via = name;
        }
      }
      if (best > LIMIT) {
        score = Infinity;
        break;
      }
      score += best;
    }
    if (score !== Infinity) found.push({ person, score: score / query.length, via });
  }
  return found.sort((a, b) => a.score - b.score || a.person.id.localeCompare(b.person.id));
}
