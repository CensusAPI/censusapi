import { Info } from "lucide-react";
import { cn } from "@/lib/utils";

/**
 * Census Bureau non-affiliation disclaimer (DESIGN.md §8: "Disclaim Bureau
 * affiliation prominently"). Rendered inline on the landing page — deliberately
 * not footer-only.
 */
export function NonAffiliationNotice({ className }: { className?: string }) {
  return (
    <aside
      className={cn(
        "bg-muted/50 text-muted-foreground rounded-lg border p-4 text-sm",
        className,
      )}
      aria-label="Non-affiliation disclaimer"
    >
      <p className="text-foreground mb-1 flex items-center gap-2 font-medium">
        <Info className="size-4 shrink-0" aria-hidden="true" />
        Not a US Census Bureau website
      </p>
      <p>
        CensusAPI is an independent open-data project. It is{" "}
        <strong className="text-foreground font-medium">
          not affiliated with, endorsed by, or connected to
        </strong>{" "}
        the US Census Bureau, the National Archives and Records Administration
        (NARA), FamilySearch, Ancestry, or IPUMS. If you are looking for modern
        aggregate statistics — population, housing, and economic tables — you
        want the Bureau's own{" "}
        <a
          className="underline underline-offset-4"
          href="https://api.census.gov/"
          target="_blank"
          rel="noreferrer"
        >
          api.census.gov
        </a>
        . This project indexes something different: the{" "}
        <em>individual historical population schedules</em> (1850–1950), person
        by person, from public-domain NARA imagery.
      </p>
    </aside>
  );
}
