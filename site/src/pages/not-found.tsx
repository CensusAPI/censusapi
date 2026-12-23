import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { PageHeading, PageShell } from "@/components/page-shell";

export default function NotFoundPage() {
  return (
    <PageShell>
      <PageHeading
        eyebrow="404"
        title="No such page"
        lede="That route does not exist on this site. It may never have, or it may not exist yet — most of CensusAPI is still being built in the open."
      />
      <div className="mt-8 flex flex-wrap gap-3">
        <Button asChild>
          <Link to="/">Back to the overview</Link>
        </Button>
        <Button asChild variant="outline">
          <Link to="/data">Bulk data</Link>
        </Button>
      </div>
    </PageShell>
  );
}
