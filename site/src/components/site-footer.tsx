import { Link } from "react-router";
import { SITE } from "@/lib/site";

export function SiteFooter() {
  return (
    <footer className="border-t">
      <div className="text-muted-foreground mx-auto flex max-w-5xl flex-col gap-3 px-6 py-8 text-sm sm:flex-row sm:items-center sm:justify-between">
        <p>
          Transcriptions and indexes released under{" "}
          <a
            className="underline underline-offset-4"
            href="https://creativecommons.org/publicdomain/zero/1.0/"
            target="_blank"
            rel="noreferrer"
          >
            CC0 1.0
          </a>
          . Source images are US federal public-domain records held by NARA.
        </p>
        <nav className="flex gap-4">
          <Link className="hover:text-foreground" to="/data">
            Data
          </Link>
          <Link className="hover:text-foreground" to="/api">
            API
          </Link>
          <a className="hover:text-foreground font-mono text-xs" href="/llms.txt">
            llms.txt
          </a>
          <a
            className="hover:text-foreground"
            href={SITE.repoUrl}
            target="_blank"
            rel="noreferrer"
          >
            GitHub
          </a>
        </nav>
      </div>
      <div className="text-muted-foreground/80 mx-auto max-w-5xl px-6 pb-8 text-xs">
        Not affiliated with, endorsed by, or connected to the US Census Bureau or
        the National Archives and Records Administration.
      </div>
    </footer>
  );
}
