import { Link, NavLink } from "react-router";
import { ExternalLink } from "lucide-react";
import { cn } from "@/lib/utils";
import { SITE } from "@/lib/site";

const NAV = [
  { to: "/", label: "Overview" },
  { to: "/search", label: "Search" },
  { to: "/data", label: "Data" },
  { to: "/api", label: "API" },
  { to: "/economics", label: "Economics" },
  { to: "/paper", label: "Paper" },
  { to: "/account", label: "Account" },
];

export function SiteHeader() {
  return (
    <header className="border-b bg-background/80 sticky top-0 z-10 backdrop-blur">
      <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-x-6 gap-y-2 px-6 py-3">
        <Link to="/" className="font-semibold tracking-tight">
          Census<span className="text-muted-foreground">API</span>
        </Link>
        <nav className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                cn(
                  "hover:text-foreground transition-colors",
                  isActive ? "text-foreground font-medium" : "text-muted-foreground",
                )
              }
            >
              {item.label}
            </NavLink>
          ))}
          <a
            href="/llms.txt"
            className="text-muted-foreground hover:text-foreground font-mono text-xs transition-colors"
          >
            llms.txt
          </a>
        </nav>
        <a
          href={SITE.repoUrl}
          target="_blank"
          rel="noreferrer"
          className="text-muted-foreground hover:text-foreground ml-auto inline-flex items-center gap-1.5 text-sm transition-colors"
        >
          Source
          <ExternalLink className="size-3.5" aria-hidden="true" />
        </a>
      </div>
    </header>
  );
}
