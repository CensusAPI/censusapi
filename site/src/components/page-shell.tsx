import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

/** Shared page wrapper: consistent max width, gutters, and vertical rhythm. */
export function PageShell({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cn("mx-auto max-w-5xl px-6 py-12 sm:py-16", className)}>
      {children}
    </div>
  );
}

export function PageHeading({
  eyebrow,
  title,
  lede,
}: {
  eyebrow?: string;
  title: string;
  lede?: ReactNode;
}) {
  return (
    <div className="max-w-3xl">
      {eyebrow ? (
        <p className="text-muted-foreground mb-2 font-mono text-xs tracking-widest uppercase">
          {eyebrow}
        </p>
      ) : null}
      <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
        {title}
      </h1>
      {lede ? (
        <p className="text-muted-foreground mt-4 text-lg leading-relaxed">
          {lede}
        </p>
      ) : null}
    </div>
  );
}
