import { Badge } from "@/components/ui/badge";
import type { StatusState } from "@/lib/site";

const LABELS: Record<StatusState, string> = {
  done: "Done",
  "in-progress": "In progress",
  planned: "Planned",
};

const VARIANTS: Record<StatusState, "default" | "secondary" | "outline"> = {
  done: "default",
  "in-progress": "secondary",
  planned: "outline",
};

/** Honest three-state progress badge — nothing renders as "Done" unless it is. */
export function StatusBadge({ state }: { state: StatusState }) {
  return <Badge variant={VARIANTS[state]}>{LABELS[state]}</Badge>;
}
