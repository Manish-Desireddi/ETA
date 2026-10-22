import React from "react";
import Link from "next/link";
import { ArrowLeft, MapPinOff } from "lucide-react";

export const metadata = {
  title: "404 - Corridor Not Found | CascadeETA",
  description: "The requested shipment corridor or resource could not be found.",
};

export default function NotFound() {
  return (
    <div className="min-h-screen bg-[var(--surface-base)] text-[var(--text-primary)] flex flex-col items-center justify-center p-6 text-center font-sans">
      <div className="w-16 h-16 rounded-2xl bg-[var(--surface-subtle)] border border-[var(--border-default)] flex items-center justify-center mb-6 shadow-sm">
        <MapPinOff className="w-8 h-8 text-[var(--text-secondary)]" />
      </div>

      <span className="text-xs font-mono uppercase tracking-widest text-[var(--text-muted)] font-semibold mb-2">
        Error 404 • Resource Missing
      </span>
      <h1 className="text-3xl font-extrabold tracking-tight text-[var(--text-primary)] mb-3">
        Corridor Telemetry Not Found
      </h1>
      <p className="text-[var(--text-secondary)] text-sm max-w-md mb-8 leading-relaxed">
        The shipment ID, stage transition, or route telemetry you requested is not indexed in
        the current DuckDB registry. Verify the tracking number or return to the workspace.
      </p>

      <Link
        href="/"
        className="inline-flex items-center gap-2 px-5 py-2.5 bg-[var(--accent-primary)] text-[var(--surface-base)] hover:opacity-90 text-xs font-bold font-mono rounded-lg shadow-sm transition-all focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
      >
        <ArrowLeft className="w-4 h-4" />
        Return to Operational Workspace
      </Link>
    </div>
  );
}