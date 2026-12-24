import React from "react";
import Link from "next/link";
import { ArrowLeft, Shield, Database, Activity, GitBranch } from "lucide-react";

export const metadata = {
  title: "Telemetry Provenance & Data Governance | CascadeETA",
  description: "Data provenance, scan reconstruction, and telemetry governance for the CascadeETA multi-stage shipment delay propagation system.",
};

export default function PrivacyPage() {
  return (
    <div className="min-h-screen bg-[var(--surface-base)] text-[var(--text-primary)] px-6 py-12 max-w-4xl mx-auto font-sans">
      <Link
        href="/"
        className="inline-flex items-center gap-2 text-xs font-mono text-[var(--text-secondary)] hover:text-[var(--text-primary)] mb-8 transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] p-1 rounded"
      >
        <ArrowLeft className="w-4 h-4" />
        Return to Operational Workspace
      </Link>

      <header className="mb-10 pb-6 border-b border-[var(--border-default)]">
        <div className="flex items-center gap-3 mb-2">
          <Shield className="w-7 h-7 text-[var(--text-primary)]" />
          <h1 className="text-2xl font-bold tracking-tight text-[var(--text-primary)]">
            Telemetry Provenance &amp; Data Governance
          </h1>
        </div>
        <p className="text-xs font-mono text-[var(--text-muted)]">
          CascadeETA Multi-Stage Delay Propagation Engine &bull; Manish Kumar Desireddi
        </p>
      </header>

      <div className="space-y-8 text-sm leading-relaxed text-[var(--text-secondary)]">
        {/* Section 1: Ingestion & Provenance */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2 flex items-center gap-2">
            <Database className="w-4 h-4 text-[var(--text-muted)]" /> 1. Operational Telemetry Ingestion &amp; Provenance
          </h2>
          <p>
            CascadeETA operates on authentic industrial freight telemetry derived from the Delhivery Logistics Telemetry Dataset
            (<code className="text-xs font-mono bg-[var(--surface-subtle)] px-1 py-0.5 rounded border border-[var(--border-subtle)] text-[var(--text-primary)]">ranitsarkar01/delhivery-dataset</code>)
            paired with Open Source Routing Machine (OSRM) distance and duration routing matrices across India&apos;s interstate freight network.
            The ingested data consists of GPS checkpoint timestamps, corridor distance matrices, carrier identifiers,
            and facility arrival/departure scans. Under no operational mode does the system collect or persist customer
            personal identities, payment instruments, package contents, or commercial invoice values.
          </p>
          <p className="mt-3">
            To limit abuse, the forecast service counts requests per IP address. The counts are held in memory only and are
            lost when the service restarts. Hosting providers keep their own access logs.
          </p>
        </section>

        {/* Section 2: Scan reconstruction */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2 flex items-center gap-2">
            <Activity className="w-4 h-4 text-[var(--text-muted)]" /> 2. Observed Departures and Arrivals
          </h2>
          <p>
            Every leg in the feed carries scans that fix both ends of the movement: the earliest cutoff scan is the
            departure, and any cutoff scan plus its remaining transit time gives the arrival. All rows of a leg agree on that
            arrival to within one minute. Transit time and hub dwell are therefore measured, and no timestamp shown in the
            workspace is estimated for a completed stage. Trips with a broken chain of legs are excluded rather than filled in.
          </p>
        </section>

        {/* Section 3: Data Governance & Isolation */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2">3. Data Governance &amp; Model Isolation</h2>
          <p>
            Models are trained on trips that had arrived by a fixed cutoff and scored on trips that departed after it. For trucks
            still on the road at the replay time, the workspace never shows or uses scans from after that time.
          </p>
        </section>

        <section className="pt-6 border-t border-[var(--border-default)] text-xs text-[var(--text-muted)] font-mono">
          System Author &amp; Engineer: <span className="text-[var(--text-primary)]">Manish Kumar Desireddi</span>
        </section>
      </div>
    </div>
  );
}