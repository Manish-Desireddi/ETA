import React from "react";
import Link from "next/link";
import { ArrowLeft, Shield, Database, Activity, GitBranch } from "lucide-react";

export const metadata = {
  title: "Telemetry Provenance & Data Governance | CascadeETA",
  description: "Data provenance, kinematic imputation methodology, and telemetry governance for the CascadeETA multi-stage shipment delay propagation system.",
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
        </section>

        {/* Section 2: Kinematic Monotonicity Constraint */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2 flex items-center gap-2">
            <Activity className="w-4 h-4 text-[var(--text-muted)]" /> 2. Kinematic Monotonicity Imputation
          </h2>
          <p className="mb-3">
            In physical logistics, transponder connectivity outages or skipped scan gates can cause missing intermediate
            records. Rather than injecting synthetic distributions or discarding valid trips, CascadeETA enforces the
            physical principle of temporal monotonicity:
          </p>

          <div className="p-4 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border-default)] font-mono text-xs text-[var(--text-primary)] space-y-2">
            <div className="text-[11px] font-bold text-[var(--text-muted)] uppercase tracking-wider">
              Chronological Monotonicity Constraint
            </div>
            <div className="text-sm font-semibold tracking-wide">
              T<sub>1</sub> &le; T<sub>2</sub> &le; &hellip; &le; T<sub>K</sub>
            </div>
            <p className="text-xs text-[var(--text-secondary)] font-sans">
              where T<sub>k</sub> denotes the recorded physical scan timestamp at stage sequence k for an alternating
              transit and dwell journey.
            </p>
          </div>
        </section>

        {/* Section 3: Proportional Kinematic Interpolation Formula */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2 flex items-center gap-2">
            <GitBranch className="w-4 h-4 text-[var(--text-muted)]" /> 3. Proportional Kinematic Interpolation Formula
          </h2>
          <p className="mb-3">
            When an intermediate hub arrival timestamp is absent between verified upstream and downstream departures,
            the missing transition is imputed using historical corridor duration proportions:
          </p>

          <div className="p-4 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border-default)] font-mono text-xs text-[var(--text-primary)] space-y-3">
            <div className="text-[11px] font-bold text-[var(--text-muted)] uppercase tracking-wider">
              Interpolation Equation
            </div>
            <div className="text-xs sm:text-sm font-semibold text-[var(--text-primary)] overflow-x-auto py-1">
              Imputed Arrival = T<sub>dep, k-1</sub> + (T<sub>dep, k</sub> &minus; T<sub>dep, k-1</sub>) &times; [ &mu;<sub>transit</sub> / (&mu;<sub>transit</sub> + &mu;<sub>dwell</sub>) ]
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-sans space-y-1.5 pt-2 border-t border-[var(--border-subtle)]">
              <div>
                <strong className="text-[var(--text-primary)] font-mono">T<sub>dep, k-1</sub></strong>: Known upstream departure timestamp from stage k&minus;1.
              </div>
              <div>
                <strong className="text-[var(--text-primary)] font-mono">T<sub>dep, k</sub></strong>: Subsequent verified hub departure timestamp from stage k.
              </div>
              <div>
                <strong className="text-[var(--text-primary)] font-mono">&mu;<sub>transit</sub></strong>: Empirical median transit duration observed for the specific corridor segment.
              </div>
              <div>
                <strong className="text-[var(--text-primary)] font-mono">&mu;<sub>dwell</sub></strong>: Empirical median dwell and sorting duration observed at the destination facility.
              </div>
            </div>
          </div>

          <p className="mt-3">
            Every reconstructed segment is flagged with <code className="text-xs font-mono bg-[var(--surface-subtle)] px-1.5 py-0.5 rounded border border-[var(--border-subtle)] text-[var(--text-primary)]">is_imputed_flag = true</code> in DuckDB
            and visually designated with an amber indicator across the DAG timeline to ensure full algorithmic transparency.
          </p>
        </section>

        {/* Section 4: Data Governance & Isolation */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2">4. Data Governance &amp; Model Isolation</h2>
          <p>
            Historical training cohorts and real-time operational feeds are partitioned strictly Out-of-Time (the first
            80% chronological shipments for model training, the final 20% for validation and active inference). No
            future target leakage is permitted across corridor priors, Little&apos;s Law queue estimators, or TreeSHAP
            explainers.
          </p>
        </section>

        <section className="pt-6 border-t border-[var(--border-default)] text-xs text-[var(--text-muted)] font-mono">
          System Author &amp; Engineer: <span className="text-[var(--text-primary)]">Manish Kumar Desireddi</span>
        </section>
      </div>
    </div>
  );
}