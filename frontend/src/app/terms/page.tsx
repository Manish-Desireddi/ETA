import React from "react";
import Link from "next/link";
import { ArrowLeft, FileText, Target, Sliders, CheckSquare } from "lucide-react";

export const metadata = {
  title: "System Assumptions & SLA Methodology | CascadeETA",
  description: "Operational assumptions, quantile bounds methodology, and simulation scope for the CascadeETA delay propagation system.",
};

export default function TermsPage() {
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
          <FileText className="w-7 h-7 text-[var(--text-primary)]" />
          <h1 className="text-2xl font-bold tracking-tight text-[var(--text-primary)]">
            System Assumptions, SLA Methodology &amp; Scope
          </h1>
        </div>
        <p className="text-xs font-mono text-[var(--text-muted)]">
          CascadeETA Multi-Stage Delay Propagation Engine &bull; Manish Kumar Desireddi
        </p>
      </header>

      <div className="space-y-8 text-sm leading-relaxed text-[var(--text-secondary)]">
        {/* Section 1: Scope */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2 flex items-center gap-2">
            <CheckSquare className="w-4 h-4 text-[var(--text-muted)]" /> 1. Operational Scope &amp; Purpose
          </h2>
          <p>
            CascadeETA provides multi-stage delay propagation analysis, arrival quantile bounds, and counterfactual
            what-if simulations for interstate freight corridors. The system models non-linear compound effects across
            alternating transit corridors and sorting hubs to enable proactive dispatch decisions before service-level
            agreements (SLAs) are breached.
          </p>
        </section>

        {/* Section 2: Quantile Arrival Cone Definitions */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2 flex items-center gap-2">
            <Target className="w-4 h-4 text-[var(--text-muted)]" /> 2. Arrival Quantile Cones [P<sub>10</sub>, P<sub>50</sub>, P<sub>90</sub>]
          </h2>
          <p className="mb-3">
            Because freight transit exhibits heavy-tailed non-Gaussian delay distributions, point estimates alone are
            insufficient. CascadeETA models stage duration residuals using chained quantile gradient boosting,
            producing three calibrated arrival bounds:
          </p>

          <div className="space-y-3 font-mono text-xs">
            <div className="p-3.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border-default)]">
              <div className="text-[var(--risk-low)] font-bold mb-1 flex items-center justify-between">
                <span>P<sub>10</sub> &bull; Optimistic Bound (10th Percentile)</span>
                <span className="text-[10px] uppercase font-normal text-[var(--text-muted)]">Fluid Flow</span>
              </div>
              <p className="font-sans text-xs text-[var(--text-secondary)]">
                Represents a 10% probability that the shipment arrives earlier than this timestamp under optimal highway
                speeds, green customs clearing, and zero facility queueing.
              </p>
            </div>

            <div className="p-3.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border-default)]">
              <div className="text-[var(--text-primary)] font-bold mb-1 flex items-center justify-between">
                <span>P<sub>50</sub> &bull; Expected ETA (Calibrated Center Estimate)</span>
                <span className="text-[10px] uppercase font-normal text-[var(--text-muted)]">Median + Risk</span>
              </div>
              <p className="font-sans text-xs text-[var(--text-secondary)]">
                The primary operational projection combining the 50th percentile median residual, conditional expectation,
                and asymmetric penalty calibration to protect against late arrivals.
              </p>
            </div>

            <div className="p-3.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border-default)]">
              <div className="text-[var(--risk-critical)] font-bold mb-1 flex items-center justify-between">
                <span>P<sub>90</sub> &bull; Pessimistic Buffer Bound (90th Percentile)</span>
                <span className="text-[10px] uppercase font-normal text-[var(--text-muted)]">Rollover Guard</span>
              </div>
              <p className="font-sans text-xs text-[var(--text-secondary)]">
                The 90th percentile arrival bound accounting for missed shift cutoffs, queue congestion rollovers, and
                intermediate linehaul detours.
              </p>
            </div>
          </div>
        </section>

        {/* Section 3: Baseline & SLA Allowance Methodology */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2">3. Scheduled Baselines &amp; Dynamic SLA Allowances</h2>
          <div className="space-y-3 text-sm">
            <p>
              <strong className="text-[var(--text-primary)]">Scheduled Baselines:</strong> Transit leg durations are
              established using Open Source Routing Machine (OSRM) distance and duration routing profiles calibrated to the
              Delhivery Logistics Telemetry Dataset (<code className="text-xs font-mono bg-[var(--surface-subtle)] px-1 py-0.5 rounded border border-[var(--border-subtle)] text-[var(--text-primary)]">ranitsarkar01/delhivery-dataset</code>)
              at a 40 km/h baseline velocity, while intermediate facility dwell times utilize the empirical 25th percentile (P<sub>25</sub>)
              of historical corridor operations.
            </p>
            <p>
              <strong className="text-[var(--text-primary)]">Dynamic Route-Variability SLA Allowances:</strong> Journey
              SLA targets are dynamically computed as the total scheduled duration plus an empirical corridor variability buffer
              bounded between 1.5 and 3.5 hours. An SLA breach is declared when cumulative journey arrival exceeds this contractual buffer.
            </p>
          </div>
        </section>

        {/* Section 4: Counterfactual Simulation Assumptions */}
        <section>
          <h2 className="text-base font-bold text-[var(--text-primary)] mb-2 flex items-center gap-2">
            <Sliders className="w-4 h-4 text-[var(--text-muted)]" /> 4. Counterfactual Simulation Model
          </h2>
          <p className="mb-2">
            The What-If Simulator provides forward rollout projections by perturbing downstream stage features:
          </p>
          <ul className="list-disc pl-5 space-y-1.5 text-[var(--text-secondary)]">
            <li>
              <strong className="text-[var(--text-primary)]">Hub Congestion Multiplier (0.5&times; &ndash; 3.0&times;):</strong> Scales 24-hour facility arrival density and Little&apos;s Law queue pressure proxies.
            </li>
            <li>
              <strong className="text-[var(--text-primary)]">Customs &amp; Cutoff Offset (&minus;2.0h &ndash; +8.0h):</strong> Directly adjusts intermediate facility dwell buffers and shift cutoff windows.
            </li>
            <li>
              <strong className="text-[var(--text-primary)]">Transit Speed Multiplier (0.5&times; &ndash; 1.5&times;):</strong> Perturbs linehaul velocity and road resistance features.
            </li>
          </ul>
        </section>

        <section className="pt-6 border-t border-[var(--border-default)] text-xs text-[var(--text-muted)] font-mono">
          System Author &amp; Engineer: <span className="text-[var(--text-primary)]">Manish Kumar Desireddi</span>
        </section>
      </div>
    </div>
  );
}