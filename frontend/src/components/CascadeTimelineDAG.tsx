"use client";

import React from "react";
import {
  ArrowRight,
  Clock,
  AlertCircle,
  CheckCircle2,
  Layers,
  ShieldCheck,
  GitCommit,
  Crosshair,
  SlidersHorizontal,
  Building2,
} from "lucide-react";
import { formatDelayHours, formatShipmentId, formatNodeName } from "../lib/formatters";

export interface StageDetail {
  stage_id: string;
  stage_sequence: number;
  stage_name: string;
  stage_type: "TRANSIT" | "DWELL";
  from_node: string;
  to_node: string;
  scheduled_start_ts: string;
  scheduled_end_ts: string;
  actual_start_ts: string;
  actual_end_ts: string;
  scheduled_duration_hours: number;
  actual_duration_hours: number;
  duration_residual_hours: number;
  accumulated_delay_hours: number;
  delay_velocity_hours: number;
  alpha_k: number;
  is_imputed_flag: boolean;
  status: "COMPLETED" | "CURRENT" | "PREDICTED";
  predicted_residual_p10?: number | null;
  predicted_residual_p50?: number | null;
  predicted_residual_p90?: number | null;
}

export interface StageCascadeData {
  shipment: {
    shipment_id: string;
    carrier_id: string;
    route_id: string;
    origin_node: string;
    destination_node: string;
    status: string;
    total_scheduled_duration_hours: number;
    total_actual_duration_hours: number;
    total_delay_hours: number;
    sla_target_hours: number;
    sla_breached: boolean;
    risk_tier: string;
    current_stage_sequence: number;
  };
  stages: StageDetail[];
  inspection_stage: number;
  p10_eta_ts: string;
  p50_eta_ts: string;
  p90_eta_ts: string;
  p50_total_delay_hours: number;
  sla_breach_probability: number;
  risk_tier: string;
}

interface CascadeTimelineDAGProps {
  cascadeData?: StageCascadeData | null;
  data?: StageCascadeData | null;
  isLoading: boolean;
  selectedStageSeq: number;
  onSelectStage: (seq: number) => void;
  inspectionHorizon: number;
  onHorizonChange: (horizon: number) => void;
}

export const CascadeTimelineDAG: React.FC<CascadeTimelineDAGProps> = ({
  cascadeData,
  data,
  isLoading,
  selectedStageSeq,
  onSelectStage,
  inspectionHorizon,
  onHorizonChange,
}) => {
  const activeData = cascadeData || data || null;
  if (isLoading && !activeData) {
    return (
      <div className="flex flex-col items-center justify-center h-full bg-[var(--surface-card)] border border-[var(--border-default)] rounded-xl p-8 text-[var(--text-muted)] gap-3 shadow-xl">
        <div className="w-7 h-7 border-2 border-[var(--text-primary)] border-t-transparent rounded-full animate-spin" />
        <span className="text-xs font-mono">Rolling out stage-cascade dynamic projections...</span>
      </div>
    );
  }

  if (!activeData) {
    return (
      <div className="flex flex-col items-center justify-center h-full bg-[var(--surface-card)] border border-[var(--border-default)] rounded-xl p-8 text-[var(--text-muted)] text-center shadow-xl">
        <Layers className="w-10 h-10 mb-3 text-[var(--text-muted)]" aria-hidden="true" />
        <span className="text-sm font-semibold text-[var(--text-secondary)]">No Shipment Selected</span>
        <span className="text-xs text-[var(--text-muted)] mt-1 max-w-sm">
          Select a shipment from the cohort explorer to inspect its stage-by-stage DAG timeline.
        </span>
      </div>
    );
  }

  const { shipment, stages, p10_eta_ts, p50_eta_ts, p90_eta_ts, p50_total_delay_hours, sla_breach_probability } =
    activeData;

  const formatTimestamp = (ts: string) => {
    try {
      const dt = new Date(ts);
      return dt.toLocaleString("en-US", {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      });
    } catch {
      return ts.slice(11, 16);
    }
  };

  return (
    <section
      aria-label="Stage Cascade Timeline and DAG"
      className={`flex flex-col h-full min-h-0 bg-[var(--surface-card)] border border-[var(--border-default)] rounded-xl overflow-hidden shadow-xl relative transition-opacity duration-200 ${
        isLoading ? "opacity-60 pointer-events-none" : "opacity-100"
      }`}
    >
      {isLoading && (
        <div className="absolute top-0 left-0 right-0 h-0.5 bg-[var(--surface-subtle)] overflow-hidden z-30">
          <div className="h-full bg-[var(--text-primary)] animate-pulse w-full" />
        </div>
      )}
      {/* Top Telemetry Header */}
      <div className="p-3.5 border-b border-[var(--border-default)] bg-[var(--surface-subtle)] shrink-0">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <span className="text-xs font-mono font-bold text-[var(--text-primary)]">{formatShipmentId(shipment.shipment_id)}</span>
              <span className="text-[var(--text-muted)]">/</span>
              <span className="text-xs font-mono text-[var(--text-secondary)]">{shipment.route_id}</span>
              <span className="text-[var(--text-muted)]">/</span>
              <span className="text-xs font-mono font-semibold text-[var(--text-primary)]">{shipment.carrier_id}</span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5 text-xs text-[var(--text-muted)] font-mono">
              <span className="text-[var(--text-secondary)] font-medium" title={shipment.origin_node}>{formatNodeName(shipment.origin_node)}</span>
              <ArrowRight className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" aria-hidden="true" />
              <span className="text-[var(--text-secondary)] font-medium" title={shipment.destination_node}>{formatNodeName(shipment.destination_node)}</span>
            </div>
          </div>

          {/* Quantile ETA & SLA Risk KPI Badges */}
          <div className="flex items-center gap-2">
            <div className="px-3 py-1.5 bg-[var(--surface-base)] border border-[var(--border-default)] rounded-lg text-left">
              <div className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                Projected P50 ETA
              </div>
              <div className="text-xs font-mono font-bold text-[var(--text-primary)]">{formatTimestamp(p50_eta_ts)}</div>
              <div className="text-[10px] font-mono text-[var(--text-muted)]">
                Cone: [{formatTimestamp(p10_eta_ts)} – {formatTimestamp(p90_eta_ts)}]
              </div>
            </div>

            <div className="px-3 py-1.5 bg-[var(--surface-base)] border border-[var(--border-default)] rounded-lg text-left">
              <div className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                SLA Breach Risk
              </div>
              <div
                className={`text-xs font-mono font-bold ${
                  sla_breach_probability > 0.5
                    ? "text-[var(--risk-critical)]"
                    : sla_breach_probability > 0.25
                    ? "text-[var(--risk-elevated)]"
                    : "text-[var(--risk-low)]"
                }`}
              >
                {(sla_breach_probability * 100).toFixed(1)}% Prob
              </div>
              {(() => {
                const p50Fmt = formatDelayHours(p50_total_delay_hours);
                return (
                  <div className={`text-[10px] font-mono ${p50Fmt.colorClass}`}>
                    {p50Fmt.statusText}
                  </div>
                );
              })()}
            </div>
          </div>
        </div>

        {/* Interactive Horizon Selector (s in 1..N-1) */}
        <div className="pt-2.5 border-t border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-mono text-[var(--text-secondary)]">
            <Crosshair className="w-3.5 h-3.5 text-[var(--text-primary)]" aria-hidden="true" />
            <span className="font-semibold text-[var(--text-primary)]">Inspection Horizon:</span>
          </div>
          <div
            role="radiogroup"
            aria-label="Select inspection horizon"
            className="flex flex-wrap items-center gap-1 bg-[var(--surface-base)] p-1 rounded-lg border border-[var(--border-default)] max-w-full"
          >
            {(activeData.stages.length > 1 ? activeData.stages.slice(0, -1).map((s) => s.stage_sequence) : [1]).map((h) => {
              const isActive = inspectionHorizon === h;
              return (
                <button
                  type="button"
                  key={h}
                  onClick={() => onHorizonChange(Math.min(h, activeData.stages.length - 1))}
                  role="radio"
                  aria-checked={isActive}
                  aria-label={`Inspection Horizon Stage ${h}`}
                  className={`px-2.5 py-1 text-xs font-mono rounded font-semibold transition-all focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] ${
                    isActive
                      ? "bg-[var(--accent-primary)] text-[var(--surface-base)] shadow-sm"
                      : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--surface-hover)]"
                  }`}
                >
                  Stage {h}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Stage-by-Stage Cascade DAG Graph */}
      <div
        role="region"
        aria-label="Supply chain stage cascade directed acyclic graph"
        className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-3"
      >
        <div className="flex items-center justify-between text-xs text-[var(--text-muted)] font-semibold mb-1">
          <span className="uppercase tracking-wider">Stage Cascade DAG</span>
          <span className="text-[11px] font-mono">Select a stage to view TreeSHAP feature attributions</span>
        </div>

        {stages.map((stage, idx) => {
          const isSelected = selectedStageSeq === stage.stage_sequence;
          const isCompleted = stage.status === "COMPLETED";
          const isCurrent = stage.status === "CURRENT";
          const isPredicted = stage.status === "PREDICTED";

          // Propagation alpha classification with strict sign-awareness
          const isAheadOrRecovering = stage.accumulated_delay_hours <= 0 || stage.duration_residual_hours <= -0.05;
          const alpha = isAheadOrRecovering ? Math.min(stage.alpha_k, 0.85) : stage.alpha_k;
          const alphaLabel =
            isAheadOrRecovering || alpha < 0.95
              ? "Buffer Absorbed"
              : alpha > 1.20
              ? "Rollover Cliff"
              : "Linear";
          const alphaBadgeColor =
            isAheadOrRecovering || alpha < 0.95
              ? "bg-[var(--risk-low-bg)] text-[var(--risk-low)] border-[var(--risk-low-border)]"
              : alpha > 1.20
              ? "bg-[var(--risk-critical-bg)] text-[var(--risk-critical)] border-[var(--risk-critical-border)]"
              : "bg-[var(--surface-subtle)] text-[var(--text-secondary)] border-[var(--border-default)]";

          const residualFormatted = formatDelayHours(stage.duration_residual_hours);
          const accumulatedFormatted = formatDelayHours(stage.accumulated_delay_hours);

          return (
            <div key={stage.stage_id} className="relative">
              {/* Connector line to next stage */}
              {idx < stages.length - 1 && (
                <div
                  className="absolute left-[20px] top-[48px] bottom-[-16px] w-[2px] bg-[var(--border-default)] z-0"
                  aria-hidden="true"
                />
              )}

              <button
                type="button"
                onClick={() => onSelectStage(stage.stage_sequence)}
                aria-pressed={isSelected}
                aria-label={`Stage ${stage.stage_sequence}: ${stage.stage_name}, status ${stage.status}, alpha multiplier ${alpha.toFixed(2)}`}
                className={`w-full text-left p-3 rounded-xl border transition-all cursor-pointer relative z-10 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] ${
                  isSelected
                    ? "bg-[var(--surface-subtle)] border-[var(--border-focus)] shadow-lg ring-1 ring-[var(--border-focus)]"
                    : isCurrent
                    ? "bg-[var(--surface-card)] border-[var(--border-focus)] shadow-sm"
                    : isPredicted
                    ? "bg-[var(--surface-base)]/60 border-dashed border-[var(--border-default)] hover:border-[var(--text-muted)]"
                    : "bg-[var(--surface-base)] border-[var(--border-subtle)] hover:border-[var(--border-default)]"
                }`}
              >
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2.5">
                    <div
                      className={`w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold font-mono shrink-0 ${
                        isCompleted
                          ? "bg-[var(--risk-low-bg)] text-[var(--risk-low)] border border-[var(--risk-low-border)]"
                          : isCurrent
                          ? "bg-[var(--surface-subtle)] text-[var(--text-primary)] border border-[var(--border-focus)]"
                          : "bg-[var(--surface-base)] text-[var(--text-muted)] border border-[var(--border-default)]"
                      }`}
                    >
                      {stage.stage_sequence}
                    </div>
                    <div>
                      <h3 className="text-xs font-bold text-[var(--text-primary)] flex items-center gap-1.5 flex-wrap">
                        {stage.stage_name}
                        <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-[var(--surface-subtle)] text-[var(--text-muted)] border border-[var(--border-subtle)] font-normal">
                          {stage.stage_type}
                        </span>
                        {stage.is_imputed_flag && (
                          <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-[var(--surface-subtle)] text-[var(--text-secondary)] border border-[var(--border-default)] font-medium">
                            Imputed Telemetry
                          </span>
                        )}
                      </h3>
                      {stage.stage_type === "DWELL" || stage.from_node === stage.to_node ? (
                        <div className="text-[10px] font-mono text-[var(--text-muted)] flex flex-wrap items-center gap-1.5 mt-0.5">
                          <Building2 className="w-3 h-3 text-[var(--text-muted)] shrink-0" aria-hidden="true" />
                          <span className="text-[var(--text-secondary)] font-medium" title={stage.from_node}>
                            Sorting &amp; Clearance Facility: {formatNodeName(stage.from_node)}
                          </span>
                        </div>
                      ) : (
                        <div className="text-[10px] font-mono text-[var(--text-muted)] flex flex-wrap items-center gap-1 mt-0.5">
                          <span className="text-[var(--text-secondary)]" title={stage.from_node}>
                            Origin: {formatNodeName(stage.from_node)}
                          </span>
                          <ArrowRight className="w-2.5 h-2.5 text-[var(--text-muted)] shrink-0" aria-hidden="true" />
                          <span className="text-[var(--text-secondary)]" title={stage.to_node}>
                            Destination: {formatNodeName(stage.to_node)}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Status & Alpha Badge */}
                  <div className="flex items-center gap-1.5">
                    <span className={`px-2 py-0.5 text-[10px] font-mono font-bold rounded-md border ${alphaBadgeColor}`}>
                      α={alpha.toFixed(2)} ({alphaLabel})
                    </span>
                    <span
                      className={`px-2 py-0.5 text-[10px] font-bold rounded-md uppercase tracking-wider font-mono ${
                        isCompleted
                          ? "bg-[var(--risk-low-bg)] text-[var(--risk-low)] border border-[var(--risk-low-border)]"
                          : isCurrent
                          ? "bg-[var(--surface-subtle)] text-[var(--text-primary)] border border-[var(--border-focus)]"
                          : "bg-[var(--surface-base)] text-[var(--text-muted)] border border-[var(--border-default)]"
                      }`}
                    >
                      {stage.status}
                    </span>
                  </div>
                </div>

                {/* Stage Metrics Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono pt-2 border-t border-[var(--border-subtle)]">
                  <div>
                    <span className="text-[var(--text-muted)] block text-[9px] uppercase">Scheduled</span>
                    <span className="text-[var(--text-secondary)]">{stage.scheduled_duration_hours.toFixed(1)}h</span>
                  </div>
                  <div>
                    <span className="text-[var(--text-muted)] block text-[9px] uppercase">
                      {isPredicted ? "Pred (P50)" : "Realized"}
                    </span>
                    <span className={isPredicted ? "text-[var(--text-primary)] font-semibold" : "text-[var(--text-secondary)]"}>
                      {stage.actual_duration_hours.toFixed(1)}h
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--text-muted)] block text-[9px] uppercase">Residual Shock</span>
                    <span className={`font-semibold ${residualFormatted.colorClass}`}>
                      {residualFormatted.formatted}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--text-muted)] block text-[9px] uppercase">
                      {accumulatedFormatted.isAhead ? "Ahead of Schedule" : "Total Delay"}
                    </span>
                    <span className={`font-bold ${accumulatedFormatted.colorClass}`}>
                      {accumulatedFormatted.formatted}
                    </span>
                  </div>
                </div>

                {/* Quantile Uncertainty Fan for Predicted Stages */}
                {isPredicted &&
                  stage.predicted_residual_p10 !== undefined &&
                  stage.predicted_residual_p10 !== null && (
                    <div className="mt-2.5 pt-2 border-t border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-2.5 py-1.5 rounded-lg text-[10px] font-mono">
                      <div className="flex items-center justify-between text-[var(--text-muted)] mb-1">
                        <span>Uncertainty Fan [P10 – P50 – P90]:</span>
                        <span className="text-[var(--text-secondary)] font-semibold">
                          Span: {((stage.predicted_residual_p90 || 0) - (stage.predicted_residual_p10 || 0)).toFixed(1)}h
                        </span>
                      </div>
                      <div className="flex items-center justify-between font-bold">
                        <span className={formatDelayHours(stage.predicted_residual_p10).colorClass}>
                          P10: {formatDelayHours(stage.predicted_residual_p10).formatted}
                        </span>
                        <span className="text-[var(--text-primary)]">
                          P50: {formatDelayHours(stage.predicted_residual_p50).formatted}
                        </span>
                        <span className={formatDelayHours(stage.predicted_residual_p90).colorClass}>
                          P90: {formatDelayHours(stage.predicted_residual_p90).formatted}
                        </span>
                      </div>
                    </div>
                  )}
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
};