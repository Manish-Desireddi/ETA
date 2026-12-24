"use client";

import React, { useEffect, useRef } from "react";
import {
  ArrowRight,
  AlertCircle,
  CheckCircle2,
  Layers,
  ShieldCheck,
  GitCommit,
  Crosshair,
  SlidersHorizontal,
  Building2,
} from "lucide-react";
import {
  formatDelayHours,
  formatShipmentId,
  formatHubTitle,
  formatHubCity,
  formatRoute,
  formatFeedTime,
  formatCarrier,
} from "../lib/formatters";

const TIER_COLOR: Record<string, string> = {
  CRITICAL: "var(--risk-critical)",
  ELEVATED: "var(--risk-elevated)",
  LOW: "var(--risk-low)",
  "NO RISK": "var(--risk-none)",
};

const TIER_WORD: Record<string, string> = {
  CRITICAL: "Critical",
  ELEVATED: "Elevated",
  LOW: "Low",
  "NO RISK": "On time",
};

const STATUS_WORD: Record<string, string> = { COMPLETED: "Done", CURRENT: "Last finished", PREDICTED: "Ahead" };

export interface StageDetail {
  stage_id: string;
  stage_sequence: number;
  stage_name: string;
  stage_type: "TRANSIT" | "DWELL";
  from_node: string;
  to_node: string;
  from_name: string;
  to_name: string;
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
    origin_name: string;
    destination_name: string;
    status: string;
    total_scheduled_duration_hours: number;
    total_actual_duration_hours: number | null;
    total_delay_hours: number;
    sla_target_hours: number;
    sla_breached: boolean | null;
    risk_tier: string;
    current_stage_sequence: number;
  };
  stages: StageDetail[];
  inspection_stage: number;
  current_stage_elapsed_hours?: number;
  route_trips_seen?: number;
  p10_eta_ts: string;
  p50_eta_ts: string;
  p90_eta_ts: string;
  p50_total_delay_hours: number;
  sla_breach_probability: number;
  risk_tier: string;
}

/** Set while the panel shows a simulation instead of the forecast. */
export interface ActiveScenario {
  changes: string;
  forecastDelayHours: number;
  forecastEtaTs: string;
}

interface CascadeTimelineDAGProps {
  scenario?: ActiveScenario | null;
  onExitScenario?: () => void;
  routeErrorHours?: { new?: number; known?: number };
  cascadeData?: StageCascadeData | null;
  data?: StageCascadeData | null;
  isLoading: boolean;
  selectedStageSeq: number;
  onSelectStage: (seq: number) => void;
  inspectionHorizon: number;
  onHorizonChange: (horizon: number) => void;
  routeMap?: React.ReactNode;
}

export const CascadeTimelineDAG: React.FC<CascadeTimelineDAGProps> = ({
  cascadeData,
  data,
  isLoading,
  selectedStageSeq,
  onSelectStage,
  inspectionHorizon,
  onHorizonChange,
  routeMap,
  scenario,
  onExitScenario,
  routeErrorHours,
}) => {
  const activeData = cascadeData || data || null;
  const scrollRef = useRef<HTMLElement>(null);
  const tripId = activeData?.shipment.shipment_id;
  useEffect(() => {
    scrollRef.current?.scrollTo(0, 0);
  }, [tripId]);

  if (isLoading && !activeData) {
    return (
      <div className="flex flex-col items-center justify-center h-full bg-[var(--surface-base)] p-8 text-[var(--text-muted)] gap-3">
        <div className="w-7 h-7 border-2 border-[var(--text-primary)] border-t-transparent rounded-full animate-spin" />
        <span className="text-xs font-mono">Calculating the forecast...</span>
      </div>
    );
  }

  if (!activeData) {
    return (
      <div className="flex flex-col items-center justify-center h-full bg-[var(--surface-base)] p-8 text-[var(--text-muted)] text-center">
        <Layers className="w-10 h-10 mb-3 text-[var(--text-muted)]" aria-hidden="true" />
        <span className="text-sm font-semibold text-[var(--text-secondary)]">No trip selected</span>
        <span className="text-xs text-[var(--text-muted)] mt-1 max-w-sm">
          Choose a trip from the list to see its forecast.
        </span>
      </div>
    );
  }

  const { shipment, stages, p10_eta_ts, p50_eta_ts, p90_eta_ts, p50_total_delay_hours, sla_breach_probability } =
    activeData;

  // A truck on the road can only be forecast from stages it has finished.
  const lastHorizon =
    shipment.status === "IN_TRANSIT"
      ? Math.min(shipment.current_stage_sequence, stages.length - 1)
      : stages.length - 1;
  const horizons = stages.map((s) => s.stage_sequence).filter((seq) => seq <= Math.max(1, lastHorizon));
  const riskColor = TIER_COLOR[activeData.risk_tier] ?? TIER_COLOR.LOW;
  const riskWord = TIER_WORD[activeData.risk_tier] ?? TIER_WORD.LOW;
  const elapsedHours = activeData.current_stage_elapsed_hours ?? 0;
  const runningSeq = elapsedHours >= 0.05 ? activeData.inspection_stage + 1 : null;
  const cardBorder = scenario ? "border-dashed border-[var(--risk-elevated)]" : "border-[var(--border-default)]";
  const latenessAllowance = shipment.sla_target_hours - shipment.total_scheduled_duration_hours;

  return (
    <section
      ref={scrollRef}
      aria-label="Trip forecast"
      className={`h-full min-h-0 bg-[var(--surface-base)] overflow-y-auto relative transition-opacity duration-200 ${
        isLoading ? "opacity-60 pointer-events-none" : "opacity-100"
      }`}
    >
      {isLoading && (
        <div className="absolute top-0 left-0 right-0 h-0.5 bg-[var(--surface-subtle)] overflow-hidden z-30">
          <div className="h-full bg-[var(--text-primary)] animate-pulse w-full" />
        </div>
      )}
      {/* Stays in view while scrolling, so a scenario is never mistaken for the forecast */}
      {scenario && (
        <div className="sticky top-0 z-20 bg-[var(--surface-subtle)]">
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b border-[var(--risk-elevated-border)] bg-[var(--risk-elevated-bg)] text-xs">
            <p className="flex-1 basis-56">
              <strong className="text-[var(--risk-elevated)]">Scenario, not the forecast.</strong> {scenario.changes}. The forecast
              is {formatDelayHours(scenario.forecastDelayHours).statusText}, arriving {formatFeedTime(scenario.forecastEtaTs)}.
            </p>
            <button
              type="button"
              onClick={onExitScenario}
              className="min-h-8 px-3 rounded-md font-semibold border border-[var(--border-default)] bg-[var(--surface-base)] text-[var(--text-primary)] hover:bg-[var(--surface-hover)] cursor-pointer"
            >
              Back to forecast
            </button>
          </div>
        </div>
      )}
      {/* Summary: route, late risk, arrival and forecast point */}
      <div className="p-4 border-b border-[var(--border-default)] bg-[var(--surface-subtle)] space-y-3">
        <div>
          <h2
            className="text-base font-bold text-[var(--text-primary)] flex items-center gap-2 flex-wrap"
            title={`${formatHubTitle(shipment.origin_name)} → ${formatHubTitle(shipment.destination_name)}`}
          >
            {formatRoute(shipment.origin_name, shipment.destination_name)}
          </h2>
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)] mt-0.5">
            <span className="font-mono font-semibold text-[var(--text-secondary)]" title={shipment.shipment_id}>
              {formatShipmentId(shipment.shipment_id)}
            </span>
            <button
              type="button"
              onClick={() => navigator.clipboard?.writeText(shipment.shipment_id)}
              className="px-2 min-h-8 rounded border border-[var(--border-default)] hover:bg-[var(--surface-hover)] text-xs"
              aria-label="Copy full shipment ID"
            >
              Copy ID
            </button>
            <span aria-hidden="true">·</span>
            <span>{formatCarrier(shipment.carrier_id)}</span>
          </div>
        </div>

        <div className="grid grid-cols-5 gap-2">
          <div className={`col-span-3 px-3 py-2 bg-[var(--surface-base)] border ${cardBorder} rounded-lg`}>
            <div
              className="text-xs text-[var(--text-muted)] uppercase tracking-wider font-semibold"
              title="Chance of arriving later than 80% of past trips would, relative to the typical duration. The feed has no contractual SLA."
            >
              {scenario ? "Scenario late risk" : "Late-arrival risk"}
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-3xl font-bold font-mono leading-none" style={{ color: riskColor }}>
                {(sla_breach_probability * 100).toFixed(sla_breach_probability >= 0.995 || sla_breach_probability < 0.1 ? 1 : 0)}%
              </span>
              <span className="text-xs font-semibold" style={{ color: riskColor }}>
                {riskWord}
              </span>
            </div>
            <div
              className="relative h-2 mt-2 rounded-full bg-[var(--surface-subtle)] overflow-hidden"
              role="meter"
              aria-label="Late-arrival probability"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(sla_breach_probability * 100)}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${Math.max(2, sla_breach_probability * 100)}%`, background: riskColor }}
              />
              <span className="absolute top-0 bottom-0 left-[30%] w-px bg-[var(--border-focus)] opacity-50" aria-hidden="true" />
              <span className="absolute top-0 bottom-0 left-[60%] w-px bg-[var(--border-focus)] opacity-50" aria-hidden="true" />
            </div>
            <div className="text-xs text-[var(--text-muted)] mt-1.5">Late means over {latenessAllowance.toFixed(1)}h behind typical</div>
          </div>

          <div className={`col-span-2 px-3 py-2 bg-[var(--surface-base)] border ${cardBorder} rounded-lg`}>
            <div className="text-xs text-[var(--text-muted)] uppercase tracking-wider font-semibold">{scenario ? "Scenario arrival" : "Projected arrival"}</div>
            <div className="text-sm font-mono font-bold text-[var(--text-primary)]">{formatFeedTime(p50_eta_ts)}</div>
            {(() => {
              const p50Fmt = formatDelayHours(p50_total_delay_hours);
              return <div className={`text-sm font-mono font-semibold ${p50Fmt.colorClass}`}>{p50Fmt.statusText}</div>;
            })()}
            <div className="text-xs text-[var(--text-muted)] font-mono" title="80% prediction interval (P10 to P90)">
              {formatFeedTime(p10_eta_ts)} – {formatFeedTime(p90_eta_ts)}
            </div>
          </div>
        </div>

        {activeData.route_trips_seen === 0 && (
          <p className="text-xs text-[var(--text-secondary)]">
            <strong className="text-[var(--risk-elevated)]">New route.</strong> The model has no past trips on it, so expect a less
            accurate forecast
            {routeErrorHours?.new && routeErrorHours.known
              ? `: ${routeErrorHours.new.toFixed(1)}h average error in testing, against ${routeErrorHours.known.toFixed(1)}h on known routes.`
              : "."}
          </p>
        )}

        {/* Horizon selector: the forecast is re-run as if only the first N stages were known */}
        <div className="pt-2.5 border-t border-[var(--border-subtle)] space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)]">
              <Crosshair className="w-3.5 h-3.5 text-[var(--text-primary)]" aria-hidden="true" />
              <span className="font-semibold text-[var(--text-primary)]">Forecast as of end of</span>
            </div>
            <div
              role="radiogroup"
              aria-label="Forecast as of end of stage"
              className="flex flex-wrap items-center gap-1 bg-[var(--surface-base)] p-1 rounded-lg border border-[var(--border-default)] max-w-full"
            >
              {horizons.map((h) => {
                const isActive = activeData.inspection_stage === h;
                return (
                  <button
                    type="button"
                    key={h}
                    onClick={() => onHorizonChange(h)}
                    role="radio"
                    aria-checked={isActive}
                    aria-label={`Forecast as of end of stage ${h}`}
                    className={`min-h-8 px-3 text-xs rounded font-semibold transition-all focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] ${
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
          <p className="text-xs text-[var(--text-muted)]">
            Later stages are predicted.
            {runningSeq !== null && ` Stage ${runningSeq} has been running for ${elapsedHours.toFixed(1)}h, which the forecast accounts for.`}
          </p>
        </div>
      </div>

      <div
        role="region"
        aria-label="Stages"
        className="p-4 space-y-3"
      >
        {/* Cumulative delay timeline: where the delay builds up */}
        {(() => {
          const maxAbs = Math.max(1, ...stages.map((st) => Math.abs(st.accumulated_delay_hours)));
          return (
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-base)] p-3">
              <div className="flex items-center justify-between text-xs mb-2">
                <span className="uppercase tracking-wider font-semibold text-[var(--text-muted)]">Delay building up</span>
                <span className="text-[var(--text-muted)]">solid = happened · hatched = predicted</span>
              </div>
              <div className="flex items-stretch gap-1.5 overflow-x-auto pb-1" role="list">
                {stages.map((st) => {
                  const v = st.accumulated_delay_hours;
                  const pct = Math.max(4, (Math.abs(v) / maxAbs) * 100);
                  const fmt = formatDelayHours(v);
                  const predicted = st.status === "PREDICTED";
                  const color = v > 0.05 ? "var(--risk-critical)" : v < -0.05 ? "var(--risk-low)" : "var(--text-muted)";
                  return (
                    <button
                      type="button"
                      role="listitem"
                      key={st.stage_id}
                      onClick={() => onSelectStage(st.stage_sequence)}
                      aria-label={`Stage ${st.stage_sequence} cumulative delay ${fmt.formatted}, ${st.status}`}
                      className={`flex-1 min-w-[3.25rem] flex flex-col items-center gap-1 rounded-md py-1 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] ${
                        selectedStageSeq === st.stage_sequence ? "bg-[var(--surface-subtle)]" : "hover:bg-[var(--surface-hover)]"
                      }`}
                    >
                      <span className={`text-xs font-mono font-semibold ${fmt.colorClass}`}>{fmt.formatted}</span>
                      <span className="relative w-full h-12 flex items-end justify-center">
                        <span
                          className="w-3/5 rounded-t"
                          style={{
                            height: `${pct}%`,
                            background: predicted
                              ? `repeating-linear-gradient(45deg, ${color}, ${color} 3px, transparent 3px, transparent 6px)`
                              : color,
                            border: predicted ? `1px dashed ${color}` : undefined,
                          }}
                        />
                      </span>
                      <span className="text-xs text-[var(--text-muted)]">S{st.stage_sequence}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })()}

        {routeMap}

        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs text-[var(--text-muted)]">
          <span className="uppercase tracking-wider font-semibold">Stages</span>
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
              ? "Delay shrank"
              : alpha > 1.20
              ? "Delay grew"
              : "Delay unchanged";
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
                aria-label={`Stage ${stage.stage_sequence}: ${stage.stage_name}, status ${stage.status}, ${alphaLabel.toLowerCase()}`}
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
                        <span className="text-xs font-mono px-1.5 py-0.2 rounded bg-[var(--surface-subtle)] text-[var(--text-muted)] border border-[var(--border-subtle)] font-normal">
                          {stage.stage_type === "DWELL" ? "Stop" : "Driving"}
                        </span>
                        {stage.is_imputed_flag && (
                          <span
                            title="Telemetry gaps for this stage were filled by kinematic imputation"
                            className="text-xs font-mono px-1.5 py-0.5 rounded bg-[var(--surface-subtle)] text-[var(--text-secondary)] border border-[var(--border-default)] font-medium"
                          >
                            Imputed
                          </span>
                        )}
                      </h3>
                      <div
                        className="text-xs text-[var(--text-secondary)] flex flex-wrap items-center gap-1.5 mt-0.5"
                        title={
                          stage.stage_type === "DWELL" || stage.from_node === stage.to_node
                            ? formatHubTitle(stage.from_name)
                            : `${formatHubTitle(stage.from_name)} → ${formatHubTitle(stage.to_name)}`
                        }
                      >
                        {stage.stage_type === "DWELL" || stage.from_node === stage.to_node ? (
                          <>
                            <Building2 className="w-3 h-3 shrink-0" aria-hidden="true" />
                            <span>At {formatHubCity(stage.from_name)} hub</span>
                          </>
                        ) : (
                          <>
                            <span>{formatHubCity(stage.from_name, stage.to_name)}</span>
                            <ArrowRight className="w-3 h-3 shrink-0" aria-hidden="true" />
                            <span>{formatHubCity(stage.to_name, stage.from_name)}</span>
                          </>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Status & Alpha Badge */}
                  <div className="flex items-center gap-1.5">
                    <span title={`Delay after this stage against the delay before it: ${alpha.toFixed(2)}x`} className={`px-2 py-0.5 text-xs font-mono font-bold rounded-md border ${alphaBadgeColor}`}>
                      {alphaLabel}
                    </span>
                    <span
                      className={`px-2 py-0.5 text-xs font-bold rounded-md uppercase tracking-wider font-mono ${
                        isCompleted
                          ? "bg-[var(--risk-low-bg)] text-[var(--risk-low)] border border-[var(--risk-low-border)]"
                          : isCurrent
                          ? "bg-[var(--surface-subtle)] text-[var(--text-primary)] border border-[var(--border-focus)]"
                          : "bg-[var(--surface-base)] text-[var(--text-muted)] border border-[var(--border-default)]"
                      }`}
                    >
                      {stage.stage_sequence === runningSeq ? `Running ${elapsedHours.toFixed(1)}h` : STATUS_WORD[stage.status] ?? stage.status}
                    </span>
                  </div>
                </div>

                {/* Stage Metrics Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono pt-2 border-t border-[var(--border-subtle)]">
                  <div>
                    <span className="text-[var(--text-muted)] block text-xs uppercase" title="Median duration of this leg or hub; legs with little history use distance and vehicle type">Typical</span>
                    <span className="text-[var(--text-secondary)]">{stage.scheduled_duration_hours.toFixed(1)}h</span>
                  </div>
                  <div>
                    <span className="text-[var(--text-muted)] block text-xs uppercase">
                      {isPredicted ? "Expected" : "Actual"}
                    </span>
                    <span className={isPredicted ? "text-[var(--text-primary)] font-semibold" : "text-[var(--text-secondary)]"}>
                      {stage.actual_duration_hours.toFixed(1)}h
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--text-muted)] block text-xs uppercase">Vs. typical</span>
                    <span className={`font-semibold ${residualFormatted.colorClass}`}>
                      {residualFormatted.formatted}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--text-muted)] block text-xs uppercase">
                      {accumulatedFormatted.isAhead ? "Ahead so far" : "Total delay"}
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
                    (() => {
                      const lo = stage.predicted_residual_p10 ?? 0;
                      const mid = stage.predicted_residual_p50 ?? 0;
                      const hi = stage.predicted_residual_p90 ?? 0;
                      const min = Math.min(lo, 0) - 0.2;
                      const max = Math.max(hi, 0) + 0.2;
                      const pos = (v: number) => `${((v - min) / (max - min)) * 100}%`;
                      return (
                        <div className="mt-2.5 bg-[var(--surface-subtle)] px-3 py-2 rounded-lg text-xs">
                          <div className="flex items-center justify-between text-[var(--text-muted)] mb-1.5">
                            <span>Likely range (80%)</span>
                            <span className="font-mono text-[var(--text-secondary)] font-semibold">
                              {formatDelayHours(lo).formatted} to {formatDelayHours(hi).formatted}
                            </span>
                          </div>
                          <div className="relative h-3" aria-hidden="true">
                            <span className="absolute top-1/2 left-0 right-0 h-px bg-[var(--border-default)]" />
                            <span className="absolute top-0 bottom-0 w-px bg-[var(--text-muted)]" style={{ left: pos(0) }} />
                            <span
                              className="absolute top-1 h-1 rounded-full bg-[var(--text-secondary)] opacity-60"
                              style={{ left: pos(lo), width: `calc(${pos(hi)} - ${pos(lo)})` }}
                            />
                            <span
                              className="absolute top-0 w-1.5 h-3 rounded-sm bg-[var(--text-primary)]"
                              style={{ left: `calc(${pos(mid)} - 3px)` }}
                            />
                          </div>
                          <div className="flex justify-between font-mono mt-1 text-[var(--text-muted)]">
                            <span>best {formatDelayHours(lo).formatted}</span>
                            <span className="text-[var(--text-primary)] font-semibold">likely {formatDelayHours(mid).formatted}</span>
                            <span>worst {formatDelayHours(hi).formatted}</span>
                          </div>
                        </div>
                      );
                    })()
                  )}
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
};