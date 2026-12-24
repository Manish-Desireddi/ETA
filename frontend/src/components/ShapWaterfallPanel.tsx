"use client";

import React from "react";
import { BarChart3, ShieldAlert, TrendingUp, TrendingDown, Info } from "lucide-react";
import { formatDelayHours, formatFeatureName } from "../lib/formatters";

export interface ShapBreakdown {
  shipment_id: string;
  stage_sequence: number;
  base_value_hours: number;
  predicted_residual_hours: number;
  realized_residual_hours?: number | null;
  upstream_inherited_delay_hours: number;
  hub_congestion_hours: number;
  schedule_cutoff_hours: number;
  route_resistance_hours: number;
  trip_adjustment_hours?: number;
  top_features: Array<{
    feature_name: string;
    shap_value_hours: number;
  }>;
}

interface ShapWaterfallPanelProps {
  shapData?: ShapBreakdown | null;
  data?: ShapBreakdown | null;
  isLoading: boolean;
  stageSeq?: number;
  stageSequence?: number;
  inspectionHorizon?: number;
  isSimulated?: boolean;
}

export const ShapWaterfallPanel: React.FC<ShapWaterfallPanelProps> = ({
  shapData,
  data,
  isLoading,
  stageSeq,
  stageSequence,
  inspectionHorizon = 3,
  isSimulated = false,
}) => {
  const activeShap = shapData || data || null;
  const activeSeq = stageSeq ?? stageSequence ?? 1;

  if (isLoading && !activeShap) {
    return (
      <div className="flex flex-col items-center justify-center p-6 text-[var(--text-muted)] gap-2 h-48">
        <div className="w-6 h-6 border-2 border-[var(--text-primary)] border-t-transparent rounded-full animate-spin" />
        <span className="text-xs font-mono">Calculating TreeSHAP stage attributions...</span>
      </div>
    );
  }

  if (!activeShap) {
    return (
      <div className="text-center py-12 text-xs text-[var(--text-muted)]">
        <Info className="w-6 h-6 mx-auto mb-2 text-[var(--text-muted)]" aria-hidden="true" />
        <span>No XAI explanation available for this stage.</span>
      </div>
    );
  }

  const {
    base_value_hours,
    predicted_residual_hours,
    upstream_inherited_delay_hours,
    hub_congestion_hours,
    schedule_cutoff_hours,
    route_resistance_hours,
    trip_adjustment_hours = 0,
    top_features,
  } = activeShap;

  // Build true cumulative waterfall steps
  const steps = [
    {
      name: "Upstream Inherited Delay",
      delta: upstream_inherited_delay_hours,
      desc: "Accumulated delay memory, velocity, and upstream dwell z-score",
    },
    {
      name: "Hub & Queue Congestion",
      delta: hub_congestion_hours,
      desc: "Rolling 24h arrival density, queue utilization proxy, and congestion x dwell",
    },
    {
      name: "Dispatch Cutoff Timing",
      delta: schedule_cutoff_hours,
      desc: "Hours until shift cutoff, Friday night cliff, and cyclical arrival hour",
    },
    {
      name: "Route & Resistance Dynamics",
      delta: route_resistance_hours,
      desc: "Route historical delay rate, duration CV, and carrier reliability",
    },
    ...(activeSeq > inspectionHorizon
      ? [
          {
            name: "Trip-Level Adjustment",
            delta: trip_adjustment_hours,
            desc: "Fits this stage to the whole-trip arrival forecast and any time already elapsed",
          },
        ]
      : []),
  ];

  // Calculate running cumulative positions
  let currentRunning = base_value_hours;
  const waterfallBars = steps.map((s) => {
    const start = currentRunning;
    const end = start + s.delta;
    currentRunning = end;
    const isNeutral = Math.abs(s.delta) < 0.05;
    return {
      ...s,
      start,
      end,
      isPositive: s.delta >= 0,
      isNeutral,
    };
  });

  const isRealized = activeSeq <= (inspectionHorizon ?? 3);
  const predResidualFmt = formatDelayHours(predicted_residual_hours);

  return (
    <div
      role="region"
      aria-label="Additive TreeSHAP attribution waterfall breakdown for stage duration residual"
      className={`flex flex-col gap-4 font-sans text-xs relative transition-opacity duration-200 ${
        isLoading ? "opacity-60 pointer-events-none" : "opacity-100"
      }`}
    >
      {isLoading && (
        <div className="absolute top-0 left-0 right-0 h-0.5 bg-[var(--surface-subtle)] overflow-hidden z-30">
          <div className="h-full bg-[var(--text-primary)] animate-pulse w-full" />
        </div>
      )}
      {/* Header Summary */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 pb-3 border-b border-[var(--border-default)]">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-[var(--text-primary)]" aria-hidden="true" />
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-primary)]">
                TreeSHAP Attribution (Stage {activeSeq})
              </h3>
              {isSimulated && (
                <span className="px-1.5 py-0.5 text-xs font-mono font-bold rounded bg-[var(--surface-subtle)] text-[var(--text-primary)] border border-[var(--border-focus)]">
                  Simulated Scenario Active
                </span>
              )}
            </div>
            <span className="text-xs font-mono text-[var(--text-muted)] block mt-0.5">
              {isRealized
                ? "Completed stage: what the model expected vs what happened"
                : "Predicted stage: what is driving the forecast"}
            </span>
          </div>
        </div>
        <div className="text-xs font-mono text-right">
          <span className="text-[var(--text-muted)]">Base: {base_value_hours.toFixed(2)}h → </span>
          {isRealized && activeShap.realized_residual_hours != null ? (
            <span className="inline-flex items-center gap-1.5 font-bold">
              <span className={formatDelayHours(activeShap.realized_residual_hours).colorClass}>
                Realized: {formatDelayHours(activeShap.realized_residual_hours).formatted}
              </span>
              <span className="text-xs text-[var(--text-secondary)] font-normal">
                (Model Exp: {predResidualFmt.formatted})
              </span>
            </span>
          ) : (
            <span className={`font-bold ${predResidualFmt.colorClass}`}>
              {isRealized ? "Realized: " : "Pred: "}{predResidualFmt.formatted}
            </span>
          )}
        </div>
      </div>

      {/* Diverging contribution chart: bars grow from a shared zero axis */}
      {(() => {
        const finalVal = activeShap.realized_residual_hours ?? predicted_residual_hours;
        const span = Math.max(
          0.5,
          Math.abs(base_value_hours),
          Math.abs(finalVal),
          ...waterfallBars.map((x) => Math.abs(x.delta)),
        );
        const Row = ({ label, desc, value, strong }: { label: string; desc?: string; value: number; strong?: boolean }) => {
          const fmt = formatDelayHours(value);
          const neutral = Math.abs(value) < 0.05;
          const widthPct = neutral ? 0.8 : Math.max(1.5, (Math.abs(value) / span) * 50);
          const color = neutral ? "var(--text-muted)" : value > 0 ? "var(--risk-critical)" : "var(--risk-low)";
          return (
            <div className={strong ? "pt-3 mt-1 border-t border-[var(--border-subtle)]" : ""}>
              <div className="flex items-baseline justify-between gap-3">
                <span className={`text-sm ${strong ? "font-bold text-[var(--text-primary)]" : "font-medium text-[var(--text-secondary)]"}`}>
                  {label}
                </span>
                <span className={`text-sm font-mono font-bold shrink-0 ${fmt.colorClass}`}>{fmt.formatted}</span>
              </div>
              {desc && <div className="text-xs text-[var(--text-muted)] mb-1" title={desc}>{desc}</div>}
              <div className="relative h-3 mt-1" role="img" aria-label={`${label}: ${fmt.formatted}`}>
                <span className="absolute inset-y-1 left-0 right-0 rounded-full bg-[var(--surface-subtle)]" />
                <span
                  className="absolute inset-y-0.5 rounded-sm transition-all duration-300"
                  style={{
                    background: color,
                    width: `${widthPct}%`,
                    left: value >= 0 ? "50%" : `${50 - widthPct}%`,
                  }}
                />
                <span className="absolute inset-y-0 left-1/2 w-px bg-[var(--text-secondary)]" />
              </div>
            </div>
          );
        };
        return (
          <div className="bg-[var(--surface-base)] p-4 rounded-xl border border-[var(--border-default)] space-y-3">
            <div className="flex items-center justify-between text-xs text-[var(--text-muted)] border-b border-[var(--border-subtle)] pb-2">
              <span className="text-[var(--risk-low)]">← pulls earlier</span>
              <span className="font-semibold uppercase tracking-wider">Effect on stage duration (hours)</span>
              <span className="text-[var(--risk-critical)]">pushes later →</span>
            </div>
            <Row label={isRealized ? "Model baseline" : "Baseline (typical stage)"} value={base_value_hours} />
            {waterfallBars.map((bar) => (
              <Row key={bar.name} label={bar.name} desc={bar.desc} value={bar.delta} />
            ))}
            <Row
              strong
              label={isRealized ? "Realized stage result" : "Predicted stage result"}
              value={finalVal}
            />
            {isRealized && activeShap.realized_residual_hours != null && (
              <div className="text-xs text-[var(--text-muted)]">Model expected {predResidualFmt.formatted} for this stage.</div>
            )}
          </div>
        );
      })()}

      {/* Top Individual Feature Drivers */}
      <div>
        <h4 className="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wider mb-2 font-mono">
          Top Local Feature Drivers (TreeSHAP)
        </h4>
        <div className="grid grid-cols-2 gap-2">
          {top_features.map((feat, i) => {
            const featFmt = formatDelayHours(feat.shap_value_hours);
            return (
              <div
                key={i}
                className="p-2 bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md flex items-center justify-between text-xs font-mono"
              >
                <span className="text-[var(--text-secondary)] font-medium leading-tight pr-2" title={feat.feature_name}>
                  {formatFeatureName(feat.feature_name)}
                </span>
                <span className={`font-bold ${featFmt.colorClass}`}>
                  {featFmt.formatted}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};