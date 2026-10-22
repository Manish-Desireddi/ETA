"use client";

import React from "react";
import { BarChart3, Clock, ShieldAlert, TrendingUp, TrendingDown, Info } from "lucide-react";
import { formatDelayHours, formatFeatureName } from "../lib/formatters";

export interface ShapBreakdown {
  shipment_id: string;
  stage_sequence: number;
  base_value_hours: number;
  predicted_residual_hours: number;
  realized_residual_hours?: number | null;
  upstream_inherited_delay_hours: number;
  hub_congestion_hours: number;
  customs_cutoff_hours: number;
  route_resistance_hours: number;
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
    customs_cutoff_hours,
    route_resistance_hours,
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
      name: "Customs & Cutoff Rollover",
      delta: customs_cutoff_hours,
      desc: "Hours until shift cutoff, Friday night cliff, and cyclical arrival hour",
    },
    {
      name: "Route & Resistance Dynamics",
      delta: route_resistance_hours,
      desc: "Route historical delay rate, duration CV, and carrier reliability",
    },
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

  // Calculate domain min and max for normalized horizontal floating bar rendering
  const allValues = [
    base_value_hours,
    ...waterfallBars.map((b) => b.start),
    ...waterfallBars.map((b) => b.end),
    predicted_residual_hours,
    0,
  ];
  const domainMin = Math.min(...allValues) - 0.2;
  const domainMax = Math.max(...allValues) + 0.2;
  const domainRange = Math.max(1.0, domainMax - domainMin);

  const getPositionPercent = (val: number) => {
    return ((val - domainMin) / domainRange) * 100;
  };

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
      <div className="flex items-center justify-between pb-3 border-b border-[var(--border-default)]">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-[var(--text-primary)]" aria-hidden="true" />
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-primary)]">
                TreeSHAP Attribution (Stage {activeSeq})
              </h3>
              {isSimulated && (
                <span className="px-1.5 py-0.5 text-[9px] font-mono font-bold rounded bg-[var(--surface-subtle)] text-[var(--text-primary)] border border-[var(--border-focus)]">
                  Simulated Scenario Active
                </span>
              )}
            </div>
            <span className="text-[10px] font-mono text-[var(--text-muted)] block mt-0.5">
              {isRealized
                ? "Completed Stage Attribution (Model Expected Residual & Realized Stage Shock)"
                : "Predicted Residual Shock (Forward Ex-Ante Model Shock)"}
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
              <span className="text-[10px] text-[var(--text-secondary)] font-normal">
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

      {/* Cumulative Waterfall Chart */}
      <div className="bg-[var(--surface-base)] p-3 rounded-xl border border-[var(--border-default)] space-y-3">
        <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)] border-b border-[var(--border-subtle)] pb-1.5">
          <span>OPERATIONAL BUCKET</span>
          <span>CUMULATIVE RESIDUAL (HOURS)</span>
        </div>

        {/* Baseline Step: Base Value */}
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px] font-mono">
            <span className="font-semibold text-[var(--text-primary)]">
              {isRealized ? "Model Expected Residual Baseline" : "Base Expected Residual"}
            </span>
            <span className="text-[var(--text-secondary)]">{base_value_hours.toFixed(2)}h</span>
          </div>
          <div className="w-full bg-[var(--surface-subtle)] h-3 rounded-full relative overflow-hidden">
            <div
              className="bg-[var(--text-muted)] h-full rounded-full"
              style={{
                left: `${Math.max(0, getPositionPercent(Math.min(0, base_value_hours)))}%`,
                width: `${Math.max(4, Math.abs(getPositionPercent(base_value_hours) - getPositionPercent(0)))}%`,
                position: "relative",
              }}
            />
          </div>
        </div>

        {/* Intermediate Floating Increments */}
        {waterfallBars.map((bar, idx) => {
          const leftPct = getPositionPercent(Math.min(bar.start, bar.end));
          const widthPct = Math.max(2.5, (Math.abs(bar.delta) / domainRange) * 100);
          const barFmt = formatDelayHours(bar.delta);

          return (
            <div key={idx} className="space-y-1 pt-1">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="text-[var(--text-secondary)]">{bar.name}</span>
                <span className={`font-bold ${barFmt.colorClass}`}>
                  {barFmt.formatted}
                </span>
              </div>
              <div className="text-[10px] text-[var(--text-muted)] truncate" title={bar.desc}>
                {bar.desc}
              </div>
              <div className="w-full bg-[var(--surface-subtle)] h-2.5 rounded-full relative">
                {/* Zero line marker */}
                <div
                  className="absolute top-0 bottom-0 w-[1px] bg-[var(--border-default)] z-10"
                  style={{ left: `${getPositionPercent(0)}%` }}
                  aria-hidden="true"
                />
                {/* Floating bar */}
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    bar.isNeutral
                      ? "bg-[var(--border-default)] shadow-none"
                      : bar.isPositive
                      ? "bg-[var(--risk-critical)] shadow-sm"
                      : "bg-[var(--risk-low)] shadow-sm"
                  }`}
                  style={{
                    position: "absolute",
                    left: `${leftPct}%`,
                    width: bar.isNeutral ? "4px" : `${widthPct}%`,
                  }}
                />
              </div>
            </div>
          );
        })}

        {/* Final Step: Predicted / Realized Residual */}
        <div className="space-y-1 pt-2 border-t border-[var(--border-subtle)]">
          <div className="flex items-center justify-between text-[11px] font-mono font-bold">
            <span className="text-[var(--text-primary)]">
              {isRealized ? "Realized Stage Shock & Expected Residual" : "Final Predicted Stage Residual"}
            </span>
            <div className="text-right">
              {isRealized && activeShap.realized_residual_hours != null ? (
                <div className="flex items-center gap-1.5">
                  <span className={formatDelayHours(activeShap.realized_residual_hours).colorClass}>
                    Realized {formatDelayHours(activeShap.realized_residual_hours).formatted}
                  </span>
                  <span className="text-[10px] text-[var(--text-secondary)] font-normal">
                    (Model Exp {predResidualFmt.formatted})
                  </span>
                </div>
              ) : (
                <span className={predResidualFmt.colorClass}>
                  {predResidualFmt.formatted}
                </span>
              )}
            </div>
          </div>
          {(() => {
            const finalVal = activeShap.realized_residual_hours ?? predicted_residual_hours;
            const isFinalNeutral = Math.abs(finalVal) < 0.05;
            return (
              <div className="w-full bg-[var(--surface-subtle)] h-3 rounded-full relative overflow-hidden">
                <div
                  className={`h-full rounded-full ${
                    isFinalNeutral
                      ? "bg-[var(--border-default)]"
                      : finalVal > 0
                      ? "bg-[var(--risk-critical)]"
                      : "bg-[var(--risk-low)]"
                  }`}
                  style={{
                    left: `${Math.max(0, getPositionPercent(Math.min(0, finalVal)))}%`,
                    width: `${Math.max(5, Math.abs(getPositionPercent(finalVal) - getPositionPercent(0)))}%`,
                    position: "relative",
                  }}
                />
              </div>
            );
          })()}
        </div>
      </div>

      {/* Top Individual Feature Drivers */}
      <div>
        <h4 className="text-[10px] font-bold text-[var(--text-muted)] uppercase tracking-wider mb-2 font-mono">
          Top Local Feature Drivers (TreeSHAP)
        </h4>
        <div className="grid grid-cols-2 gap-2">
          {top_features.map((feat, i) => {
            const featFmt = formatDelayHours(feat.shap_value_hours);
            return (
              <div
                key={i}
                className="p-2 bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md flex items-center justify-between text-[11px] font-mono"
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