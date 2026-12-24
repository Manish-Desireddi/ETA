"use client";

import React, { useState, useEffect } from "react";
import { Sliders, RotateCcw, Warehouse, Clock, Gauge, Play } from "lucide-react";
import { formatDelayHours, formatShipmentId, formatFeedTime } from "../lib/formatters";

export interface SimulationResult {
  shipment_id: string;
  baseline_p50_eta_ts: string;
  baseline_p50_delay_hours: number;
  baseline_sla_breach_probability: number;
  simulated_p10_eta_ts: string;
  simulated_p50_eta_ts: string;
  simulated_p90_eta_ts: string;
  simulated_p50_delay_hours: number;
  simulated_sla_breach_probability: number;
  delta_delay_hours: number;
  delta_breach_probability: number;
  simulated_risk_tier?: string;
  effects: { load_doubling: MeasuredEffect; carry: Record<"DWELL" | "TRANSIT", MeasuredEffect> };
}

interface MeasuredEffect {
  hours: number;
  low: number;
  high: number;
  n_stages: number;
}

const toMinutes = (hours: number) => (hours * 60).toFixed(1);

interface WhatIfSimulatorProps {
  shipmentId: string;
  onSimulate: (params: {
    congestionMult: number;
    dwellOffset: number;
    speedMult: number;
    targetStageSeq?: number;
  }) => Promise<SimulationResult | null>;
  onReset?: () => void;
  isSimulating: boolean;
  inspectionHorizon?: number;
  selectedStageSeq?: number;
  remainingDwellStages?: number;
}

export const WhatIfSimulator: React.FC<WhatIfSimulatorProps> = ({
  shipmentId,
  onSimulate,
  onReset,
  isSimulating,
  inspectionHorizon = 3,
  selectedStageSeq = 3,
  remainingDwellStages,
}) => {
  const [congestionMult, setCongestionMult] = useState(1.0);
  const [dwellOffset, setDwellOffset] = useState(0.0);
  const [speedMult, setSpeedMult] = useState(1.0);
  const [simResult, setSimResult] = useState<SimulationResult | null>(null);

  // Cross-shipment hygiene: reset sliders and simulated results when selected shipment or horizon changes
  useEffect(() => {
    setCongestionMult(1.0);
    setDwellOffset(0.0);
    setSpeedMult(1.0);
    setSimResult(null);
  }, [shipmentId, inspectionHorizon]);

  const noDwellLeft = remainingDwellStages === 0;
  const isDefault = congestionMult === 1.0 && dwellOffset === 0.0 && speedMult === 1.0;
  const pct = (v: number) => `${(v * 100).toFixed(v >= 0.995 || v < 0.1 ? 1 : 0)}%`;

  const handleApply = async () => {
    const res = await onSimulate({
      congestionMult,
      dwellOffset,
      speedMult,
      targetStageSeq: selectedStageSeq,
    });
    if (res) {
      setSimResult(res);
    }
  };

  const handleReset = () => {
    setCongestionMult(1.0);
    setDwellOffset(0.0);
    setSpeedMult(1.0);
    setSimResult(null);
    onReset?.();
  };

  return (
    <div className="flex flex-col gap-4 text-[var(--text-primary)]">
      {/* Header with Inspection Horizon Badge */}
      <div className="flex items-center justify-between pb-3 border-b border-[var(--border-subtle)]">
        <div className="flex items-center gap-2">
          <Sliders className="w-4 h-4 text-[var(--text-primary)] shrink-0" aria-hidden="true" />
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-primary)]">
              What-If Disruption Simulator
            </h3>
            <span className="text-xs font-mono text-[var(--text-muted)]">
              Horizon s={inspectionHorizon} &bull; Perturbation Cascade
            </span>
          </div>
        </div>
        <button
          type="button"
          onClick={handleReset}
          disabled={isSimulating}
          className="flex items-center gap-1.5 text-xs font-mono text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors px-2.5 py-1 rounded-md bg-[var(--surface-subtle)] border border-[var(--border-default)] hover:border-[var(--border-focus)] focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] disabled:opacity-50"
        >
          <RotateCcw className="w-3 h-3" aria-hidden="true" />
          Reset Defaults
        </button>
      </div>

      {/* Sliders Grid */}
      <div className="space-y-3.5">
        {/* Slider 1: Congestion */}
        <div className="bg-[var(--surface-subtle)] p-3.5 rounded-xl border border-[var(--border-subtle)]">
          <div className="flex items-center justify-between text-xs mb-1">
            <label
              htmlFor="congestion-slider"
              className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5"
            >
              <Warehouse className="w-3.5 h-3.5 text-[var(--text-primary)] shrink-0" aria-hidden="true" />
              Downstream Sort Hub Congestion
            </label>
            <span className="font-mono font-bold text-[var(--text-primary)]">{congestionMult.toFixed(1)}x Density</span>
          </div>
          <p id="congestion-slider-hint" className="text-xs text-[var(--text-muted)] mb-2.5">
            {noDwellLeft
              ? "No hub stops left after this horizon, so hub load cannot change the arrival"
              : "More or fewer trucks arriving at the remaining hubs than usual"}
          </p>
          <input
            id="congestion-slider"
            type="range"
            min="0.5"
            max="3.0"
            step="0.1"
            value={congestionMult}
            onChange={(e) => setCongestionMult(parseFloat(e.target.value))}
            disabled={noDwellLeft}
            aria-label="Downstream sort hub arrival density multiplier"
            aria-describedby="congestion-slider-hint"
            className="w-full accent-[var(--accent-primary)] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed h-1.5 rounded-lg bg-[var(--surface-card)]"
          />
          <div className="flex justify-between text-xs font-mono text-[var(--text-muted)] mt-1">
            <span>0.5x (Quiet hub)</span>
            <span>1.0x (Normal)</span>
            <span>3.0x (Backlog)</span>
          </div>
        </div>

        {/* Slider 2: Inbound Dwell Offset */}
        <div className="bg-[var(--surface-subtle)] p-3.5 rounded-xl border border-[var(--border-subtle)]">
          <div className="flex items-center justify-between text-xs mb-1">
            <label
              htmlFor="dwell-slider"
              className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5"
            >
              <Clock className="w-3.5 h-3.5 text-[var(--risk-elevated)] shrink-0" aria-hidden="true" />
              Dwell Offset (each remaining hub dwell stage)
            </label>
            <span className="font-mono font-bold text-[var(--risk-elevated)]">
              {dwellOffset > 0 ? `+${dwellOffset.toFixed(1)}h` : `${dwellOffset.toFixed(1)}h`}
            </span>
          </div>
          <p id="dwell-slider-hint" className="text-xs text-[var(--text-muted)] mb-2.5">
            {noDwellLeft
              ? "No hub stops left after this horizon, so there is no dwell to change"
              : "Extra or saved time at each remaining hub, such as a sorting delay or a missed dispatch"}
          </p>
          <input
            id="dwell-slider"
            type="range"
            min="-2.0"
            max="8.0"
            step="0.5"
            value={dwellOffset}
            onChange={(e) => setDwellOffset(parseFloat(e.target.value))}
            disabled={noDwellLeft}
            aria-label="Hub inbound dwell offset in hours"
            aria-describedby="dwell-slider-hint"
            className="w-full accent-[var(--risk-elevated)] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed h-1.5 rounded-lg bg-[var(--surface-card)]"
          />
          <div className="flex justify-between text-xs font-mono text-[var(--text-muted)] mt-1">
            <span>-2.0h (Fast-Track Sort)</span>
            <span>0.0h (Baseline)</span>
            <span>+8.0h (Shift Rollover)</span>
          </div>
        </div>

        {/* Slider 3: Transit Speed */}
        <div className="bg-[var(--surface-subtle)] p-3.5 rounded-xl border border-[var(--border-subtle)]">
          <div className="flex items-center justify-between text-xs mb-1">
            <label
              htmlFor="speed-slider"
              className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5"
            >
              <Gauge className="w-3.5 h-3.5 text-[var(--risk-low)] shrink-0" aria-hidden="true" />
              Highway Linehaul Velocity Multiplier
            </label>
            <span className="font-mono font-bold text-[var(--risk-low)]">{speedMult.toFixed(2)}x Speed</span>
          </div>
          <p className="text-xs text-[var(--text-muted)] mb-2.5">
            Faster or slower driving on the remaining legs, such as traffic, weather or road works
          </p>
          <input
            id="speed-slider"
            type="range"
            min="0.5"
            max="1.5"
            step="0.05"
            value={speedMult}
            onChange={(e) => setSpeedMult(parseFloat(e.target.value))}
            aria-label="Highway linehaul speed multiplier"
            className="w-full accent-[var(--risk-low)] cursor-pointer h-1.5 rounded-lg bg-[var(--surface-card)]"
          />
          <div className="flex justify-between text-xs font-mono text-[var(--text-muted)] mt-1">
            <span>0.50x (Corridor Bottleneck)</span>
            <span>1.00x (Nominal)</span>
            <span>1.50x (Green-Wave Linehaul)</span>
          </div>
        </div>
      </div>

      {/* Execute Simulation Action */}
      <button
        type="button"
        onClick={handleApply}
        disabled={isSimulating || !shipmentId || isDefault}
        className="w-full py-2.5 px-4 rounded-xl bg-[var(--accent-primary)] hover:opacity-90 text-[var(--surface-base)] font-semibold text-sm min-h-11 transition-all flex items-center justify-center gap-2 shadow-sm focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
      >
        {isSimulating ? (
          <>
            <div className="w-4 h-4 border-2 border-current border-t-transparent rounded-full animate-spin" />
            <span>Calculating ML Counterfactual Rollout...</span>
          </>
        ) : (
          <>
            <Play className="w-4 h-4 fill-current" aria-hidden="true" />
            <span>{isDefault ? "Move a slider to simulate" : "Simulate disruption"}</span>
          </>
        )}
      </button>

      {/* Before / after comparison; the region stays mounted so the result is announced */}
      <div role="status">
      {simResult && (
        <div className="p-4 bg-[var(--surface-subtle)] border border-[var(--border-default)] rounded-xl space-y-3 animate-fadeIn">
          <div className="flex items-center justify-between text-xs font-semibold text-[var(--text-secondary)] uppercase tracking-wider">
            <span>Scenario impact</span>
            {simResult.simulated_risk_tier && (
              <span className="px-2 py-0.5 rounded-full border border-[var(--border-default)] bg-[var(--surface-card)] normal-case">
                Risk: {simResult.simulated_risk_tier === "NO RISK" ? "On time" : simResult.simulated_risk_tier.charAt(0) + simResult.simulated_risk_tier.slice(1).toLowerCase()}
              </span>
            )}
          </div>

          <div className="grid grid-cols-[auto_1fr_1fr] gap-x-3 gap-y-2 text-sm items-baseline">
            <span />
            <span className="text-xs uppercase text-[var(--text-muted)] font-semibold">Baseline</span>
            <span className="text-xs uppercase text-[var(--text-muted)] font-semibold">Scenario</span>

            <span className="text-xs text-[var(--text-muted)]">Delay (P50)</span>
            <span className={`font-mono ${formatDelayHours(simResult.baseline_p50_delay_hours).colorClass}`}>
              {formatDelayHours(simResult.baseline_p50_delay_hours).formatted}
            </span>
            <span className={`font-mono font-bold ${formatDelayHours(simResult.simulated_p50_delay_hours).colorClass}`}>
              {formatDelayHours(simResult.simulated_p50_delay_hours).formatted}
            </span>

            <span className="text-xs text-[var(--text-muted)]">Late risk</span>
            <span className="font-mono text-[var(--text-secondary)]">{pct(simResult.baseline_sla_breach_probability)}</span>
            <span className="font-mono font-bold text-[var(--text-primary)]">{pct(simResult.simulated_sla_breach_probability)}</span>

            <span className="text-xs text-[var(--text-muted)]">Arrival (P50)</span>
            <span className="font-mono text-xs text-[var(--text-secondary)]">{formatFeedTime(simResult.baseline_p50_eta_ts)}</span>
            <span className="font-mono text-xs font-bold text-[var(--text-primary)]">{formatFeedTime(simResult.simulated_p50_eta_ts)}</span>
          </div>

          <div className="flex flex-wrap gap-2 pt-2 border-t border-[var(--border-subtle)] text-xs font-mono">
            <span className={`px-2 py-1 rounded bg-[var(--surface-card)] border border-[var(--border-subtle)] font-bold ${formatDelayHours(simResult.delta_delay_hours).colorClass}`}>
              {formatDelayHours(simResult.delta_delay_hours).formatted} delay
            </span>
            <span
              className={`px-2 py-1 rounded bg-[var(--surface-card)] border border-[var(--border-subtle)] font-bold ${
                simResult.delta_breach_probability > 0.0005
                  ? "text-[var(--risk-critical)]"
                  : simResult.delta_breach_probability < -0.0005
                  ? "text-[var(--risk-low)]"
                  : "text-[var(--text-muted)]"
              }`}
            >
              {simResult.delta_breach_probability > 0 ? "+" : ""}
              {(simResult.delta_breach_probability * 100).toFixed(1)} pts late risk
            </span>
          </div>
          <p className="text-xs text-[var(--text-muted)]">
            Speed and extra dwell are arithmetic. Hub load and knock-on delay are measured on{" "}
            {simResult.effects.load_doubling.n_stages.toLocaleString()} past hub stops: doubling the load changes a stop by{" "}
            {toMinutes(simResult.effects.load_doubling.hours)} min (95% range {toMinutes(simResult.effects.load_doubling.low)} to{" "}
            {toMinutes(simResult.effects.load_doubling.high)}), and later stages keep almost all of an added delay. These are
            past patterns, not controlled tests.
          </p>
        </div>
      )}
      </div>
    </div>
  );
};