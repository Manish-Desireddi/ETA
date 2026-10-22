"use client";

import React, { useState, useEffect } from "react";
import { Sliders, RotateCcw, Warehouse, Clock, Gauge, Play } from "lucide-react";
import { formatDelayHours, formatShipmentId } from "../lib/formatters";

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
}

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
}

export const WhatIfSimulator: React.FC<WhatIfSimulatorProps> = ({
  shipmentId,
  onSimulate,
  onReset,
  isSimulating,
  inspectionHorizon = 3,
  selectedStageSeq = 3,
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
            <span className="text-[10px] font-mono text-[var(--text-muted)]">
              Horizon s={inspectionHorizon} &bull; Perturbation Cascade
            </span>
          </div>
        </div>
        <button
          type="button"
          onClick={handleReset}
          disabled={isSimulating}
          className="flex items-center gap-1.5 text-[11px] font-mono text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors px-2.5 py-1 rounded-md bg-[var(--surface-subtle)] border border-[var(--border-default)] hover:border-[var(--border-focus)] focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] disabled:opacity-50"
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
          <p className="text-[10px] text-[var(--text-muted)] mb-2.5">
            Simulates yard queue backlog, dock door turnaround hold, or cross-dock transfer congestion
          </p>
          <input
            id="congestion-slider"
            type="range"
            min="0.5"
            max="3.0"
            step="0.1"
            value={congestionMult}
            onChange={(e) => setCongestionMult(parseFloat(e.target.value))}
            aria-label="Downstream sort hub arrival density multiplier"
            className="w-full accent-[var(--accent-primary)] cursor-pointer h-1.5 rounded-lg bg-[var(--surface-card)]"
          />
          <div className="flex justify-between text-[9px] font-mono text-[var(--text-muted)] mt-1">
            <span>0.5x (Fluid Yard)</span>
            <span>1.0x (Normal)</span>
            <span>3.0x (Severe Gate Backlog)</span>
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
              Hub Inbound Processing &amp; Cutoff Dwell Offset
            </label>
            <span className="font-mono font-bold text-[var(--risk-elevated)]">
              {dwellOffset > 0 ? `+${dwellOffset.toFixed(1)}h` : `${dwellOffset.toFixed(1)}h`}
            </span>
          </div>
          <p className="text-[10px] text-[var(--text-muted)] mb-2.5">
            Simulates secondary security screening, conveyor sorter jam, or dispatch shift cutoff delay
          </p>
          <input
            id="dwell-slider"
            type="range"
            min="-2.0"
            max="8.0"
            step="0.5"
            value={dwellOffset}
            onChange={(e) => setDwellOffset(parseFloat(e.target.value))}
            aria-label="Hub inbound dwell offset in hours"
            className="w-full accent-[var(--risk-elevated)] cursor-pointer h-1.5 rounded-lg bg-[var(--surface-card)]"
          />
          <div className="flex justify-between text-[9px] font-mono text-[var(--text-muted)] mt-1">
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
          <p className="text-[10px] text-[var(--text-muted)] mb-2.5">
            Simulates corridor speedup to recover transit window vs. monsoon / highway bottleneck slowdown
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
          <div className="flex justify-between text-[9px] font-mono text-[var(--text-muted)] mt-1">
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
        disabled={isSimulating || !shipmentId}
        className="w-full py-2.5 px-4 rounded-xl bg-[var(--accent-primary)] hover:opacity-90 text-[var(--surface-base)] font-semibold text-xs transition-all flex items-center justify-center gap-2 shadow-sm focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
      >
        {isSimulating ? (
          <>
            <div className="w-4 h-4 border-2 border-current border-t-transparent rounded-full animate-spin" />
            <span>Calculating ML Counterfactual Rollout...</span>
          </>
        ) : (
          <>
            <Play className="w-4 h-4 fill-current" aria-hidden="true" />
            <span>Simulate Disruption Propagation</span>
          </>
        )}
      </button>

      {/* Live Counterfactual Diff Card */}
      {simResult && (
        <div className="p-3.5 bg-[var(--surface-subtle)] border border-[var(--border-default)] rounded-xl space-y-2.5 animate-fadeIn">
          <div className="flex items-center justify-between text-[11px] font-semibold text-[var(--text-secondary)] uppercase tracking-wider">
            <span>Counterfactual Impact Delta</span>
            <div className="flex items-center gap-1.5">
              {simResult.simulated_risk_tier && (
                <span
                  className={`px-1.5 py-0.5 text-[9px] font-mono font-bold rounded-full uppercase tracking-wider border ${
                    simResult.simulated_risk_tier === "CRITICAL"
                      ? "bg-[var(--risk-critical-bg)] text-[var(--risk-critical)] border-[var(--risk-critical-border)]"
                      : simResult.simulated_risk_tier === "ELEVATED"
                      ? "bg-[var(--risk-elevated-bg)] text-[var(--risk-elevated)] border-[var(--risk-elevated-border)]"
                      : simResult.simulated_risk_tier === "NO RISK"
                      ? "bg-[var(--risk-none-bg)] text-[var(--risk-none)] border-[var(--risk-none-border)]"
                      : "bg-[var(--risk-low-bg)] text-[var(--risk-low)] border-[var(--risk-low-border)]"
                  }`}
                >
                  {simResult.simulated_risk_tier}
                </span>
              )}
              <span className="font-mono text-[10px] text-[var(--text-primary)]">{formatShipmentId(simResult.shipment_id)}</span>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs font-mono">
            <div className="bg-[var(--surface-card)] p-2.5 rounded-lg border border-[var(--border-subtle)]">
              <span className="text-[10px] text-[var(--text-muted)] block uppercase font-medium">Delta Delay</span>
              <span className={`text-sm font-bold block my-0.5 ${formatDelayHours(simResult.delta_delay_hours).colorClass}`}>
                {formatDelayHours(simResult.delta_delay_hours).formatted}
              </span>
              <span className="text-[10px] text-[var(--text-muted)] block">
                Total P50: {formatDelayHours(simResult.simulated_p50_delay_hours).formatted}
              </span>
            </div>

            <div className="bg-[var(--surface-card)] p-2.5 rounded-lg border border-[var(--border-subtle)]">
              <span className="text-[10px] text-[var(--text-muted)] block uppercase font-medium">Delta Breach Prob</span>
              <span
                className={`text-sm font-bold block my-0.5 ${
                  simResult.delta_breach_probability > 0 ? "text-[var(--risk-critical)]" : "text-[var(--risk-low)]"
                }`}
              >
                {simResult.delta_breach_probability > 0
                  ? `+${(simResult.delta_breach_probability * 100).toFixed(1)}%`
                  : `${(simResult.delta_breach_probability * 100).toFixed(1)}%`}
              </span>
              <span className="text-[10px] text-[var(--text-muted)] block">
                Calibrated: {(simResult.simulated_sla_breach_probability * 100).toFixed(1)}%
              </span>
            </div>
          </div>

          <div className="text-[10px] font-mono text-[var(--text-muted)] bg-[var(--surface-card)] p-2 rounded border border-[var(--border-subtle)]">
            <span className="text-[var(--text-secondary)]">Simulated P50 Arrival: </span>
            <span className="text-[var(--text-primary)] font-semibold">{new Date(simResult.simulated_p50_eta_ts).toLocaleString()}</span>
          </div>
        </div>
      )}
    </div>
  );
};