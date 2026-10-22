"use client";

import React, { useState, useMemo } from "react";
import {
  Search,
  Truck,
  Clock,
  ArrowRight,
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  SearchX,
} from "lucide-react";
import {
  formatDelayHours,
  formatShipmentId,
  formatNodeName,
  formatCorridorName,
} from "../lib/formatters";

export interface ShipmentSummary {
  shipment_id: string;
  carrier_id: string;
  route_id: string;
  origin_node: string;
  destination_node: string;
  status: string;
  scheduled_departure_ts: string;
  scheduled_arrival_ts: string;
  total_scheduled_duration_hours: number;
  total_actual_duration_hours: number;
  total_delay_hours: number;
  sla_target_hours: number;
  sla_breached: boolean;
  risk_tier: "NO RISK" | "LOW" | "ELEVATED" | "CRITICAL";
  current_stage_sequence: number;
  total_stages?: number;
}

interface CohortExplorerProps {
  shipments: ShipmentSummary[];
  selectedShipmentId: string | null;
  onSelectShipment: (id: string) => void;
  isLoading: boolean;
}

export const CohortExplorer: React.FC<CohortExplorerProps> = ({
  shipments,
  selectedShipmentId,
  onSelectShipment,
  isLoading,
}) => {
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [riskFilter, setRiskFilter] = useState<string>("ALL");
  const [carrierFilter, setCarrierFilter] = useState<string>("ALL");

  const carriers = useMemo(() => {
    const set = new Set<string>();
    shipments.forEach((s) => {
      if (s.carrier_id) set.add(s.carrier_id);
    });
    return Array.from(set).sort();
  }, [shipments]);

  const filtered = shipments.filter((s) => {
    const q = searchQuery.toLowerCase().trim();
    const matchesSearch =
      !q ||
      s.shipment_id.toLowerCase().includes(q) ||
      s.route_id.toLowerCase().includes(q) ||
      s.carrier_id.toLowerCase().includes(q) ||
      s.origin_node.toLowerCase().includes(q) ||
      s.destination_node.toLowerCase().includes(q);

    const matchesStatus = statusFilter === "ALL" || s.status === statusFilter;
    const matchesRisk = riskFilter === "ALL" || s.risk_tier === riskFilter;
    const matchesCarrier = carrierFilter === "ALL" || s.carrier_id === carrierFilter;
    return matchesSearch && matchesStatus && matchesRisk && matchesCarrier;
  });

  return (
    <aside
      aria-label="Shipment Cohort Explorer"
      className="flex flex-col h-full min-h-0 bg-[var(--surface-card)] border border-[var(--border-default)] rounded-xl overflow-hidden shadow-xl"
    >
      {/* Header */}
      <div className="p-3.5 border-b border-[var(--border-default)] bg-[var(--surface-subtle)] shrink-0">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Truck className="w-4 h-4 text-[var(--text-primary)]" aria-hidden="true" />
            <h2 className="text-xs font-bold tracking-wider uppercase text-[var(--text-primary)]">
              Shipment Cohorts
            </h2>
          </div>
          <span className="px-2 py-0.5 text-[10px] font-mono font-semibold rounded-full bg-[var(--surface-card)] text-[var(--text-primary)] border border-[var(--border-default)]">
            {filtered.length} Active
          </span>
        </div>

        {/* Search */}
        <div className="relative mb-2.5">
          <Search className="absolute left-3 top-2.5 w-3.5 h-3.5 text-[var(--text-muted)]" aria-hidden="true" />
          <input
            type="text"
            placeholder="Search Trip ID, Corridor, Node..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            aria-label="Search shipment cohorts"
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-[var(--surface-base)] border border-[var(--border-default)] rounded-lg text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:outline-none focus:border-[var(--border-focus)] transition-colors"
          />
        </div>

        {/* Filters */}
        <div className="grid grid-cols-3 gap-1.5">
          <div className="relative">
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by operational status"
              className="w-full py-1 px-1.5 text-[11px] font-mono bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md text-[var(--text-secondary)] focus:outline-none focus:border-[var(--border-focus)] cursor-pointer truncate"
            >
              <option value="ALL">All Status</option>
              <option value="IN_TRANSIT">In-Transit</option>
              <option value="COMPLETED">Completed</option>
            </select>
          </div>
          <div className="relative">
            <select
              value={riskFilter}
              onChange={(e) => setRiskFilter(e.target.value)}
              aria-label="Filter by SLA risk tier"
              className="w-full py-1 px-1.5 text-[11px] font-mono bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md text-[var(--text-secondary)] focus:outline-none focus:border-[var(--border-focus)] cursor-pointer truncate"
            >
              <option value="ALL">All Risk</option>
              <option value="NO RISK">No Risk (Early / On Schedule)</option>
              <option value="LOW">Low Risk</option>
              <option value="ELEVATED">Elevated</option>
              <option value="CRITICAL">Critical</option>
            </select>
          </div>
          <div className="relative">
            <select
              value={carrierFilter}
              onChange={(e) => setCarrierFilter(e.target.value)}
              aria-label="Filter by carrier"
              className="w-full py-1 px-1.5 text-[11px] font-mono bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md text-[var(--text-secondary)] focus:outline-none focus:border-[var(--border-focus)] cursor-pointer truncate"
            >
              <option value="ALL">All Carriers</option>
              {carriers.map((c) => (
                <option key={c} value={c}>
                  {c.replace(/_/g, " ")}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Shipment Cards List */}
      <div
        role="feed"
        aria-busy={isLoading}
        className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2"
      >
        {isLoading ? (
          <div className="flex flex-col items-center justify-center h-48 text-[var(--text-muted)] gap-2">
            <div className="w-5 h-5 border-2 border-[var(--text-primary)] border-t-transparent rounded-full animate-spin" />
            <span className="text-xs font-mono">Syncing telemetry cohorts...</span>
          </div>
        ) : filtered.length === 0 ? (
          <div className="text-center py-12 px-4 text-xs text-[var(--text-muted)]">
            <SearchX className="w-8 h-8 mx-auto mb-2 text-[var(--text-muted)]" aria-hidden="true" />
            <p className="font-semibold text-[var(--text-secondary)]">No matching shipments</p>
            <p className="text-[11px] mt-1">Try resetting the status or risk tier filters.</p>
          </div>
        ) : (
          filtered.map((s) => {
            const isSelected = s.shipment_id === selectedShipmentId;
            const isCritical = s.risk_tier === "CRITICAL";
            const isElevated = s.risk_tier === "ELEVATED";
            const isNoRisk = s.risk_tier === "NO RISK";
            const delayFmt = formatDelayHours(s.total_delay_hours);

            return (
              <button
                type="button"
                key={s.shipment_id}
                onClick={() => onSelectShipment(s.shipment_id)}
                aria-pressed={isSelected}
                aria-label={`Shipment ${s.shipment_id}, corridor ${s.route_id}, carrier ${s.carrier_id}, risk ${s.risk_tier}, delay ${s.total_delay_hours} hours`}
                className={`w-full text-left p-3 rounded-lg border transition-all cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] ${
                  isSelected
                    ? "bg-[var(--surface-subtle)] border-[var(--border-focus)] shadow-md ring-1 ring-[var(--border-focus)]"
                    : "bg-[var(--surface-base)] border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] hover:border-[var(--border-default)]"
                }`}
              >
                {/* Top Row: Trip ID & Risk Badge */}
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-xs font-mono font-bold text-[var(--text-primary)] truncate max-w-[170px]" title={s.shipment_id}>
                    {formatShipmentId(s.shipment_id)}
                  </span>
                  <span
                    className={`px-2 py-0.5 text-[9px] font-mono font-bold rounded-full uppercase tracking-wider flex items-center gap-1 border ${
                      isCritical
                        ? "bg-[var(--risk-critical-bg)] text-[var(--risk-critical)] border-[var(--risk-critical-border)]"
                        : isElevated
                        ? "bg-[var(--risk-elevated-bg)] text-[var(--risk-elevated)] border-[var(--risk-elevated-border)]"
                        : isNoRisk
                        ? "bg-[var(--risk-none-bg)] text-[var(--risk-none)] border-[var(--risk-none-border)]"
                        : "bg-[var(--risk-low-bg)] text-[var(--risk-low)] border-[var(--risk-low-border)]"
                    }`}
                  >
                    {isCritical ? (
                      <AlertTriangle className="w-2.5 h-2.5 text-[var(--risk-critical)]" aria-hidden="true" />
                    ) : isElevated ? (
                      <ShieldAlert className="w-2.5 h-2.5 text-[var(--risk-elevated)]" aria-hidden="true" />
                    ) : (
                      <CheckCircle2 className={`w-2.5 h-2.5 ${isNoRisk ? "text-[var(--risk-none)]" : "text-[var(--risk-low)]"}`} aria-hidden="true" />
                    )}
                    {s.risk_tier}
                  </span>
                </div>

                {/* Corridor & Carrier */}
                <div className="text-[11px] text-[var(--text-secondary)] font-mono mb-2 flex items-center justify-between">
                  <span className="text-[var(--text-primary)] font-semibold">{s.carrier_id}</span>
                  <span className="text-[var(--text-muted)] truncate max-w-[140px]" title={s.route_id}>
                    {s.route_id}
                  </span>
                </div>

                {/* Full Two-Row From / To Route Block */}
                <div className="text-[10px] text-[var(--text-muted)] font-mono mb-2 space-y-0.5">
                  <div className="flex items-start gap-1">
                    <span className="text-[var(--text-muted)] shrink-0">From:</span>
                    <span className="text-[var(--text-primary)] font-medium break-words leading-tight" title={s.origin_node}>
                      {formatNodeName(s.origin_node)}
                    </span>
                  </div>
                  <div className="flex items-start gap-1">
                    <span className="text-[var(--text-muted)] shrink-0">To:</span>
                    <span className="text-[var(--text-primary)] font-medium break-words leading-tight" title={s.destination_node}>
                      {formatNodeName(s.destination_node)}
                    </span>
                  </div>
                </div>

                {/* Footer: Scheduled vs Delay */}
                <div className="flex items-center justify-between text-[11px] pt-1.5 border-t border-[var(--border-subtle)]">
                  <div className="flex items-center gap-1 text-[var(--text-muted)]">
                    <Clock className="w-3 h-3 text-[var(--text-muted)]" aria-hidden="true" />
                    <span>Sched: {s.total_scheduled_duration_hours.toFixed(1)}h</span>
                  </div>
                  <div className={`font-mono font-medium text-[11px] ${delayFmt.colorClass}`}>
                    {delayFmt.statusText}
                  </div>
                </div>
              </button>
            );
          })
        )}
      </div>
    </aside>
  );
};