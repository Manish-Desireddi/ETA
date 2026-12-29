"use client";

import React, { useState, useMemo } from "react";
import {
  Search,
  Truck,
  Clock,
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  SearchX,
  Download,
} from "lucide-react";
import {
  formatDelayHours,
  formatDuration,
  formatRiskTier,
  formatShipmentId,
  formatHubTitle,
  formatRoute,
  formatCarrier,
} from "../lib/formatters";
import { downloadCohortCsv } from "../lib/export";

export interface ShipmentSummary {
  shipment_id: string;
  carrier_id: string;
  route_id: string;
  origin_node: string;
  destination_node: string;
  origin_name: string;
  destination_name: string;
  status: string;
  scheduled_departure_ts: string;
  scheduled_arrival_ts: string;
  total_scheduled_duration_hours: number;
  total_actual_duration_hours: number | null;
  total_delay_hours: number;
  sla_target_hours: number;
  sla_breached: boolean | null;
  risk_tier: "NO RISK" | "LOW" | "ELEVATED" | "CRITICAL";
  current_stage_sequence: number;
  total_stages?: number;
  sla_breach_probability?: number | null;
  p50_eta_ts?: string | null;
  last_hub_node?: string | null;
  stalled_hours?: number | null;
}

interface CohortExplorerProps {
  shipments: ShipmentSummary[];
  selectedShipmentId: string | null;
  onSelectShipment: (id: string) => void;
  isLoading: boolean;
}

const RISK_RANK: Record<string, number> = { CRITICAL: 0, ELEVATED: 1, LOW: 2, "NO RISK": 3 };

const TIER_STYLE: Record<string, { color: string; bg: string; border: string }> = {
  CRITICAL: { color: "var(--risk-critical)", bg: "var(--risk-critical-bg)", border: "var(--risk-critical-border)" },
  ELEVATED: { color: "var(--risk-elevated)", bg: "var(--risk-elevated-bg)", border: "var(--risk-elevated-border)" },
  LOW: { color: "var(--risk-low)", bg: "var(--risk-low-bg)", border: "var(--risk-low-border)" },
  "NO RISK": { color: "var(--risk-none)", bg: "var(--risk-none-bg)", border: "var(--risk-none-border)" },
};

export const CohortExplorer: React.FC<CohortExplorerProps> = ({
  shipments,
  selectedShipmentId,
  onSelectShipment,
  isLoading,
}) => {
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<string>("IN_TRANSIT");
  const [riskFilter, setRiskFilter] = useState<string>("ALL");
  const [carrierFilter, setCarrierFilter] = useState<string>("ALL");
  const [sortKey, setSortKey] = useState<"RISK" | "DELAY" | "ETA">("RISK");

  const carriers = useMemo(() => {
    const set = new Set<string>();
    shipments.forEach((s) => {
      if (s.carrier_id) set.add(s.carrier_id);
    });
    return Array.from(set).sort();
  }, [shipments]);

  // Counts ignore the risk filter itself so the chips stay stable while selecting a tier.
  const matchesNonRisk = (s: ShipmentSummary) => {
    const q = searchQuery.toLowerCase().trim();
    const matchesSearch =
      !q ||
      s.shipment_id.toLowerCase().includes(q) ||
      s.route_id.toLowerCase().includes(q) ||
      s.carrier_id.toLowerCase().includes(q) ||
      s.origin_node.toLowerCase().includes(q) ||
      s.destination_node.toLowerCase().includes(q) ||
      formatHubTitle(s.origin_name).toLowerCase().includes(q) ||
      formatHubTitle(s.destination_name).toLowerCase().includes(q);
    return (
      matchesSearch &&
      (statusFilter === "ALL" || s.status === statusFilter) &&
      (carrierFilter === "ALL" || s.carrier_id === carrierFilter)
    );
  };

  const tierCounts = useMemo(() => {
    const counts: Record<string, number> = { CRITICAL: 0, ELEVATED: 0, LOW: 0, "NO RISK": 0 };
    shipments.filter(matchesNonRisk).forEach((s) => {
      counts[s.risk_tier] = (counts[s.risk_tier] ?? 0) + 1;
    });
    return counts;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shipments, searchQuery, statusFilter, carrierFilter]);

  const filtered = useMemo(() => {
    const rows = shipments.filter((s) => matchesNonRisk(s) && (riskFilter === "ALL" || s.risk_tier === riskFilter));
    const cmp: Record<string, (a: ShipmentSummary, b: ShipmentSummary) => number> = {
      RISK: (x, y) => RISK_RANK[x.risk_tier] - RISK_RANK[y.risk_tier] || y.total_delay_hours - x.total_delay_hours,
      DELAY: (x, y) => y.total_delay_hours - x.total_delay_hours,
      ETA: (x, y) => x.scheduled_arrival_ts.localeCompare(y.scheduled_arrival_ts),
    };
    return rows.sort(cmp[sortKey]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shipments, searchQuery, statusFilter, carrierFilter, riskFilter, sortKey]);

  return (
    <aside
      aria-label="Trip list"
      className="flex flex-col h-full min-h-0 bg-[var(--surface-card)] border border-[var(--border-default)] rounded-xl overflow-hidden shadow-xl"
    >
      {/* Header */}
      <div className="p-3.5 border-b border-[var(--border-default)] bg-[var(--surface-subtle)] shrink-0">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Truck className="w-4 h-4 text-[var(--text-primary)]" aria-hidden="true" />
            <h2 className="text-xs font-bold tracking-wider uppercase text-[var(--text-primary)]">
              Trips
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <span
              role="status"
              className="px-2 py-0.5 text-xs font-mono font-semibold rounded-full bg-[var(--surface-card)] text-[var(--text-primary)] border border-[var(--border-default)]"
            >
              {filtered.length} listed
            </span>
            <button
              type="button"
              onClick={() => downloadCohortCsv(filtered)}
              disabled={filtered.length === 0}
              aria-label={`Export ${filtered.length} listed trips as CSV`}
              title="Export the listed trips as CSV"
              className="min-h-8 px-2 rounded-md text-xs font-semibold flex items-center gap-1.5 border border-[var(--border-default)] bg-[var(--surface-base)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-50 cursor-pointer disabled:cursor-not-allowed"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              CSV
            </button>
          </div>
        </div>

        {/* Search */}
        <div className="relative mb-2.5">
          <Search className="absolute left-3 top-2.5 w-3.5 h-3.5 text-[var(--text-muted)]" aria-hidden="true" />
          <input
            type="text"
            placeholder="Search trip ID or hub"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            aria-label="Search trips"
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-[var(--surface-base)] border border-[var(--border-default)] rounded-lg text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:outline-none focus:border-[var(--border-focus)] transition-colors"
          />
        </div>

        {/* Risk tier chips: counts double as a fleet summary */}
        <div className="flex flex-wrap gap-1.5 mb-2.5" role="group" aria-label="Filter by late-arrival risk">
          <button
            type="button"
            onClick={() => setRiskFilter("ALL")}
            aria-pressed={riskFilter === "ALL"}
            className={`min-h-8 px-2.5 rounded-full text-xs font-semibold border transition-colors ${
              riskFilter === "ALL"
                ? "bg-[var(--text-primary)] text-[var(--surface-base)] border-[var(--text-primary)]"
                : "bg-[var(--surface-base)] text-[var(--text-secondary)] border-[var(--border-default)] hover:bg-[var(--surface-hover)]"
            }`}
          >
            All
          </button>
          {Object.keys(TIER_STYLE).map((tier) => {
            const t = TIER_STYLE[tier];
            const active = riskFilter === tier;
            return (
              <button
                type="button"
                key={tier}
                onClick={() => setRiskFilter(active ? "ALL" : tier)}
                aria-pressed={active}
                style={active ? { background: t.bg, borderColor: t.color, color: t.color } : undefined}
                className="min-h-8 px-2.5 rounded-full text-xs font-semibold border border-[var(--border-default)] bg-[var(--surface-base)] text-[var(--text-secondary)] hover:bg-[var(--surface-hover)] transition-colors flex items-center gap-1.5"
              >
                <span className="w-2 h-2 rounded-full" style={{ background: t.color }} aria-hidden="true" />
                {formatRiskTier(tier)}
                <span className="font-mono">{tierCounts[tier] ?? 0}</span>
              </button>
            );
          })}
        </div>

        {/* Filters */}
        <div className="grid grid-cols-3 gap-1.5">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter by status"
            className="min-w-0 w-full min-h-8 py-1 px-1.5 text-xs bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md text-[var(--text-secondary)] focus:outline-none focus-visible:border-[var(--border-focus)] cursor-pointer"
          >
            <option value="ALL">Any status</option>
            <option value="IN_TRANSIT">In transit</option>
            <option value="COMPLETED">Completed</option>
          </select>
          <select
            value={carrierFilter}
            onChange={(e) => setCarrierFilter(e.target.value)}
            aria-label="Filter by vehicle type"
            className="min-w-0 w-full min-h-8 py-1 px-1.5 text-xs bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md text-[var(--text-secondary)] focus:outline-none focus-visible:border-[var(--border-focus)] cursor-pointer"
          >
            <option value="ALL">Any vehicle</option>
            {carriers.map((c) => (
              <option key={c} value={c}>
                {formatCarrier(c)}
              </option>
            ))}
          </select>
          <select
            value={sortKey}
            onChange={(e) => setSortKey(e.target.value as "RISK" | "DELAY" | "ETA")}
            aria-label="Sort shipments"
            className="min-w-0 w-full min-h-8 py-1 px-1.5 text-xs bg-[var(--surface-base)] border border-[var(--border-default)] rounded-md text-[var(--text-secondary)] focus:outline-none focus-visible:border-[var(--border-focus)] cursor-pointer"
          >
            <option value="RISK">Sort: Risk</option>
            <option value="DELAY">Sort: Delay</option>
            <option value="ETA">Sort: ETA</option>
          </select>
        </div>
      </div>

      {/* Shipment Cards List */}
      <div
        role="region"
        aria-label="Shipments"
        aria-busy={isLoading}
        className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2"
      >
        {isLoading ? (
          <div className="flex flex-col items-center justify-center h-48 text-[var(--text-muted)] gap-2">
            <div className="w-5 h-5 border-2 border-[var(--text-primary)] border-t-transparent rounded-full animate-spin" />
            <span className="text-xs font-mono">Loading trips...</span>
          </div>
        ) : filtered.length === 0 ? (
          <div className="text-center py-12 px-4 text-xs text-[var(--text-muted)]">
            <SearchX className="w-8 h-8 mx-auto mb-2 text-[var(--text-muted)]" aria-hidden="true" />
            <p className="font-semibold text-[var(--text-secondary)]">No matching trips</p>
            <p className="text-xs mt-1">Try resetting the status or risk tier filters.</p>
          </div>
        ) : (
          filtered.map((s) => {
            const isSelected = s.shipment_id === selectedShipmentId;
            const isCritical = s.risk_tier === "CRITICAL";
            const isElevated = s.risk_tier === "ELEVATED";
            const delayFmt = formatDelayHours(s.total_delay_hours);

            const tier = TIER_STYLE[s.risk_tier] ?? TIER_STYLE.LOW;

            return (
              <button
                type="button"
                key={s.shipment_id}
                onClick={() => onSelectShipment(s.shipment_id)}
                aria-pressed={isSelected}
                aria-label={`Shipment ${s.shipment_id}, ${formatRoute(s.origin_name, s.destination_name)}, vehicle ${s.carrier_id}, ${s.status === "COMPLETED" ? "" : "late risk "}${formatRiskTier(s.risk_tier, s.status).toLowerCase()}, ${delayFmt.statusText}`}
                style={{ borderLeftColor: tier.color }}
                className={`w-full text-left py-3 pl-3.5 pr-3 rounded-lg border border-l-[5px] transition-all cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] ${
                  isSelected
                    ? "bg-[var(--surface-subtle)] border-[var(--border-focus)] shadow-md ring-1 ring-[var(--border-focus)]"
                    : "bg-[var(--surface-base)] border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] hover:border-[var(--border-default)]"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <span className="text-xs font-mono font-bold text-[var(--text-primary)]" title={s.shipment_id}>
                    {formatShipmentId(s.shipment_id)}
                  </span>
                  <span
                    className="px-2 py-0.5 text-xs font-semibold rounded-full flex items-center gap-1 border shrink-0"
                    style={{ background: tier.bg, color: tier.color, borderColor: tier.border }}
                  >
                    {isCritical ? (
                      <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                    ) : isElevated ? (
                      <ShieldAlert className="w-3 h-3" aria-hidden="true" />
                    ) : (
                      <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                    )}
                    {formatRiskTier(s.risk_tier, s.status)}
                  </span>
                </div>

                <div
                  className="text-sm font-semibold text-[var(--text-primary)] leading-tight flex items-center gap-1.5 mb-1"
                  title={`${formatHubTitle(s.origin_name)} → ${formatHubTitle(s.destination_name)}`}
                >
                  <span className="truncate">{formatRoute(s.origin_name, s.destination_name)}</span>
                </div>
                <div className="text-xs text-[var(--text-muted)] mb-2" title={s.route_id}>
                  {formatCarrier(s.carrier_id)} ·{" "}
                  {s.status === "COMPLETED" ? "Arrived" : `Stage ${s.current_stage_sequence} of ${s.total_stages ?? "?"} done`}
                </div>

                <div className="flex items-center justify-between text-xs pt-1.5 border-t border-[var(--border-subtle)]">
                  <div className="flex items-center gap-1 text-[var(--text-muted)]">
                    <Clock className="w-3 h-3" aria-hidden="true" />
                    <span title="A trip counts as late once its delay passes this limit">
                      Late past +{formatDuration(s.sla_target_hours - s.total_scheduled_duration_hours)}
                    </span>
                  </div>
                  <div className={`font-mono font-semibold text-xs ${delayFmt.colorClass}`}>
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