"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Bell, Check } from "lucide-react";
import type { ShipmentSummary } from "./CohortExplorer";
import { formatFeedTime, formatRoute, formatShipmentId } from "../lib/formatters";

const SEEN_KEY = "cascade-eta-seen-alerts";

interface TripAlert {
  /** Changes when the trip gets a new reason, so a dismissed trip can alert again. */
  key: string;
  shipment: ShipmentSummary;
  reasons: string[];
}

function toAlert(s: ShipmentSummary): TripAlert | null {
  if (s.status !== "IN_TRANSIT") return null;
  const late = s.risk_tier === "CRITICAL";
  const stalled = Boolean(s.stalled_hours);
  if (!late && !stalled) return null;
  const reasons = [];
  if (late) reasons.push(`${Math.round((s.sla_breach_probability ?? 0) * 100)}% chance of arriving late`);
  if (stalled) reasons.push(`Current stage is ${s.stalled_hours!.toFixed(1)}h past its expected range`);
  return { key: `${s.shipment_id}:${late ? "late" : ""}:${stalled ? "stalled" : ""}`, shipment: s, reasons };
}

interface AlertsMenuProps {
  shipments: ShipmentSummary[];
  onSelectShipment: (id: string) => void;
}

export const AlertsMenu: React.FC<AlertsMenuProps> = ({ shipments, onSelectShipment }) => {
  const panelRef = useRef<HTMLDivElement>(null);
  const [seen, setSeen] = useState<Set<string>>(new Set());

  useEffect(() => {
    try {
      setSeen(new Set(JSON.parse(localStorage.getItem(SEEN_KEY) ?? "[]")));
    } catch {
      // Unreadable storage only means every alert counts as new.
    }
  }, []);

  const alerts = useMemo(
    () =>
      shipments
        .map(toAlert)
        .filter((a): a is TripAlert => a !== null)
        .sort((a, b) => (b.shipment.sla_breach_probability ?? 0) - (a.shipment.sla_breach_probability ?? 0)),
    [shipments]
  );
  const unseen = alerts.filter((a) => !seen.has(a.key));

  const markSeen = (keys: string[]) => {
    // Only current alerts are kept, so the stored list cannot grow without limit.
    const next = alerts.map((a) => a.key).filter((k) => seen.has(k) || keys.includes(k));
    setSeen(new Set(next));
    try {
      localStorage.setItem(SEEN_KEY, JSON.stringify(next));
    } catch {
      // Private browsing: the state lasts until the page closes.
    }
  };

  return (
    <>
      <button
        type="button"
        popoverTarget="alerts-panel"
        aria-label={`Alerts, ${unseen.length} new`}
        className="relative p-1.5 rounded-lg border border-[var(--border-default)] bg-[var(--surface-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
      >
        <Bell className="w-4 h-4" aria-hidden="true" />
        {unseen.length > 0 && (
          <span
            aria-hidden="true"
            className="absolute -top-1.5 -right-1.5 min-w-4 h-4 px-1 rounded-full bg-[var(--risk-critical)] text-[var(--surface-base)] text-[10px] leading-4 font-bold text-center"
          >
            {unseen.length}
          </span>
        )}
      </button>

      <div
        ref={panelRef}
        id="alerts-panel"
        popover="auto"
        role="dialog"
        aria-label="Trips that need attention"
        className="fixed inset-auto top-14 right-4 m-0 w-[min(24rem,calc(100vw-2rem))] max-h-[70dvh] overflow-y-auto rounded-xl border border-[var(--border-default)] bg-[var(--surface-card)] text-[var(--text-primary)] shadow-xl font-sans whitespace-normal"
      >
        <div className="sticky top-0 flex items-center justify-between gap-2 px-4 py-3 border-b border-[var(--border-default)] bg-[var(--surface-card)]">
          <h2 className="text-sm font-bold">Needs attention ({alerts.length})</h2>
          <button
            type="button"
            onClick={() => markSeen(alerts.map((a) => a.key))}
            disabled={unseen.length === 0}
            className="min-h-8 px-2 rounded-md text-xs font-semibold flex items-center gap-1.5 border border-[var(--border-default)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-50 cursor-pointer disabled:cursor-not-allowed"
          >
            <Check className="w-3.5 h-3.5" aria-hidden="true" />
            Mark all seen
          </button>
        </div>
        {alerts.length === 0 ? (
          <p className="px-4 py-6 text-xs text-[var(--text-muted)]">
            No truck on the road is likely to be late or stuck.
          </p>
        ) : (
          <ul>
            {alerts.map(({ key, shipment, reasons }) => (
              <li key={key} className="border-b border-[var(--border-subtle)] last:border-b-0">
                <button
                  type="button"
                  onClick={() => {
                    markSeen([key]);
                    panelRef.current?.hidePopover();
                    onSelectShipment(shipment.shipment_id);
                  }}
                  className="w-full text-left px-4 py-3 text-xs hover:bg-[var(--surface-hover)] cursor-pointer"
                >
                  <span className="flex items-center justify-between gap-2 font-mono font-bold">
                    {formatShipmentId(shipment.shipment_id)}
                    {!seen.has(key) && <span className="text-[var(--risk-critical)] font-sans">New</span>}
                  </span>
                  <span className="block font-semibold text-sm my-0.5">
                    {formatRoute(shipment.origin_name, shipment.destination_name)}
                  </span>
                  {reasons.map((reason) => (
                    <span key={reason} className="block text-[var(--text-secondary)]">
                      {reason}
                    </span>
                  ))}
                  {shipment.p50_eta_ts && (
                    <span className="block text-[var(--text-muted)]">Expected {formatFeedTime(shipment.p50_eta_ts)}</span>
                  )}
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </>
  );
};
