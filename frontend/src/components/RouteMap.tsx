"use client";

import React, { useEffect, useMemo, useState } from "react";
import type { ShipmentSummary } from "./CohortExplorer";
import type { StageCascadeData } from "./CascadeTimelineDAG";
import { apiFetch } from "../lib/api";
import { formatHubCity, formatHubTitle, formatRoute, formatShipmentId } from "../lib/formatters";

interface Hub {
  node_id: string;
  name: string;
  latitude: number;
  longitude: number;
}

interface RouteMapProps {
  cascade: StageCascadeData | null;
  shipments: ShipmentSummary[];
  selectedShipmentId: string | null;
  selectedStageSeq: number;
  onSelectShipment: (id: string) => void;
}

const WIDTH = 480;
const HEIGHT = 340;
const PADDING = 44;
const KM_PER_DEGREE = 111.2;
/** Keeps a local round trip from being drawn as if it crossed a country. */
const MIN_SPAN_KM = 40;

const TIERS: { tier: string; label: string; color: string }[] = [
  { tier: "CRITICAL", label: "Critical", color: "var(--risk-critical)" },
  { tier: "ELEVATED", label: "Elevated", color: "var(--risk-elevated)" },
  { tier: "LOW", label: "Low", color: "var(--risk-low)" },
  { tier: "NO RISK", label: "On time", color: "var(--text-secondary)" },
];
const tierRank = (tier: string) => TIERS.findIndex((t) => t.tier === tier);

type Point = [number, number];

/** Equirectangular around the middle latitude: true enough at the scale of one country. */
function fitProjection(hubs: Hub[]) {
  const lats = hubs.map((h) => h.latitude);
  const lons = hubs.map((h) => h.longitude);
  const midLat = (Math.min(...lats) + Math.max(...lats)) / 2;
  const midLon = (Math.min(...lons) + Math.max(...lons)) / 2;
  const kmPerLon = KM_PER_DEGREE * Math.cos((midLat * Math.PI) / 180);
  const heightKm = Math.max(MIN_SPAN_KM, (Math.max(...lats) - Math.min(...lats)) * KM_PER_DEGREE);
  const widthKm = Math.max(MIN_SPAN_KM, (Math.max(...lons) - Math.min(...lons)) * kmPerLon);
  const pxPerKm = Math.min((WIDTH - 2 * PADDING) / widthKm, (HEIGHT - 2 * PADDING) / heightKm);
  return {
    pxPerKm,
    project: (h: Hub): Point => [
      WIDTH / 2 + (h.longitude - midLon) * kmPerLon * pxPerKm,
      HEIGHT / 2 - (h.latitude - midLat) * KM_PER_DEGREE * pxPerKm,
    ],
  };
}

/** Bends every leg to its left, so an outbound leg and its return do not cover each other. */
function legPath([x1, y1]: Point, [x2, y2]: Point): string {
  const bend = 0.14;
  return `M${x1},${y1} Q${(x1 + x2) / 2 + (y2 - y1) * bend},${(y1 + y2) / 2 - (x2 - x1) * bend} ${x2},${y2}`;
}

function scaleBarKm(pxPerKm: number): number {
  const target = 90 / pxPerKm;
  const base = 10 ** Math.floor(Math.log10(target));
  return [5, 2, 1].map((m) => m * base).find((km) => km <= target) ?? base;
}

const inView = ([x, y]: Point) => x >= 0 && x <= WIDTH && y >= 0 && y <= HEIGHT;

export const RouteMap: React.FC<RouteMapProps> = ({
  cascade,
  shipments,
  selectedShipmentId,
  selectedStageSeq,
  onSelectShipment,
}) => {
  const [hubs, setHubs] = useState<Map<string, Hub> | null>(null);
  const [failed, setFailed] = useState(false);
  const [view, setView] = useState<"TRIP" | "FLEET">("TRIP");

  useEffect(() => {
    let active = true;
    apiFetch<Hub[]>("/api/hubs")
      .then((rows) => active && (setHubs(new Map(rows.map((h) => [h.node_id, h]))), setFailed(false)))
      .catch(() => active && setFailed(true));
    return () => {
      active = false;
    };
    // A trip that loads after a failed attempt means the service is back.
  }, [cascade === null]);

  const trip = useMemo(() => {
    if (!hubs || !cascade) return null;
    const stops = new Map<string, string>();
    cascade.stages.forEach((s) => stops.set(s.from_node, s.from_name).set(s.to_node, s.to_name));
    const placed = [...stops.keys()].flatMap((node) => hubs.get(node) ?? []);
    const missing = [...stops].filter(([node]) => !hubs.has(node)).map(([, name]) => formatHubCity(name));
    return { placed, missing };
  }, [hubs, cascade]);

  const trucks = useMemo(() => {
    if (!hubs) return { groups: [] as { hub: Hub; trips: ShipmentSummary[] }[], missing: 0 };
    const live = shipments.filter((s) => s.status === "IN_TRANSIT");
    const groups = new Map<string, { hub: Hub; trips: ShipmentSummary[] }>();
    let missing = 0;
    live.forEach((s) => {
      const hub = s.last_hub_node ? hubs.get(s.last_hub_node) : undefined;
      if (!hub) return void missing++;
      const group = groups.get(hub.node_id) ?? { hub, trips: [] };
      group.trips.push(s);
      groups.set(hub.node_id, group);
    });
    groups.forEach((g) => g.trips.sort((a, b) => tierRank(a.risk_tier) - tierRank(b.risk_tier)));
    // Riskier trucks are drawn last, on top.
    return {
      groups: [...groups.values()].sort((a, b) => tierRank(b.trips[0].risk_tier) - tierRank(a.trips[0].risk_tier)),
      missing,
    };
  }, [hubs, shipments]);

  const tripView = view === "TRIP" && trip !== null && trip.placed.length > 0;
  const all = hubs ? [...hubs.values()] : [];
  const { project, pxPerKm } = fitProjection(tripView ? trip.placed : all.length ? all : [{ node_id: "", name: "", latitude: 0, longitude: 0 }]);
  const barKm = scaleBarKm(pxPerKm);

  const note = tripView
    ? trip.missing.length > 0 && `Not on the map: ${trip.missing.join(", ")}.`
    : trucks.missing > 0 && `${trucks.missing} trucks are at hubs without a known position.`;

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-base)] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-2">
        <span className="uppercase tracking-wider font-semibold text-[var(--text-muted)]">Map</span>
        <div role="group" aria-label="Map view" className="flex gap-1 p-1 rounded-lg border border-[var(--border-default)]">
          {([["TRIP", "This trip"], ["FLEET", "All trucks"]] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              aria-pressed={view === key}
              onClick={() => setView(key)}
              className={`min-h-7 px-2.5 rounded font-semibold cursor-pointer ${
                view === key
                  ? "bg-[var(--accent-primary)] text-[var(--surface-base)]"
                  : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {!hubs ? (
        <p role="status" className="py-10 text-center text-xs text-[var(--text-muted)]">
          {failed ? "Hub positions could not be loaded." : "Loading hub positions..."}
        </p>
      ) : view === "TRIP" && !tripView ? (
        <p className="py-10 text-center text-xs text-[var(--text-muted)]">
          {cascade ? "None of this trip's hubs has a known position." : "Select a shipment to see its route."}
        </p>
      ) : (
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full h-auto"
          role="group"
          aria-label={
            tripView
              ? `Route of ${formatShipmentId(cascade!.shipment.shipment_id)} through ${trip.placed.length} hubs`
              : "Trucks on the road, each at its last finished stage"
          }
        >
          {all.map((h) => {
            const p = project(h);
            return inView(p) && <circle key={h.node_id} cx={p[0]} cy={p[1]} r={1.5} fill="var(--text-muted)" opacity={0.45} />;
          })}

          {tripView &&
            cascade!.stages.map((s) => {
              const from = hubs.get(s.from_node);
              const to = hubs.get(s.to_node);
              if (s.stage_type !== "TRANSIT" || !from || !to) return null;
              const selected = s.stage_sequence === selectedStageSeq;
              return (
                <path
                  key={s.stage_id}
                  d={legPath(project(from), project(to))}
                  fill="none"
                  stroke={selected ? "var(--risk-elevated)" : "var(--text-primary)"}
                  strokeWidth={selected ? 3 : 2}
                  strokeDasharray={s.status === "PREDICTED" ? "5 5" : undefined}
                >
                  <title>{`Stage ${s.stage_sequence}: ${formatHubTitle(s.from_name)} to ${formatHubTitle(s.to_name)}`}</title>
                </path>
              );
            })}

          {tripView &&
            trip.placed.map((h) => {
              const [x, y] = project(h);
              const left = x > WIDTH / 2;
              return (
                <g key={h.node_id}>
                  <circle cx={x} cy={y} r={5} fill="var(--accent-primary)" stroke="var(--surface-base)" strokeWidth={2} />
                  <text
                    x={x + (left ? -9 : 9)}
                    y={y + 4}
                    textAnchor={left ? "end" : "start"}
                    fontSize={12}
                    fontWeight={600}
                    fill="var(--text-primary)"
                    stroke="var(--surface-base)"
                    strokeWidth={4}
                    paintOrder="stroke"
                  >
                    {formatHubCity(h.name)}
                  </text>
                </g>
              );
            })}

          {view === "FLEET" &&
            trucks.groups.map(({ hub, trips }) => {
              const [x, y] = project(hub);
              const top = trips[0];
              const selected = trips.some((t) => t.shipment_id === selectedShipmentId);
              const label = `${formatHubTitle(hub.name)}: ${trips.length === 1 ? "1 truck" : `${trips.length} trucks`}, highest risk ${
                TIERS[tierRank(top.risk_tier)]?.label ?? top.risk_tier
              }. Open ${formatShipmentId(top.shipment_id)}, ${formatRoute(top.origin_name, top.destination_name)}`;
              return (
                <g
                  key={hub.node_id}
                  role="button"
                  tabIndex={0}
                  aria-label={label}
                  className="cursor-pointer"
                  onClick={() => onSelectShipment(top.shipment_id)}
                  onKeyDown={(e) => {
                    if (e.key !== "Enter" && e.key !== " ") return;
                    e.preventDefault();
                    onSelectShipment(top.shipment_id);
                  }}
                >
                  <title>{label}</title>
                  <circle cx={x} cy={y} r={11} fill="transparent" />
                  <circle
                    cx={x}
                    cy={y}
                    r={3.5 + 1.5 * Math.sqrt(trips.length)}
                    fill={TIERS[tierRank(top.risk_tier)]?.color}
                    stroke={selected ? "var(--text-primary)" : "var(--surface-base)"}
                    strokeWidth={selected ? 2.5 : 1}
                  />
                </g>
              );
            })}

          <g transform={`translate(${WIDTH - 12 - barKm * pxPerKm}, ${HEIGHT - 10})`} fill="var(--text-muted)">
            <rect width={barKm * pxPerKm} height={2} />
            <text x={(barKm * pxPerKm) / 2} y={-5} fontSize={10} textAnchor="middle">
              {barKm} km
            </text>
          </g>
        </svg>
      )}

      {hubs && view === "FLEET" && (
        <ul className="flex flex-wrap gap-x-4 gap-y-1 mt-2 text-xs text-[var(--text-secondary)]">
          {TIERS.map((t) => (
            <li key={t.tier} className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full" style={{ background: t.color }} aria-hidden="true" />
              {t.label}
            </li>
          ))}
        </ul>
      )}
      <p className="mt-2 text-xs text-[var(--text-muted)]">
        {tripView ? "Solid = driven, dashed = predicted. " : "Trucks are shown at the hub of their last finished stage. "}
        {note && `${note} `}
        Positions are approximate, from{" "}
        <a href="https://www.geonames.org" target="_blank" rel="noopener noreferrer" className="underline hover:text-[var(--text-primary)]">
          GeoNames
        </a>{" "}
        (CC BY 4.0); lines are not roads.
      </p>
    </div>
  );
};
