import type { ShipmentSummary } from "../components/CohortExplorer";
import { formatHubTitle } from "./formatters";

const COLUMNS: [string, (s: ShipmentSummary) => string | number | null | undefined][] = [
  ["shipment_id", (s) => s.shipment_id],
  ["status", (s) => s.status],
  ["vehicle_type", (s) => s.carrier_id],
  ["origin", (s) => formatHubTitle(s.origin_name)],
  ["destination", (s) => formatHubTitle(s.destination_name)],
  ["stages_done", (s) => s.current_stage_sequence],
  ["stages_total", (s) => s.total_stages],
  ["departed_at", (s) => s.scheduled_departure_ts],
  ["typical_arrival_at", (s) => s.scheduled_arrival_ts],
  ["predicted_arrival_at", (s) => s.p50_eta_ts],
  ["delay_hours", (s) => s.total_delay_hours],
  ["late_probability", (s) => s.sla_breach_probability],
  ["arrived_late", (s) => (s.sla_breached === null ? null : String(s.sla_breached))],
  ["risk", (s) => s.risk_tier],
  ["hours_past_expected_range", (s) => s.stalled_hours],
];

function csvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") return String(value);
  // A leading formula character would run as a formula when the file is opened in a spreadsheet.
  const text = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function downloadCohortCsv(shipments: ShipmentSummary[]): void {
  const lines = [COLUMNS.map(([name]) => name), ...shipments.map((s) => COLUMNS.map(([, read]) => csvCell(read(s))))];
  // Excel needs the byte order mark to read UTF-8.
  const file = new Blob(["\uFEFF" + lines.map((l) => l.join(",")).join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "cascade-eta-shipments.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}
