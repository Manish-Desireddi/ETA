/**
 * Shared Formatting Utilities for CascadeETA Workspace.
 * Engineered by Manish Kumar Desireddi.
 * 
 * - formatDelayHours: Enforces a ±0.05h deadband, non-oxymoronic early/delayed labels, and semantic color classes.
 * - formatShipmentId: Shortens long trip identifier strings (e.g. TRIP-8606…6522).
 * - formatHub*: Render facility names exactly as the feed publishes them.
 * - formatFeed*: Render scan times in Indian time regardless of the viewer's zone.
 * - formatFeatureName: Maps raw model feature keys to operational titles.
 */

export interface FormattedDelay {
  formatted: string;
  statusText: string;
  statusLabel: string;
  isAhead: boolean;
  isOntime: boolean;
  isLate: boolean;
  colorClass: string;
}

/**
 * Formats a delay value in hours with an authoritative ±0.05h deadband.
 * `formatted` always returns a pure signed hour string ("-0.4h", "0.0h", "+1.2h") for additive TreeSHAP bars and simulator deltas.
 * `statusText` returns human schedule status ("0.4h Early", "On Pace", "+1.2h Delay") for shipment arrival status badges.
 */
export function formatDelayHours(hours: number | null | undefined): FormattedDelay {
  if (hours === null || hours === undefined || isNaN(hours)) {
    return {
      formatted: "0.0h",
      statusText: "On Pace",
      statusLabel: "On Pace",
      isAhead: false,
      isOntime: true,
      isLate: false,
      colorClass: "text-[var(--text-muted)] font-mono",
    };
  }

  // Deadband threshold: ±0.05h (~3 minutes)
  if (Math.abs(hours) < 0.05) {
    return {
      formatted: "0.0h",
      statusText: "On Pace",
      statusLabel: "On Pace",
      isAhead: false,
      isOntime: true,
      isLate: false,
      colorClass: "text-[var(--text-muted)] font-mono",
    };
  }

  if (hours >= 0.05) {
    const formattedHours = hours.toFixed(1);
    return {
      formatted: `+${formattedHours}h`,
      statusText: `+${formattedHours}h Delay`,
      statusLabel: "Delayed",
      isAhead: false,
      isOntime: false,
      isLate: true,
      colorClass: "text-[var(--risk-critical)] font-mono font-medium",
    };
  }

  // hours <= -0.05 (ahead of schedule / negative delay)
  const absHours = Math.abs(hours).toFixed(1);
  return {
    formatted: `-${absHours}h`,
    statusText: `${absHours}h Early`,
    statusLabel: "Ahead of Pace",
    isAhead: true,
    isOntime: false,
    isLate: false,
    colorClass: "text-[var(--risk-low)] font-mono font-medium",
  };
}

/**
 * Renders shipment arrival schedule status string ("0.4h Early", "On Pace", "+1.2h Delay").
 */
export function formatScheduleStatus(hours: number | null | undefined): string {
  if (hours === null || hours === undefined || isNaN(hours) || Math.abs(hours) < 0.05) {
    return "On Pace";
  }
  if (hours <= -0.05) {
    return `${Math.abs(hours).toFixed(1)}h Early`;
  }
  return `+${hours.toFixed(1)}h Delay`;
}

/**
 * Formats long shipment trip IDs into human-readable, recognizable tokens.
 * e.g., "trip_153671703263480019" -> "TRIP-1536…0019"
 */
export function formatShipmentId(id: string | null | undefined): string {
  if (!id) return "TRIP-UNKNOWN";

  const cleanId = id.replace(/^(trip[-_]?)/i, "");
  if (cleanId.length <= 8) {
    return `TRIP-${cleanId}`;
  }
  // The leading digits are a shared timestamp prefix; only the tail discriminates trips.
  return `TRIP-…${cleanId.slice(-6)}`;
}

/** Short carrier label: "DELHIVERY_FTL" -> "FTL". */
export function formatCarrier(carrierId: string | null | undefined): string {
  if (!carrierId) return "Unknown";
  return carrierId.replace(/^DELHIVERY_/i, "").replace(/_/g, " ");
}

interface HubParts {
  city: string;
  area: string;
}

/** Splits a feed facility name: "Kolkata_Dankuni_HB (West Bengal)" -> city "Kolkata", area "Dankuni". */
function parseHub(name: string): HubParts {
  const [city, area] = name.replace(/\s*\(.*\)$/, "").split("_");
  return { city: city || name, area: area || "" };
}

/** Facility name as published in the feed, with separators made readable. */
export function formatHubTitle(name: string): string {
  return name.replace(/_/g, " ");
}

/** City label; adds just enough detail to tell two facilities in the same city apart. */
export function formatHubCity(name: string, otherName?: string): string {
  const hub = parseHub(name);
  if (otherName === undefined || otherName === name) return hub.city;
  const other = parseHub(otherName);
  if (other.city !== hub.city) return hub.city;
  if (hub.area && other.area !== hub.area) return `${hub.city} ${hub.area}`;
  return formatHubTitle(name).replace(/\s*\(.*\)$/, "");
}

export function formatRoute(originName: string, destinationName: string): string {
  return originName === destinationName
    ? `${formatHubCity(originName)} round trip`
    : `${formatHubCity(originName, destinationName)} → ${formatHubCity(destinationName, originName)}`;
}

const FEED_CLOCK = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

/** Always Indian time, whatever the viewer's zone: these are hub-local events. */
export function formatFeedTime(ts: string): string {
  return `${FEED_CLOCK.format(new Date(ts))} IST`;
}

export function formatFeedDate(ts: string): string {
  return new Date(ts).toLocaleDateString("en-GB", { timeZone: "Asia/Kolkata", day: "numeric", month: "short", year: "numeric" });
}

const FEATURE_NAME_DIRECTORY: Record<string, string> = {
  accumulated_delay_at_stage_s: "Delay so far",
  delay_velocity: "Delay added by the last stage",
  remaining_schedule_slack_ratio: "Typical time left before arrival",
  upstream_dwell_zscore: "How unusual the last stage was",
  prev_alpha_k: "Whether the last stage grew the delay",
  projected_arrival_hour_sin: "Hour of day (night or day)",
  projected_arrival_hour_cos: "Hour of day (morning or evening)",
  is_weekend_arrival: "Weekend",
  hours_to_dispatch: "Wait until most trucks leave",
  node_arrival_density_24h: "Trucks at this hub in 24 hours",
  queue_utilization_ratio: "Hub load against a busy day",
  littles_law_queue_proxy: "Pressure on a nearly full hub",
  congestion_x_baseline_dwell: "Hub load on a long stage",
  corridor_detour_index: "Pace of trucks arriving in 24 hours",
  route_hist_delay_rate: "Past delay on this route",
  route_duration_cv: "How much this route varies",
  carrier_reliability_score: "On-time rate of this vehicle type",
  sla_allowance: "Hours allowed before a trip is late",
  delay_to_sla_ratio: "Share of that allowance used",
  stage_sequence: "Position in the trip",
  is_dwell_stage: "Hub stop or driving leg",
  planned_stage_hours: "Typical time for this stage",
  remaining_planned_hours: "Typical time for the rest of the trip",
  stage_history_mean_residual: "Past overrun on this leg or hub",
  stage_history_recent_residual: "Overrun on the last 5 trips here",
};

/**
 * Maps raw snake_case model feature keys to clear, human-readable operational titles.
 */
export function formatFeatureName(featureKey: string | null | undefined): string {
  if (!featureKey) return "Feature Attribution";
  if (FEATURE_NAME_DIRECTORY[featureKey]) {
    return FEATURE_NAME_DIRECTORY[featureKey];
  }
  return featureKey
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}
