/**
 * Telemetry & Analytics Event Logger for CascadeETA Workspace.
 * Strictly respects user privacy preferences (GDPR/ePrivacy consent-gated).
 * Includes structured telemetry hidden behind debug flags.
 * Engineered by Manish Kumar Desireddi.
 */

export interface TelemetryEvent {
  event_name: string;
  category: "UI_INTERACTION" | "SIMULATION" | "DAG_INSPECTION" | "NAVIGATION" | "PERFORMANCE";
  properties?: Record<string, string | number | boolean | null>;
  timestamp?: string;
}

export function isConsentGranted(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const consent = localStorage.getItem("cascade_eta_cookie_consent");
    return consent === "ALL" || consent === "ANALYTICS_ONLY";
  } catch {
    return false;
  }
}

export function trackEvent(
  categoryOrEvent: TelemetryEvent | TelemetryEvent["category"],
  eventName?: string,
  properties?: Record<string, string | number | boolean | null>
): void {
  if (typeof window === "undefined") return;

  const event: TelemetryEvent =
    typeof categoryOrEvent === "string"
      ? {
          category: categoryOrEvent,
          event_name: eventName || "unnamed_event",
          properties: properties || {},
        }
      : categoryOrEvent;

  // Consent gate
  if (!isConsentGranted() && event.category !== "PERFORMANCE") {
    return;
  }

  const enrichedEvent = {
    ...event,
    timestamp: event.timestamp || new Date().toISOString(),
    session_id: getOrCreateSessionId(),
  };

  // Structured telemetry log only visible when debug mode is enabled
  const isDebug =
    typeof window !== "undefined" &&
    (window.location.search.includes("debug=true") ||
      localStorage.getItem("cascade_eta_debug") === "true");

  if (isDebug) {
    console.info(
      `%c[CascadeETA Telemetry] ${enrichedEvent.category} :: ${enrichedEvent.event_name}`,
      "color: #A1A1AA; font-weight: bold;",
      enrichedEvent.properties || {}
    );
  }
}

function getOrCreateSessionId(): string {
  try {
    let sId = sessionStorage.getItem("cascade_eta_session_id");
    if (!sId) {
      sId = "sess_" + Math.random().toString(36).substring(2, 11) + "_" + Date.now();
      sessionStorage.setItem("cascade_eta_session_id", sId);
    }
    return sId;
  } catch {
    return "sess_anonymous";
  }
}