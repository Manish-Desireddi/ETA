"use client";

import React, { useEffect, useState } from "react";
import { WifiOff, AlertTriangle, RefreshCw, CheckCircle2, ShieldX, Clock, ExternalLink, X } from "lucide-react";

export type UIStateType =
  | "OFFLINE"
  | "SLOW_NETWORK"
  | "ERROR"
  | "ASLEEP"
  | "PERMISSION_403"
  | "AUTH_401"
  | "SIMULATION_SUCCESS"
  | null;

interface StateBannerProps {
  state: UIStateType;
  errorMessage?: string;
  wakeUrl?: string;
  onRetry?: () => void;
  onDismiss?: () => void;
}

export const StateBanner: React.FC<StateBannerProps> = ({
  state,
  errorMessage,
  wakeUrl,
  onRetry,
  onDismiss,
}) => {
  const [isClientOffline, setIsClientOffline] = useState(false);

  useEffect(() => {
    function handleOnline() {
      setIsClientOffline(false);
    }
    function handleOffline() {
      setIsClientOffline(true);
    }

    if (typeof window !== "undefined") {
      setIsClientOffline(!navigator.onLine);
      window.addEventListener("online", handleOnline);
      window.addEventListener("offline", handleOffline);
    }

    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, []);

  const activeState = isClientOffline ? "OFFLINE" : state;

  return (
    <div
      // Stays mounted while empty: screen readers only announce changes inside an existing region.
      role="status"
      aria-live={activeState === "ERROR" || activeState === "OFFLINE" ? "assertive" : "polite"}
      className={`shrink-0 text-xs font-mono ${!activeState || activeState === "SIMULATION_SUCCESS" ? "" : "w-full px-4 py-2"}`}
    >
      {activeState === "OFFLINE" && (
        <div className="flex items-center justify-between bg-[var(--risk-elevated-bg)] border border-[var(--risk-elevated-border)] text-[var(--text-primary)] px-4 py-2 rounded-lg shadow-sm">
          <div className="flex items-center gap-2">
            <WifiOff className="w-4 h-4 text-[var(--risk-elevated)] shrink-0" />
            <span>
              <strong>Network Disconnected:</strong> Running in offline mode with cached telemetry.
            </span>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-2.5 py-1 bg-[var(--surface-card)] hover:bg-[var(--surface-hover)] text-[var(--text-primary)] rounded text-xs font-bold border border-[var(--border-default)] flex items-center gap-1.5 transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              <RefreshCw className="w-3 h-3" />
              Reconnect
            </button>
          )}
        </div>
      )}

      {activeState === "SLOW_NETWORK" && (
        <div className="flex items-center justify-between bg-[var(--surface-subtle)] border border-[var(--border-default)] text-[var(--text-primary)] px-4 py-2 rounded-lg shadow-sm">
          <div className="flex items-center gap-2">
            <Clock className="w-4 h-4 text-[var(--text-secondary)] shrink-0" />
            <span>
              <strong>High Latency (&gt;1,500ms):</strong> Simulating multi-stage cascade across distributed telemetry nodes.
            </span>
          </div>
          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss slow network alert"
              className="p-1 hover:bg-[var(--surface-hover)] rounded text-[var(--text-secondary)] focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}

      {activeState === "ASLEEP" && (
        <div className="flex flex-wrap items-center justify-between gap-2 bg-[var(--surface-subtle)] border border-[var(--border-default)] text-[var(--text-primary)] px-4 py-2 rounded-lg shadow-sm">
          <div className="flex items-center gap-2 min-w-0 flex-1 basis-64">
            <Clock className="w-4 h-4 text-[var(--text-secondary)] shrink-0" aria-hidden="true" />
            <span>
              <strong>Starting the forecast service.</strong> It sleeps when nobody is using it and takes about a minute
              to start. This page loads by itself when it is ready.
            </span>
          </div>
          {wakeUrl && (
            <a
              href={wakeUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="px-2.5 min-h-8 bg-[var(--surface-card)] hover:bg-[var(--surface-hover)] border border-[var(--border-default)] rounded text-xs font-bold flex items-center gap-1.5 transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              <ExternalLink className="w-3 h-3" aria-hidden="true" />
              Not loading? Open it directly
            </a>
          )}
        </div>
      )}

      {activeState === "ERROR" && (
        <div className="flex items-center justify-between bg-[var(--risk-critical-bg)] border border-[var(--risk-critical-border)] text-[var(--text-primary)] px-4 py-2 rounded-lg shadow-sm">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-[var(--risk-critical)] shrink-0" />
            <span>
              <strong>Telemetry Sync Failure:</strong> {errorMessage || "Could not retrieve stage predictions."}
            </span>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-2.5 py-1 bg-[var(--surface-card)] hover:bg-[var(--surface-hover)] text-[var(--text-primary)] rounded text-xs font-bold border border-[var(--border-default)] flex items-center gap-1.5 transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              <RefreshCw className="w-3 h-3" />
              Retry Request
            </button>
          )}
        </div>
      )}

      {activeState === "PERMISSION_403" && (
        <div className="flex items-center justify-between bg-[var(--surface-card)] border border-[var(--border-default)] text-[var(--text-primary)] px-4 py-2 rounded-lg shadow-sm">
          <div className="flex items-center gap-2">
            <ShieldX className="w-4 h-4 text-[var(--risk-critical)] shrink-0" />
            <span>
              <strong>Access Denied (HTTP 403):</strong> Fleet telemetry permissions required to modify this shipment corridor.
            </span>
          </div>
          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss permission alert"
              className="p-1 hover:bg-[var(--surface-hover)] rounded text-[var(--text-secondary)] focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}

      {activeState === "AUTH_401" && (
        <div className="flex items-center justify-between bg-[var(--risk-elevated-bg)] border border-[var(--risk-elevated-border)] text-[var(--text-primary)] px-4 py-2 rounded-lg shadow-sm">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-[var(--risk-elevated)] shrink-0" />
            <span>
              <strong>Session Expired (HTTP 401):</strong> Your operator session timed out. Please refresh credentials.
            </span>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-2.5 py-1 bg-[var(--surface-card)] hover:bg-[var(--surface-hover)] text-[var(--text-primary)] rounded text-xs font-bold border border-[var(--border-default)] flex items-center gap-1.5 focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              Re-authenticate
            </button>
          )}
        </div>
      )}

      {activeState === "SIMULATION_SUCCESS" && (
        <div className="fixed top-16 right-4 z-50 w-[min(28rem,calc(100vw-2rem))] flex items-center justify-between bg-[var(--surface-card)] border border-[var(--risk-low-border)] text-[var(--text-primary)] px-4 py-2.5 rounded-lg shadow-lg">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-[var(--risk-low)] shrink-0" />
            <span>
              <strong>Counterfactual Applied:</strong> Downstream cascade re-projected across remaining stages.
            </span>
          </div>
          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss success toast"
              className="p-1 hover:bg-[var(--surface-hover)] rounded text-[var(--text-secondary)] focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}
    </div>
  );
};