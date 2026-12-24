"use client";

import React, { useState, useEffect, useCallback, useMemo } from "react";
import dynamic from "next/dynamic";
import { CohortExplorer, ShipmentSummary } from "../components/CohortExplorer";
import { ActiveScenario, CascadeTimelineDAG, StageCascadeData } from "../components/CascadeTimelineDAG";
import type { ShapBreakdown } from "../components/ShapWaterfallPanel";
import type { SimulationResult } from "../components/WhatIfSimulator";
import { AlertLevel, AlertsMenu } from "../components/AlertsMenu";
import { RouteMap } from "../components/RouteMap";
import { StateBanner, UIStateType } from "../components/StateBanner";
import { apiFetch, ApiError } from "../lib/api";
import { formatFeedDate, formatFeedTime, formatRoute, formatShipmentId } from "../lib/formatters";
import { trackEvent } from "../lib/telemetry";
import {
  Waypoints,
  ShieldCheck,
  BarChartHorizontal,
  SlidersHorizontal,
  Database,
  Layers,
  Truck,
  Sun,
  Moon,
  Menu,
  X
} from "lucide-react";

// Lazy-load complex visualization components via next/dynamic
const ShapWaterfallPanel = dynamic(
  () => import("../components/ShapWaterfallPanel").then((mod) => mod.ShapWaterfallPanel),
  {
    loading: () => (
      <div className="flex flex-col items-center justify-center p-8 text-xs font-mono text-[var(--text-muted)] gap-2">
        <div className="w-5 h-5 border-2 border-[var(--text-primary)] border-t-transparent rounded-full animate-spin" />
        <span>Loading TreeSHAP attributions...</span>
      </div>
    ),
    ssr: false,
  }
);

const WhatIfSimulator = dynamic(
  () => import("../components/WhatIfSimulator").then((mod) => mod.WhatIfSimulator),
  {
    loading: () => (
      <div className="flex flex-col items-center justify-center p-8 text-xs font-mono text-[var(--text-muted)] gap-2">
        <div className="w-5 h-5 border-2 border-[var(--text-primary)] border-t-transparent rounded-full animate-spin" />
        <span>Loading counterfactual simulator...</span>
      </div>
    ),
    ssr: false,
  }
);

interface HealthTelemetry {
  status: string;
  total_shipments: number;
  total_stages: number;
  stages_per_journey: number;
  in_transit_count: number;
  completed_count: number;
  brier_score: number;
  replay_ts: string;
  model_horizon_mae: Record<string, number>;
  alert_levels: AlertLevel[];
  route_error_hours: { new?: number; known?: number };
}

const STARTING_NOTICE_MS = 4000;

export default function DashboardPage() {
  const [shipments, setShipments] = useState<ShipmentSummary[]>([]);
  const [selectedShipmentId, setSelectedShipmentId] = useState<string | null>(null);
  const [cascadeData, setCascadeData] = useState<StageCascadeData | null>(null);
  const [selectedStageSeq, setSelectedStageSeq] = useState<number>(3);
  const [inspectionHorizon, setInspectionHorizon] = useState<number>(3);
  const [shapData, setShapData] = useState<ShapBreakdown | null>(null);
  const [simulatedShap, setSimulatedShap] = useState<ShapBreakdown | null>(null);
  const [scenario, setScenario] = useState<ActiveScenario | null>(null);
  // Changing the key returns the simulator's sliders to neutral.
  const [simulatorKey, setSimulatorKey] = useState(0);
  const viewRef = React.useRef("");

  const [healthData, setHealthData] = useState<HealthTelemetry | null>(null);
  const [isBackendOnline, setIsBackendOnline] = useState<boolean>(true);

  const [isLoadingShipments, setIsLoadingShipments] = useState<boolean>(true);
  const [isLoadingCascade, setIsLoadingCascade] = useState<boolean>(false);
  const [isLoadingShap, setIsLoadingShap] = useState<boolean>(false);
  const [isSimulating, setIsSimulating] = useState<boolean>(false);

  const [uiState, setUiState] = useState<UIStateType>(null);
  const [errorMessage, setErrorMessage] = useState<string | undefined>(undefined);

  const [activeRightTab, setActiveRightTab] = useState<"EXPLAIN" | "SIMULATE">("EXPLAIN");
  const [mobileTab, setMobileTab] = useState<"COHORTS" | "CASCADE" | "ATTRIBUTION">("CASCADE");
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState<boolean>(false);

  const [theme, setTheme] = useState<"dark" | "light">("dark");

  const isHydratedRef = React.useRef(false);
  const hasHydratedInitialRef = React.useRef(false);
  const hydratedFromUrlRef = React.useRef<{
    shipment: string | null;
    horizon: number | null;
    stage: number | null;
    tab: "EXPLAIN" | "SIMULATE" | null;
  }>({ shipment: null, horizon: null, stage: null, tab: null });

  // Hydrate initial workspace state from URL query parameters on mount
  useEffect(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      const urlShipment = params.get("shipment");
      const urlHorizon = params.get("horizon");
      const urlStage = params.get("stage");
      const urlTab = params.get("tab");

      const horizonNum = urlHorizon ? parseInt(urlHorizon, 10) : null;
      const stageNum = urlStage ? parseInt(urlStage, 10) : null;
      const validTab = (urlTab === "EXPLAIN" || urlTab === "SIMULATE") ? urlTab : null;

      hydratedFromUrlRef.current = {
        shipment: urlShipment,
        horizon: horizonNum && !isNaN(horizonNum) && horizonNum >= 1 ? horizonNum : null,
        stage: stageNum && !isNaN(stageNum) && stageNum >= 1 ? stageNum : null,
        tab: validTab,
      };

      if (urlShipment) {
        setSelectedShipmentId(urlShipment);
      }
      if (horizonNum && !isNaN(horizonNum) && horizonNum >= 1) {
        setInspectionHorizon(horizonNum);
      }
      if (stageNum && !isNaN(stageNum) && stageNum >= 1) {
        setSelectedStageSeq(stageNum);
      }
      if (validTab) {
        setActiveRightTab(validTab);
      }
      isHydratedRef.current = true;
    }
  }, []);

  // Auto-dismiss simulation success toast after 4000ms
  useEffect(() => {
    if (uiState === "SIMULATION_SUCCESS") {
      const timer = setTimeout(() => {
        setUiState(null);
      }, 4000);
      return () => clearTimeout(timer);
    }
  }, [uiState]);

  // Reset simulated state on shipment or horizon change
  useEffect(() => {
    setSimulatedShap(null);
  }, [selectedShipmentId, inspectionHorizon]);

  // 0. Initialize theme from localStorage / preferences
  useEffect(() => {
    if (typeof window !== "undefined") {
      const saved = localStorage.getItem("cascade-eta-theme") as "dark" | "light" | null;
      if (saved) {
        setTheme(saved);
        document.documentElement.setAttribute("data-theme", saved);
      } else {
        document.documentElement.setAttribute("data-theme", "dark");
      }
    }
  }, []);

  const toggleTheme = () => {
    const nextTheme = theme === "dark" ? "light" : "dark";
    setTheme(nextTheme);
    if (typeof window !== "undefined") {
      localStorage.setItem("cascade-eta-theme", nextTheme);
      document.documentElement.setAttribute("data-theme", nextTheme);
    }
  };

  // Sync URL query params with active workspace state (after initial hydration)
  useEffect(() => {
    if (typeof window !== "undefined" && isHydratedRef.current && selectedShipmentId) {
      const params = new URLSearchParams(window.location.search);
      params.set("shipment", selectedShipmentId);
      params.set("horizon", inspectionHorizon.toString());
      params.set("stage", selectedStageSeq.toString());
      params.set("tab", activeRightTab);
      const newUrl = `${window.location.pathname}?${params.toString()}`;
      window.history.replaceState({}, "", newUrl);
    }
  }, [selectedShipmentId, inspectionHorizon, selectedStageSeq, activeRightTab]);

  // Health telemetry polling
  useEffect(() => {
    let isMounted = true;
    async function checkHealth() {
      try {
        const data = await apiFetch<HealthTelemetry>("/api/health");
        if (isMounted) {
          setHealthData(data);
          setIsBackendOnline(true);
        }
      } catch (err) {
        if (isMounted) {
          setIsBackendOnline(false);
        }
      }
    }
    checkHealth();
    const interval = setInterval(checkHealth, 15000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  // 1. Fetch initial shipment cohort with limit=300
  const loadShipments = useCallback(async () => {
    const startTime = performance.now();
    // A sleeping host holds the first request while it boots, so say so instead of showing nothing.
    const startingTimer = setTimeout(() => setUiState("ASLEEP"), STARTING_NOTICE_MS);
    try {
      setIsLoadingShipments(true);
      setErrorMessage(undefined);
      const data = await apiFetch<ShipmentSummary[]>("/api/shipments?limit=300");

      setUiState((prev) => (prev === "ASLEEP" ? null : prev));
      setIsBackendOnline(true);

      setShipments(data);
      if (data.length > 0 && !hasHydratedInitialRef.current) {
        hasHydratedInitialRef.current = true;
        const urlTarget = hydratedFromUrlRef.current?.shipment;
        const matchingShipment = urlTarget ? data.find((s) => s.shipment_id === urlTarget) : null;
        // Open on the highest-risk live shipment so the first view shows the product's point.
        const riskRank: Record<string, number> = { CRITICAL: 0, ELEVATED: 1, LOW: 2, "NO RISK": 3 };
        const topRisk = [...data].sort(
          (a, b) =>
            Number(b.status === "IN_TRANSIT") - Number(a.status === "IN_TRANSIT") ||
            (riskRank[a.risk_tier] ?? 4) - (riskRank[b.risk_tier] ?? 4) ||
            b.total_delay_hours - a.total_delay_hours
        )[0];
        const activeShipment = matchingShipment || topRisk;

        setSelectedShipmentId(activeShipment.shipment_id);

        if (!hydratedFromUrlRef.current?.horizon) {
          const maxStages = activeShipment.total_stages || 5;
          const rawHorizon =
            activeShipment.status === "IN_TRANSIT"
              ? Math.max(1, activeShipment.current_stage_sequence)
              : Math.min(3, Math.max(1, activeShipment.current_stage_sequence - 1));
          const clampedHorizon = Math.max(1, Math.min(rawHorizon, maxStages - 1));
          setInspectionHorizon(clampedHorizon);
          if (!hydratedFromUrlRef.current?.stage) {
            setSelectedStageSeq(Math.min(clampedHorizon + 1, maxStages));
          }
        }
        // Consume one-time URL target so future selections are never overwritten
        hydratedFromUrlRef.current = { shipment: null, horizon: null, stage: null, tab: null };
      }
    } catch (err: any) {
      if (err instanceof ApiError) {
        if (err.status === 401) {
          setUiState("AUTH_401");
          return;
        }
        if (err.status === 403) {
          setUiState("PERMISSION_403");
          return;
        }
      }
      const asleep = (err instanceof ApiError && err.isProxyError) || performance.now() - startTime > STARTING_NOTICE_MS;
      if (asleep) setIsBackendOnline(false);
      setUiState(asleep ? "ASLEEP" : "ERROR");
      setErrorMessage(err?.message || "Failed to load active shipment cohort.");
    } finally {
      clearTimeout(startingTimer);
      setIsLoadingShipments(false);
    }
  }, []);

  useEffect(() => {
    loadShipments();
  }, [loadShipments]);

  // 2. Fetch cascade when selected shipment or inspection horizon changes
  const loadCascade = useCallback(async () => {
    if (!selectedShipmentId) return;
    const startTime = performance.now();
    try {
      setIsLoadingCascade(true);
      const data = await apiFetch<StageCascadeData>(
        `/api/shipments/${selectedShipmentId}/cascade?inspection_stage=${inspectionHorizon}`
      );

      const elapsed = performance.now() - startTime;
      if (elapsed > 1500) {
        setUiState("SLOW_NETWORK");
      }

      setCascadeData(data);
      setScenario(null);
      if (data?.stages && data.stages.length > 0) {
        setSelectedStageSeq((prev) => Math.min(prev, data.stages.length));
      }
    } catch (err: any) {
      if (err instanceof ApiError) {
        if (err.status === 401) {
          setUiState("AUTH_401");
          return;
        }
        if (err.status === 403) {
          setUiState("PERMISSION_403");
          return;
        }
      }
      const asleep = err instanceof ApiError && err.isProxyError;
      if (asleep) setIsBackendOnline(false);
      setUiState(asleep ? "ASLEEP" : "ERROR");
      setErrorMessage(err?.message || "Failed to load stage cascade projections.");
    } finally {
      setIsLoadingCascade(false);
    }
  }, [selectedShipmentId, inspectionHorizon]);

  useEffect(() => {
    loadCascade();
  }, [loadCascade]);

  // The health poll notices when a sleeping backend is back; reload what failed meanwhile.
  useEffect(() => {
    if (uiState === "ASLEEP" && isBackendOnline && !isLoadingShipments) {
      setUiState(null);
      loadShipments();
      loadCascade();
    }
  }, [uiState, isBackendOnline, isLoadingShipments, loadShipments, loadCascade]);

  // 3. Fetch TreeSHAP explanation when stage, horizon, or shipment changes
  useEffect(() => {
    if (!selectedShipmentId) return;

    const controller = new AbortController();
    const { signal } = controller;

    async function loadShap() {
      try {
        setIsLoadingShap(true);
        const data = await apiFetch<ShapBreakdown>(
          `/api/shipments/${selectedShipmentId}/explain?stage_sequence=${selectedStageSeq}&inspection_stage=${inspectionHorizon}`,
          { signal }
        );
        if (!signal.aborted) {
          setShapData(data);
        }
      } catch (err: any) {
        if (err?.name === "AbortError" || signal.aborted) {
          return;
        }
        // Handled cleanly without console.error triggering Next.js 15 dev overlay
      } finally {
        if (!signal.aborted) {
          setIsLoadingShap(false);
        }
      }
    }
    loadShap();

    return () => {
      controller.abort();
    };
  }, [selectedShipmentId, selectedStageSeq, inspectionHorizon]);

  // Handle What-If Counterfactual simulation
  const handleSimulate = async (params: {
    congestionMult: number;
    dwellOffset: number;
    speedMult: number;
    targetStageSeq?: number;
  }): Promise<SimulationResult | null> => {
    if (!selectedShipmentId) return null;
    const requestedView = viewRef.current;
    try {
      setIsSimulating(true);
      const stageToSimulate = params.targetStageSeq ?? selectedStageSeq;
      const simResult = await apiFetch<SimulationResult>(
        `/api/shipments/${selectedShipmentId}/simulate?inspection_stage=${inspectionHorizon}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            hub_congestion_multiplier: params.congestionMult,
            hub_dwell_offset_hours: params.dwellOffset,
            transit_speed_multiplier: params.speedMult,
            target_stage_seq: stageToSimulate,
          }),
        }
      );

      // The user moved to another trip or horizon while this ran; its result belongs to neither.
      if (viewRef.current !== requestedView) return null;

      setScenario({
        changes: [
          params.speedMult !== 1 && `Driving speed ${params.speedMult.toFixed(2)}x`,
          params.dwellOffset !== 0 && `${params.dwellOffset > 0 ? "+" : ""}${params.dwellOffset.toFixed(1)}h at each hub stop`,
          params.congestionMult !== 1 && `Hub load ${params.congestionMult.toFixed(1)}x`,
        ]
          .filter(Boolean)
          .join(", "),
        forecastDelayHours: simResult.baseline_p50_delay_hours,
        forecastEtaTs: simResult.baseline_p50_eta_ts,
      });
      if (cascadeData) {
        setCascadeData((prev) => {
          if (!prev) return null;
          return {
            ...prev,
            stages: (simResult as any).simulated_stages || prev.stages,
            p10_eta_ts: simResult.simulated_p10_eta_ts,
            p50_eta_ts: simResult.simulated_p50_eta_ts,
            p90_eta_ts: simResult.simulated_p90_eta_ts,
            p50_total_delay_hours: simResult.simulated_p50_delay_hours,
            sla_breach_probability: simResult.simulated_sla_breach_probability,
            risk_tier: (simResult as any).simulated_risk_tier || prev.risk_tier,
          };
        });
      }
      if ((simResult as any).simulated_shap_explanation) {
        setSimulatedShap((simResult as any).simulated_shap_explanation);
      }
      trackEvent("SIMULATION", "RUN_COUNTERFACTUAL", {
        shipment_id: selectedShipmentId,
        inspection_horizon: inspectionHorizon,
        target_stage_seq: stageToSimulate,
        congestion_mult: params.congestionMult,
        dwell_offset_hours: params.dwellOffset,
        speed_mult: params.speedMult,
      });
      setUiState("SIMULATION_SUCCESS");
      return simResult;
    } catch (err: any) {
      if (err instanceof ApiError) {
        if (err.status === 401) {
          setUiState("AUTH_401");
          return null;
        }
        if (err.status === 403) {
          setUiState("PERMISSION_403");
          return null;
        }
      }
      setUiState("ERROR");
      setErrorMessage(err?.message || "Counterfactual simulation failed.");
    } finally {
      setIsSimulating(false);
    }
    return null;
  };

  // Reset Counterfactual simulation back to baseline empirical projections
  const handleResetSimulation = useCallback(() => {
    setSimulatedShap(null);
    setSimulatorKey((k) => k + 1);
    setUiState(null);
    trackEvent("SIMULATION", "RESET_COUNTERFACTUAL", {
      shipment_id: selectedShipmentId || "unknown",
      stage_sequence: selectedStageSeq,
      inspection_horizon: inspectionHorizon,
    });
    loadCascade();
  }, [selectedShipmentId, selectedStageSeq, inspectionHorizon, loadCascade]);

  const selectedShipment = useMemo(() => {
    return shipments.find((s) => s.shipment_id === selectedShipmentId);
  }, [shipments, selectedShipmentId]);

  viewRef.current = `${selectedShipmentId}:${inspectionHorizon}`;

  const selectShipment = (id: string) => {
    setSelectedShipmentId(id);
    trackEvent("NAVIGATION", "SELECT_SHIPMENT", { shipment_id: id });
    const found = shipments.find((s) => s.shipment_id === id);
    if (found) {
      const maxStages = found.total_stages || 5;
      const rawHorizon = found.status === "IN_TRANSIT"
        ? Math.max(1, found.current_stage_sequence)
        : Math.min(3, Math.max(1, found.current_stage_sequence - 1));
      const clampedHorizon = Math.max(1, Math.min(rawHorizon, maxStages - 1));
      setInspectionHorizon(clampedHorizon);
      setSelectedStageSeq(Math.min(clampedHorizon + 1, maxStages));
    }
    setMobileTab("CASCADE");
  };

  return (
    <div className="flex flex-col min-h-[calc(100dvh-var(--consent-height,0px))] lg:h-[calc(100dvh-var(--consent-height,0px))] bg-[var(--surface-base)] text-[var(--text-primary)] font-sans">
      {/* Skip to Main Content Link for A11y */}
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:px-3 focus:py-1.5 focus:bg-[var(--accent-primary)] focus:text-[var(--surface-base)] focus:rounded-md focus:text-xs focus:font-bold focus:shadow-xl"
      >
        Skip to main workspace
      </a>

      {/* Top Enterprise Navigation Header */}
      <header className="h-14 border-b border-[var(--border-subtle)] bg-[var(--surface-header)] px-4 sm:px-6 flex items-center justify-between shrink-0 shadow-sm z-30">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-[var(--accent-primary)] text-[var(--surface-base)] flex items-center justify-center shadow-sm shrink-0">
            <Waypoints className="w-4 h-4" aria-hidden="true" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-[var(--text-primary)] flex items-center gap-2 whitespace-nowrap">
              CASCADE-ETA
              <span className="hidden 2xl:inline-block text-xs font-mono uppercase px-2 py-0.5 rounded bg-[var(--surface-subtle)] text-[var(--text-primary)] border border-[var(--border-default)] font-medium">
                Multi-Stage Delay Propagation Engine
              </span>
            </h1>
          </div>
        </div>

        {/* Global Operational Metrics & Theme Toggle */}
        <div className="flex items-center gap-3 sm:gap-4 text-xs font-mono whitespace-nowrap">
          <div className="hidden md:flex items-center gap-2">
            <span
              className={`w-2 h-2 rounded-full ${
                isBackendOnline ? "bg-[var(--risk-low)]" : "bg-[var(--risk-critical)]"
              }`}
              aria-hidden="true"
            />
            <span className="text-[var(--text-muted)]" title="LightGBM quantile cascade">
              Cascade ML:{" "}
              <strong
                className={`${
                  isBackendOnline ? "text-[var(--risk-low)]" : "text-[var(--risk-critical)]"
                } font-semibold`}
              >
                {isBackendOnline ? "Online" : "Offline"}
              </strong>
            </span>
          </div>

          <div className="hidden 2xl:flex items-center gap-1.5 text-[var(--text-muted)] border-l border-[var(--border-subtle)] pl-3">
            <Database className="w-3.5 h-3.5 text-[var(--text-primary)]" aria-hidden="true" />
            <span>
              DuckDB:{" "}
              <strong className="text-[var(--text-primary)]">
                {healthData
                  ? `${healthData.total_shipments.toLocaleString()} journeys · ${healthData.total_stages.toLocaleString()} stages`
                  : "Disconnected"}
              </strong>
            </span>
          </div>

          <div className="hidden xl:flex items-center gap-1.5 text-[var(--text-muted)] border-l border-[var(--border-subtle)] pl-3" title="Calibration error of the late-arrival probability; lower is better">
            <ShieldCheck className="w-3.5 h-3.5 text-[var(--text-primary)]" aria-hidden="true" />
            <span>
              Late-risk model:{" "}
              <strong className="text-[var(--text-primary)]">
                {healthData ? `Brier ${healthData.brier_score.toFixed(3)}` : "Disconnected"}
              </strong>
            </span>
          </div>

          <AlertsMenu shipments={shipments} levels={healthData?.alert_levels ?? []} onSelectShipment={selectShipment} />

          {/* Theme Toggle Button */}
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            className="p-1.5 rounded-lg border border-[var(--border-default)] bg-[var(--surface-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)] cursor-pointer"
          >
            {theme === "dark" ? (
              <Sun className="w-4 h-4 text-[var(--risk-elevated)]" aria-hidden="true" />
            ) : (
              <Moon className="w-4 h-4 text-[var(--text-primary)]" aria-hidden="true" />
            )}
          </button>

          {/* Mobile Menu Hamburger */}
          <button
            type="button"
            onClick={() => setIsMobileMenuOpen(!isMobileMenuOpen)}
            aria-label="Toggle mobile menu"
            aria-expanded={isMobileMenuOpen}
            className="lg:hidden p-1.5 rounded-lg border border-[var(--border-default)] bg-[var(--surface-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
          >
            {isMobileMenuOpen ? (
              <X className="w-4 h-4" aria-hidden="true" />
            ) : (
              <Menu className="w-4 h-4" aria-hidden="true" />
            )}
          </button>
        </div>
      </header>

      {/* Dynamic Operational Breadcrumbs */}
      <div className="px-4 sm:px-6 py-1.5 bg-[var(--surface-header)] border-b border-[var(--border-subtle)] text-xs font-mono text-[var(--text-muted)] flex items-center gap-1.5 overflow-x-auto whitespace-nowrap shrink-0">
        <span className="hidden sm:inline text-[var(--text-secondary)]">Workspace</span>
        <span className="hidden sm:inline">/</span>
        <span className="hidden sm:inline text-[var(--text-secondary)]">Corridors</span>
        <span className="hidden sm:inline">/</span>
        <span className="hidden sm:inline text-[var(--text-primary)] font-semibold">
          {selectedShipment
            ? formatRoute(selectedShipment.origin_name, selectedShipment.destination_name)
            : "Corridor Transit"}
        </span>
        <span className="hidden sm:inline">/</span>
        <span className="text-[var(--text-primary)] font-bold">
          {selectedShipmentId ? formatShipmentId(selectedShipmentId) : "Shipment"}
        </span>
        <span>/</span>
        <span className="text-[var(--text-secondary)] font-semibold">Stage {selectedStageSeq}</span>
        {healthData?.replay_ts && (
          <span
            className="ml-auto pl-3 text-[var(--text-secondary)]"
            title="Historical feed frozen at this instant. Nothing after it is shown for trucks still on the road."
          >
            Replay: {formatFeedDate(healthData.replay_ts)}, {formatFeedTime(healthData.replay_ts).split(", ").pop()}
          </span>
        )}
      </div>

      {/* Operational State Banner */}
      <StateBanner
        state={uiState}
        errorMessage={errorMessage}
        wakeUrl={`${process.env.NEXT_PUBLIC_BACKEND_URL}/health`}
        onRetry={() => {
          setUiState(null);
          loadShipments();
          loadCascade();
        }}
        onDismiss={() => setUiState(null)}
      />

      <p role="status" className="sr-only">
        {cascadeData && !isLoadingCascade
          ? `${scenario ? "Scenario for " : ""}${formatShipmentId(cascadeData.shipment.shipment_id)}: arrival ${formatFeedTime(cascadeData.p50_eta_ts)}, late risk ${Math.round(cascadeData.sla_breach_probability * 100)}%`
          : ""}
      </p>

      {/* 3-Column Desktop Grid / 1-Column Responsive Main Workspace */}
      <main
        id="main-content"
        className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 lg:grid-rows-[minmax(0,1fr)] overflow-hidden"
      >
        {/* Column 1: Cohort Explorer (3 Cols) */}
        <section
          aria-label="Active shipment cohorts"
          className={`lg:col-span-3 min-h-0 border-r border-[var(--border-subtle)] bg-[var(--surface-subtle)] flex flex-col ${
            mobileTab === "COHORTS" ? "flex" : "hidden lg:flex"
          }`}
        >
          <CohortExplorer
            shipments={shipments}
            selectedShipmentId={selectedShipmentId}
            onSelectShipment={selectShipment}
            isLoading={isLoadingShipments}
          />
        </section>

        {/* Column 2: Cascade Timeline DAG & Quantile Cones (5 Cols) */}
        <section
          aria-label="Cascade directed acyclic graph and dynamic arrival uncertainty cones"
          className={`lg:col-span-5 min-h-0 border-r border-[var(--border-subtle)] flex flex-col bg-[var(--surface-base)] ${
            mobileTab === "CASCADE" ? "flex" : "hidden lg:flex"
          }`}
        >
          <CascadeTimelineDAG
            data={cascadeData}
            selectedStageSeq={selectedStageSeq}
            inspectionHorizon={inspectionHorizon}
            onSelectStage={(seq) => {
              setSelectedStageSeq(seq);
              trackEvent("DAG_INSPECTION", "SELECT_STAGE", {
                shipment_id: selectedShipmentId || "unknown",
                stage_sequence: seq,
              });
            }}
            onHorizonChange={(horizon) => {
              const maxStages = cascadeData?.stages?.length || 10;
              setInspectionHorizon(horizon);
              setSelectedStageSeq(Math.min(horizon + 1, maxStages));
              trackEvent("DAG_INSPECTION", "CHANGE_HORIZON", {
                shipment_id: selectedShipmentId || "unknown",
                inspection_horizon: horizon,
              });
            }}
            isLoading={isLoadingCascade}
            scenario={scenario}
            onExitScenario={handleResetSimulation}
            routeErrorHours={healthData?.route_error_hours}
            routeMap={
              <RouteMap
                cascade={cascadeData}
                shipments={shipments}
                selectedShipmentId={selectedShipmentId}
                selectedStageSeq={selectedStageSeq}
                onSelectShipment={selectShipment}
              />
            }
          />
        </section>

        {/* Column 3: Explainability & What-If Simulation Panel (4 Cols) */}
        <section
          aria-label="TreeSHAP attribution and counterfactual scenario simulator"
          className={`lg:col-span-4 min-h-0 flex flex-col bg-[var(--surface-subtle)] ${
            mobileTab === "ATTRIBUTION" ? "flex" : "hidden lg:flex"
          }`}
        >
          {/* Panel Header Tabs */}
          <div className="flex border-b border-[var(--border-subtle)] bg-[var(--surface-header)] shrink-0">
            <button
              type="button"
              onClick={() => {
                setActiveRightTab("EXPLAIN");
                trackEvent("UI_INTERACTION", "SWITCH_TAB", { tab: "EXPLAIN" });
              }}
              aria-pressed={activeRightTab === "EXPLAIN"}
              className={`flex-1 py-3 text-xs font-semibold flex items-center justify-center gap-2 border-b-2 transition-all ${
                activeRightTab === "EXPLAIN"
                  ? "border-[var(--accent-primary)] text-[var(--text-primary)] bg-[var(--surface-base)]"
                  : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              <BarChartHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
              <span>TreeSHAP Attribution</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveRightTab("SIMULATE");
                trackEvent("UI_INTERACTION", "SWITCH_TAB", { tab: "SIMULATE" });
              }}
              aria-pressed={activeRightTab === "SIMULATE"}
              className={`flex-1 py-3 text-xs font-semibold flex items-center justify-center gap-2 border-b-2 transition-all ${
                activeRightTab === "SIMULATE"
                  ? "border-[var(--accent-primary)] text-[var(--text-primary)] bg-[var(--surface-base)]"
                  : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
              <span>What-If Simulator</span>
            </button>
          </div>

          <div className="flex-1 min-h-0 overflow-y-auto p-4 sm:p-5">
            {activeRightTab === "EXPLAIN" ? (
              <ShapWaterfallPanel
                data={simulatedShap && simulatedShap.stage_sequence === selectedStageSeq ? simulatedShap : shapData}
                stageSequence={selectedStageSeq}
                isLoading={isLoadingShap}
                inspectionHorizon={inspectionHorizon}
                isSimulated={Boolean(simulatedShap && simulatedShap.stage_sequence === selectedStageSeq)}
              />
            ) : (
              <WhatIfSimulator
                key={simulatorKey}
                shipmentId={selectedShipmentId}
                onSimulate={handleSimulate}
                onReset={handleResetSimulation}
                isSimulating={isSimulating}
                inspectionHorizon={inspectionHorizon}
                selectedStageSeq={selectedStageSeq}
                remainingDwellStages={cascadeData?.stages.filter((s) => s.stage_type === "DWELL" && s.status === "PREDICTED").length}
              />
            )}
          </div>
        </section>
      </main>

      {/* Mobile Drawer Modal */}
      {isMobileMenuOpen && (
        <div className="lg:hidden fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex flex-col justify-end">
          <div className="bg-[var(--surface-header)] border-t border-[var(--border-default)] p-6 rounded-t-2xl space-y-4 max-h-[80vh] overflow-y-auto">
            <div className="flex items-center justify-between pb-3 border-b border-[var(--border-subtle)]">
              <span className="font-bold text-sm text-[var(--text-primary)]">System Telemetry & Controls</span>
              <button
                type="button"
                onClick={() => setIsMobileMenuOpen(false)}
                aria-label="Close menu"
                className="p-2 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="space-y-3 text-xs font-mono">
              <div className="flex items-center justify-between p-2 rounded bg-[var(--surface-subtle)]">
                <span className="text-[var(--text-muted)]">Cascade ML Engine</span>
                <span
                  className={`font-semibold flex items-center gap-1.5 ${
                    isBackendOnline ? "text-[var(--risk-low)]" : "text-[var(--risk-critical)]"
                  }`}
                >
                  <span
                    className={`w-2 h-2 rounded-full ${
                      isBackendOnline ? "bg-[var(--risk-low)]" : "bg-[var(--risk-critical)]"
                    }`}
                  />
                  {isBackendOnline ? "Online" : "Offline"}
                </span>
              </div>
              <div className="flex items-center justify-between p-2 rounded bg-[var(--surface-subtle)]">
                <span className="text-[var(--text-muted)]">DuckDB Telemetry</span>
                <span className="text-[var(--text-primary)] font-semibold">
                  {healthData
                    ? `${healthData.total_shipments} Trips / ${healthData.total_stages} Stages`
                    : "Disconnected"}
                </span>
              </div>
              <div className="flex items-center justify-between p-2 rounded bg-[var(--surface-subtle)]">
                <span className="text-[var(--text-muted)]">Late-risk model</span>
                <span className="text-[var(--text-primary)] font-semibold">
                  {healthData ? `Brier ${healthData.brier_score.toFixed(3)}` : "Disconnected"}
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Sticky Bottom Tab Bar for Mobile (< lg) */}
      <nav
        aria-label="Mobile workspace view switcher"
        className="lg:hidden sticky bottom-[var(--consent-height,0px)] z-30 border-t border-[var(--border-default)] bg-[var(--surface-header)] px-2 py-1.5 flex items-center justify-around shadow-lg"
      >
        <button
          type="button"
          onClick={() => setMobileTab("COHORTS")}
          aria-pressed={mobileTab === "COHORTS"}
          className={`flex-1 py-1.5 px-2 flex flex-col items-center gap-0.5 rounded-lg text-xs font-semibold transition-colors ${
            mobileTab === "COHORTS"
              ? "text-[var(--text-primary)] bg-[var(--surface-subtle)]"
              : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          }`}
        >
          <Truck className="w-4 h-4" aria-hidden="true" />
          <span>Cohorts</span>
        </button>
        <button
          type="button"
          onClick={() => setMobileTab("CASCADE")}
          aria-pressed={mobileTab === "CASCADE"}
          className={`flex-1 py-1.5 px-2 flex flex-col items-center gap-0.5 rounded-lg text-xs font-semibold transition-colors ${
            mobileTab === "CASCADE"
              ? "text-[var(--text-primary)] bg-[var(--surface-subtle)]"
              : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          }`}
        >
          <Layers className="w-4 h-4" aria-hidden="true" />
          <span>Cascade DAG</span>
        </button>
        <button
          type="button"
          onClick={() => setMobileTab("ATTRIBUTION")}
          aria-pressed={mobileTab === "ATTRIBUTION"}
          className={`flex-1 py-1.5 px-2 flex flex-col items-center gap-0.5 rounded-lg text-xs font-semibold transition-colors ${
            mobileTab === "ATTRIBUTION"
              ? "text-[var(--text-primary)] bg-[var(--surface-subtle)]"
              : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          }`}
        >
          <SlidersHorizontal className="w-4 h-4" aria-hidden="true" />
          <span>XAI &amp; Sim</span>
        </button>
      </nav>

      {/* Enterprise Compliance & Governance Footer */}
      <footer className="hidden lg:flex h-8 border-t border-[var(--border-subtle)] bg-[var(--surface-header)] px-4 items-center justify-between text-xs font-mono text-[var(--text-muted)] shrink-0">
        <div className="flex items-center gap-3 whitespace-nowrap">
          <span>&copy; {new Date().getFullYear()} Manish Kumar Desireddi</span>
          <a href="/privacy" className="hover:text-[var(--text-primary)] transition-colors underline">
            Privacy
          </a>
          <a href="/terms" className="hover:text-[var(--text-primary)] transition-colors underline">
            Terms
          </a>
        </div>
        <div className="flex items-center gap-2 whitespace-nowrap">
          <span>Out-of-time validation</span>
          <span aria-hidden="true">&bull;</span>
          <span className="text-[var(--text-secondary)] font-semibold">Trip model + stage cascade · LightGBM</span>
        </div>
      </footer>
    </div>
  );
}