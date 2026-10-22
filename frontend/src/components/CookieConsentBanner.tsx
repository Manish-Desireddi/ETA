"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import { ShieldCheck, Sliders, X } from "lucide-react";

export const CookieConsentBanner: React.FC = () => {
  const [isVisible, setIsVisible] = useState(false);
  const [showPreferences, setShowPreferences] = useState(false);
  const [analyticsConsent, setAnalyticsConsent] = useState(true);

  useEffect(() => {
    if (typeof window !== "undefined") {
      const consent = localStorage.getItem("cascade_eta_cookie_consent");
      if (!consent) {
        setIsVisible(true);
      }
    }
  }, []);

  const handleAcceptAll = () => {
    localStorage.setItem("cascade_eta_cookie_consent", "ALL");
    setIsVisible(false);
  };

  const handleRejectAll = () => {
    localStorage.setItem("cascade_eta_cookie_consent", "NECESSARY_ONLY");
    setIsVisible(false);
  };

  const handleSavePreferences = () => {
    localStorage.setItem(
      "cascade_eta_cookie_consent",
      analyticsConsent ? "ANALYTICS_ONLY" : "NECESSARY_ONLY"
    );
    setShowPreferences(false);
    setIsVisible(false);
  };

  if (!isVisible) return null;

  return (
    <aside
      aria-label="Privacy and Cookie Consent"
      className="fixed bottom-4 left-4 right-4 md:left-auto md:right-4 md:max-w-md z-50 bg-[var(--surface-card)] backdrop-blur-md border border-[var(--border-default)] rounded-xl p-4 shadow-xl text-[var(--text-primary)] text-xs font-sans"
    >
      <div className="flex items-start gap-3 mb-3">
        <ShieldCheck className="w-5 h-5 text-[var(--text-primary)] shrink-0 mt-0.5" />
        <div>
          <h3 className="font-bold text-[var(--text-primary)] mb-1">Telemetry & Privacy Notice</h3>
          <p className="text-[var(--text-secondary)] text-[11px] leading-relaxed">
            CascadeETA processes logistics movement telemetry to calibrate cascade ETA models. We use
            strictly necessary operational cookies and privacy-respecting analytics in compliance
            with GDPR.
          </p>
        </div>
      </div>

      {showPreferences ? (
        <div className="border-t border-[var(--border-subtle)] pt-3 mb-3 space-y-2 text-[11px]">
          <div className="flex items-center justify-between">
            <div>
              <span className="font-bold text-[var(--text-primary)] block">Strictly Necessary</span>
              <span className="text-[var(--text-muted)] text-[10px]">Required for simulation routing and session persistence</span>
            </div>
            <input type="checkbox" checked disabled className="accent-[var(--accent-primary)] rounded" />
          </div>
          <div className="flex items-center justify-between">
            <div>
              <span className="font-bold text-[var(--text-primary)] block">Telemetry & Analytics</span>
              <span className="text-[var(--text-muted)] text-[10px]">Aggregated latency and model calibration telemetry</span>
            </div>
            <input
              type="checkbox"
              checked={analyticsConsent}
              onChange={(e) => setAnalyticsConsent(e.target.checked)}
              className="accent-[var(--accent-primary)] rounded cursor-pointer"
            />
          </div>
        </div>
      ) : null}

      <div className="flex items-center justify-between pt-2 border-t border-[var(--border-subtle)] gap-2">
        <div className="flex gap-2">
          {showPreferences ? (
            <button
              type="button"
              onClick={handleSavePreferences}
              className="px-3 py-1.5 bg-[var(--accent-primary)] hover:opacity-90 text-[var(--surface-base)] rounded-lg font-bold text-[11px] transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
            >
              Save Preferences
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={handleAcceptAll}
                className="px-3 py-1.5 bg-[var(--accent-primary)] hover:opacity-90 text-[var(--surface-base)] rounded-lg font-bold text-[11px] transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
              >
                Accept All
              </button>
              <button
                type="button"
                onClick={handleRejectAll}
                className="px-3 py-1.5 bg-[var(--surface-subtle)] hover:bg-[var(--surface-hover)] text-[var(--text-secondary)] rounded-lg font-bold text-[11px] border border-[var(--border-default)] transition-colors focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
              >
                Reject Non-Essential
              </button>
            </>
          )}
        </div>
        <button
          type="button"
          onClick={() => setShowPreferences(!showPreferences)}
          aria-label="Customize cookie preferences"
          className="p-1.5 text-[var(--text-muted)] hover:text-[var(--text-primary)] rounded focus-visible:ring-2 focus-visible:ring-[var(--border-focus)]"
        >
          <Sliders className="w-3.5 h-3.5" />
        </button>
      </div>

      <div className="mt-2 text-center text-[10px] text-[var(--text-muted)]">
        Read our{" "}
        <Link href="/privacy" className="underline hover:text-[var(--text-primary)] transition-colors">
          Privacy Policy
        </Link>{" "}
        and{" "}
        <Link href="/terms" className="underline hover:text-[var(--text-primary)] transition-colors">
          Terms of Service
        </Link>
        .
      </div>
    </aside>
  );
};