"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";

const CONSENT_KEY = "cascade_eta_cookie_consent";

export const CookieConsentBanner: React.FC = () => {
  const [isVisible, setIsVisible] = useState(false);
  const barRef = useRef<HTMLElement>(null);

  useEffect(() => {
    setIsVisible(!localStorage.getItem(CONSENT_KEY));
  }, []);

  // Pages shorten themselves by this height instead of letting the bar cover their controls.
  useEffect(() => {
    const bar = barRef.current;
    if (!isVisible || !bar) return;
    const root = document.documentElement;
    const observer = new ResizeObserver(() => root.style.setProperty("--consent-height", `${bar.offsetHeight}px`));
    observer.observe(bar);
    return () => {
      observer.disconnect();
      root.style.removeProperty("--consent-height");
    };
  }, [isVisible]);

  const choose = (value: "ALL" | "NECESSARY_ONLY") => {
    localStorage.setItem(CONSENT_KEY, value);
    setIsVisible(false);
  };

  if (!isVisible) return null;

  return (
    <aside
      ref={barRef}
      aria-label="Privacy choice"
      className="fixed bottom-0 inset-x-0 z-40 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 sm:px-6 py-2.5 border-t border-[var(--border-default)] bg-[var(--surface-card)] text-[var(--text-secondary)] text-xs"
    >
      <p className="flex-1 basis-72">
        This site keeps your theme and privacy choice in your browser. If you allow it, it also keeps a random session ID
        for usage events. Those stay in your browser too.{" "}
        <Link href="/privacy" className="underline hover:text-[var(--text-primary)]">
          Privacy
        </Link>
      </p>
      <div className="flex gap-2">
        {([["NECESSARY_ONLY", "Only what is needed"], ["ALL", "Allow usage events"]] as const).map(([value, label]) => (
          <button
            key={value}
            type="button"
            onClick={() => choose(value)}
            className="min-h-8 px-3 rounded-lg font-semibold border border-[var(--border-default)] bg-[var(--surface-subtle)] text-[var(--text-primary)] hover:bg-[var(--surface-hover)] cursor-pointer"
          >
            {label}
          </button>
        ))}
      </div>
    </aside>
  );
};
