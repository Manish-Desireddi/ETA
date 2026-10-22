import type { Metadata } from "next";
import "./globals.css";
import { CookieConsentBanner } from "../components/CookieConsentBanner";

const appUrl = process.env.NEXT_PUBLIC_APP_URL || (function() {
  throw new Error("Missing required environment variable 'NEXT_PUBLIC_APP_URL'. Zero-fallback policy enforced.");
})();

export const metadata: Metadata = {
  metadataBase: new URL(appUrl),
  title: {
    default: "CascadeETA | Multi-Stage Shipment ETA & Delay Propagation Engine",
    template: "%s | CascadeETA",
  },
  description:
    "Industrial Chained Stage-Cascade LightGBM Quantile Inference, TreeSHAP Attribution, and What-If Counterfactual Simulator for multi-stage freight logistics networks. Engineered by Manish Kumar Desireddi.",
  keywords: [
    "logistics ETA",
    "delay propagation",
    "quantile regression",
    "stage cascade",
    "LightGBM",
    "TreeSHAP",
    "supply chain machine learning",
    "Delhivery telemetry",
    "kinematic imputation",
    "CascadeETA",
  ],
  authors: [{ name: "Manish Kumar Desireddi" }],
  creator: "Manish Kumar Desireddi",
  publisher: "Manish Kumar Desireddi",
  robots: {
    index: true,
    follow: true,
  },
  openGraph: {
    title: "CascadeETA | Multi-Stage Shipment ETA & Delay Propagation Engine",
    description:
      "Chained Stage-Cascade LightGBM Quantile Inference and What-If Counterfactual Simulator across multi-stage freight corridors. Engineered by Manish Kumar Desireddi.",
    url: appUrl,
    siteName: "CascadeETA",
    locale: "en_US",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "CascadeETA | Multi-Stage Shipment ETA & Delay Propagation Engine",
    description:
      "Chained Stage-Cascade LightGBM Quantile Inference and What-If Counterfactual Simulator for multi-stage freight logistics.",
    creator: "@manishdesireddi",
  },
};

const jsonLd = {
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  "name": "CascadeETA Shipment ETA & Delay Propagation Engine",
  "applicationCategory": "BusinessApplication",
  "operatingSystem": "Web, Cloud",
  "description":
    "Multi-stage logistics ETA prediction system modeling non-linear delay propagation, non-crossing quantile cones (P10/P50/P90), and calibrated SLA breach probabilities. Engineered by Manish Kumar Desireddi.",
  "offers": {
    "@type": "Offer",
    "price": "0",
    "priceCurrency": "USD",
  },
  "creator": {
    "@type": "Person",
    "name": "Manish Kumar Desireddi",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <head>
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
        />
      </head>
      <body className="min-h-screen bg-[var(--surface-base)] text-[var(--text-primary)] antialiased selection:bg-[var(--text-primary)] selection:text-[var(--surface-base)]">
        {children}
        <CookieConsentBanner />
      </body>
    </html>
  );
}