import { ImageResponse } from "next/og";

export const runtime = "edge";
export const alt = "CascadeETA — Multi-Stage Shipment ETA & Delay Propagation Engine";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default async function Image() {
  return new ImageResponse(
    (
      <div
        style={{
          background: "linear-gradient(to bottom right, #09090b, #18181b, #121215)",
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          alignItems: "flex-start",
          justifyContent: "center",
          padding: "80px",
          fontFamily: "sans-serif",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "16px",
            marginBottom: "24px",
          }}
        >
          <div
            style={{
              width: "64px",
              height: "64px",
              borderRadius: "16px",
              background: "#FAFAFA",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "#09090B",
              fontSize: "32px",
              fontWeight: "bold",
            }}
          >
            C
          </div>
          <span
            style={{
              color: "#FAFAFA",
              fontSize: "24px",
              fontWeight: 700,
              letterSpacing: "-0.5px",
            }}
          >
            CASCADE-ETA • ENGINEERED BY MANISH KUMAR DESIREDDI
          </span>
        </div>
        <div
          style={{
            fontSize: "56px",
            fontWeight: 800,
            color: "#FAFAFA",
            lineHeight: 1.15,
            marginBottom: "20px",
            maxWidth: "1000px",
          }}
        >
          Multi-Stage Shipment ETA &amp; Delay Propagation Engine
        </div>
        <div
          style={{
            fontSize: "24px",
            color: "#A1A1AA",
            maxWidth: "900px",
          }}
        >
          Chained Stage-Cascade LightGBM Quantile Inference, TreeSHAP Attribution, and Real-Time Counterfactual Simulator
        </div>
        <div
          style={{
            display: "flex",
            gap: "24px",
            marginTop: "40px",
          }}
        >
          <div
            style={{
              background: "#18181B",
              color: "#FAFAFA",
              padding: "8px 20px",
              borderRadius: "8px",
              fontSize: "18px",
              fontWeight: 600,
              border: "1px solid #27272A",
            }}
          >
            Strict Out-of-Time Partitioning
          </div>
          <div
            style={{
              background: "#18181B",
              color: "#FAFAFA",
              padding: "8px 20px",
              borderRadius: "8px",
              fontSize: "18px",
              fontWeight: 600,
              border: "1px solid #27272A",
            }}
          >
            TreeSHAP Attributions
          </div>
          <div
            style={{
              background: "#18181B",
              color: "#FAFAFA",
              padding: "8px 20px",
              borderRadius: "8px",
              fontSize: "18px",
              fontWeight: 600,
              border: "1px solid #27272A",
            }}
          >
            P10 / P50 / P90 Cones
          </div>
        </div>
      </div>
    ),
    {
      ...size,
    }
  );
}