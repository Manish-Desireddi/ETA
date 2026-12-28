# CascadeETA: Non-Linear Delay Propagation & Uncertainty Quantification in Multi-Stage Freight Networks

[![CI](https://github.com/Manish-Desireddi/ETA/actions/workflows/ci.yml/badge.svg)](https://github.com/Manish-Desireddi/ETA/actions/workflows/ci.yml)

- **Author:** Manish Kumar Desireddi
- **Architecture:** Chained Stage-Cascade LightGBM Quantile Regressor, Scan-Level Label Reconstruction, Calibrated Late-Arrival Risk, TreeSHAP Feature Attribution & Next.js Reactive Control Plane.

---

## 1. Problem Formulation & Delay Propagation Mechanics

Predicting Estimated Time of Arrival (ETA) in multi-stage freight transportation is fundamentally non-linear due to compound delay dynamics across interconnected logistics networks. Conventional point-estimate regression approaches predict end-to-end transit duration from initial origin features, treating intermediate waypoints as passive nodes. In reality, an upstream delay can trigger non-linear rollover cliffs ($`\alpha_k \gg 1.0`$) when trucks miss a dispatch window, arrive after a shift change, or queue at a busy hub.

### 1.1 Journey Representation as a Directed Acyclic Graph (DAG)
Each shipment journey $`i`$ is modeled as an ordered sequence of $`K`$ discrete stages $`\mathcal{S} = \{s_1, \dots, s_K\}`$ alternating between **Transit Edges** (truck legs between hubs) and **Dwell Nodes** (sorting and consolidation hubs):

- $`d_{\text{sched}}^{(k)}`$: Scheduled stage duration in hours.
- $`d_{\text{act}}^{(k)}`$: Realized stage duration in hours.
- $`\Delta d^{(k)} = d_{\text{act}}^{(k)} - d_{\text{sched}}^{(k)}`$: Stage duration residual shock.
- $`\delta^{(k)} = \sum_{j=1}^k \Delta d^{(j)}`$: Cumulative delay relative to master schedule.

### 1.2 Delay Propagation Dynamics & Amplification Ratio
Cumulative delay accumulates sequentially across stages:

```math
\delta^{(k)} = \delta^{(k-1)} + \Delta d^{(k)}
```

The **Stage Amplification Ratio** $`\alpha_k`$ is formally defined as:

```math
\alpha_k = \frac{\delta^{(k)}}{\delta^{(k-1)}} = 1 + \frac{\Delta d^{(k)}}{\delta^{(k-1)}} \quad (\text{for } \delta^{(k-1)} \neq 0)
```

Decomposing the residual shock $`\Delta d^{(k)} = \gamma_k \delta^{(k-1)} + \epsilon^{(k)}`$ into linear upstream delay transmission $`\gamma_k`$ and endogenous disturbance $`\epsilon^{(k)}`$ reveals three operational propagation regimes:

1. **Absorption** ($`\alpha_k < 1.0`$): Dwell buffer slack absorbs upstream lateness ($`\Delta d^{(k)} < 0`$).
2. **Linear Transmission** ($`\alpha_k = 1.0`$): Lateness transfers to downstream legs without distortion ($`\Delta d^{(k)} = 0`$).
3. **Compounding Rollover** ($`\alpha_k > 1.0`$): A marginal upstream delay causes a missed departure or gate slot, inducing severe compounding delay shocks ($`\Delta d^{(k)} > 0`$).

### 1.3 Labels From Observed Scans

Every row of a leg in the feed carries a cutoff scan and the remaining transit time. Adding the two gives the same arrival time on every row of a leg, to within one minute, for all 26,369 legs, and the earliest cutoff scan is the departure. Transit time and hub dwell are therefore observed. No stage is imputed.

- **Journeys:** 2,350 trips with at least three legs and an unbroken chain of hubs (15,648 stages). Trips with a gap in the chain are excluded. Round trips are included.
- **Typical duration:** the feed has no published schedule. Each leg and hub stop is planned at the median of its own earlier trips, as known when the trip departed. With fewer than five earlier trips it falls back to OSRM driving time scaled by the median pace for that vehicle type and distance.
- **Late:** the feed has no contractual SLA. A trip is late when it overruns its typical duration by more than the 80th percentile of training trips.
- **Replay clock:** the workspace is frozen at 3 Oct 2018, 04:26 IST. Status, and the furthest stage a forecast can start from, follow from that instant, so a truck on the road never exposes its outcome.
- **Time zone:** scan times are treated as Indian local time.

---

## 2. Three-Part Output Contract

For every inspection stage $`s \in \{1, \dots, K-1\}`$, CascadeETA delivers a unified three-part prediction contract:

| 1. Quantile uncertainty intervals | 2. Calibrated SLA breach risk | 3. TreeSHAP attribution |
| :--- | :--- | :--- |
| P10 ≤ P50 ≤ P90, row-wise monotonic projection | P(breach) in [0, 1], from out-of-fold errors | Sum of φ equals shock minus expected shock |
| Non-crossing confidence cones | Risk tier: No risk / Low / Elevated / Critical | Four actionable root-cause buckets |

1. **Quantile Uncertainty Cones** ($`P_{10} \le P_{50} \le P_{90}`$): The arrival interval comes from a trip-level model and accounts for time already spent in the running stage. Stage cones come from quantile gradient boosted regressors optimizing pinball loss $`\mathcal{L}_{\alpha}(y, \hat{y}) = \max(\alpha(y - \hat{y}), (\alpha - 1)(y - \hat{y}))`$ with monotonic isotonic sorting preventing quantile crossing.
2. **Calibrated SLA Breach Probability:** Share of the trip model's historical errors, still possible given the elapsed time, that would end past the shipment's lateness allowance.
3. **Four-Bucket TreeSHAP Feature Attribution:**
   - **Upstream Inherited Delay** ($`\phi_{\text{upstream}}`$): Accumulated delay $`\delta^{(s)}`$, delay velocity, schedule slack ratio.
   - **Hub Queue Congestion** ($`\phi_{\text{congestion}}`$): Rolling 24h arrival density, queue utilization $`\rho`$, Little's law proxy.
   - **Dispatch Timing** ($`\phi_{\text{cutoff}}`$): Cyclical arrival hour, weekend arrival indicators, wait for the next wave of departures.
   - **Route Resistance Dynamics** ($`\phi_{\text{route}}`$): Corridor detour factors, route historical delay rate, carrier reliability score.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph DataLayer ["Data & Telemetry Layer (DuckDB + Polars)"]
        Raw["Real Telemetry (Delhivery Logistics Dataset)"]
        Pipeline["Departure and Arrival Scans per Leg (K = 2M - 1 Stages)"]
        Plan["Typical Durations From Earlier Trips"]
        DB[("DuckDB Database: data/eta.duckdb")]
        
        Raw --> Pipeline --> Plan --> DB
    end

    subgraph MLLayer ["Sequential Chained Stage-Cascade ML Engine"]
        Splitter["Split at One Instant: Arrived Before / Departed After"]
        FeatureEng["Four-Tier Dynamic Feature Extractor"]
        StageCascade["Chained Stage-Cascade LightGBM (P10, P50, P90)"]
        TripModel["Trip Arrival LightGBM (Headline ETA, Interval, Late Risk)"]
        TreeSHAP["TreeSHAP Attribution Explainer"]
        Artifacts[("data/models/*.joblib Persistence")]

        DB --> Splitter --> FeatureEng --> StageCascade --> Artifacts
        FeatureEng --> TripModel --> Artifacts
        TripModel -->|"stage totals fitted to trip ETA"| StageCascade
        StageCascade --> TreeSHAP --> Artifacts
    end

    subgraph ServiceLayer ["FastAPI Simulation & Orchestration Backend"]
        FastAPI["FastAPI High-Performance Engine (Port 8080)"]
        Concurrency["Thread-Safe DuckDB Read-Only Concurrency"]
        Endpoints["REST API (/shipments, /cascade, /simulate, /api/health)"]
        Simulator["Counterfactual What-If Simulator (Hub Time, Speed; Hub Load via API)"]

        Artifacts --> FastAPI
        DB --> Concurrency --> FastAPI
        FastAPI --> Endpoints
        Endpoints --> Simulator
    end

    subgraph PresentationLayer ["Next.js Presentation Control Plane"]
        Next["Next.js 15 App Router + Tailwind CSS (Port 3000 / Failover 3030)"]
        Monochrome["Monochrome design system with light and dark themes"]
        SafeFetch["Guarded apiFetch (HTML 502/504 Reverse Proxy Defense)"]
        HeaderTelemetry["Dynamic Live Header Telemetry (DuckDB Counts, Brier Score)"]
        CohortView["Cohort Explorer with Dynamic Carrier & Status Filters"]
        CascadeDAG["Interactive Cascade Timeline DAG & Horizon Cones"]
        CounterfactualUI["What-If Scenario Simulator & Synchronized TreeSHAP"]

        Endpoints --> SafeFetch --> Next
        Next --> HeaderTelemetry
        Next --> CohortView
        Next --> CascadeDAG
        Next --> CounterfactualUI
    end
```

---

## 4. Results

Scored on 470 trips that departed after the training cutoff, against the observed final arrival scan. Errors are ETA errors in hours.

The served forecast is one trip-level LightGBM for the headline ETA, interval and late risk. The cascade supplies the split across stages, adjusted so the stages add up to that ETA.

| Forecast made | Typical plan | Stage-mean heuristic | Cascade alone | Served forecast | Served 95% CI | Median error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| After stage 1 | 1.04 | 1.27 | 0.94 | **0.91** | 0.78 to 1.04 | 0.47 |
| After stage 2 | 0.96 | 1.20 | 0.91 | **0.86** | 0.74 to 0.99 | 0.47 |
| After stage 3 | 0.93 | 1.18 | 0.87 | **0.83** | 0.71 to 0.96 | 0.43 |
| After stage 4 | 0.83 | 1.10 | 0.79 | **0.77** | 0.65 to 0.91 | 0.36 |

| Forecast made | 80% interval coverage | Interval width (h) | Late-risk AUC | Brier | Brier of base rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| After stage 1 | 83% | 2.8 | 0.85 | 0.082 | 0.122 |
| After stage 2 | 82% | 2.7 | 0.86 | 0.080 | 0.122 |
| After stage 3 | 82% | 2.6 | 0.87 | 0.075 | 0.122 |
| After stage 4 | 82% | 2.4 | 0.88 | 0.074 | 0.122 |

- **Against the plan:** the served forecast cuts MAE by 12% after stage 1 and 7% after stage 4. Most of the accuracy comes from planning each leg on its own history.
- **Against the cascade alone:** lower error at every stage. The gap is statistically clear after stage 2 only. Fitting the stages to the trip total also lowers the error of the individual stages slightly.
- **Late risk:** AUC 0.86 overall and 0.81 when trips already past the threshold are excluded.

| Forecast made | Served minus cascade, MAE (h) | 95% CI | Error per stage: cascade | Error per stage: served |
| :--- | ---: | ---: | ---: | ---: |
| After stage 1 | -0.028 | -0.09 to 0.02 | 0.334 | 0.332 |
| After stage 2 | -0.046 | -0.10 to -0.00 | 0.360 | 0.357 |
| After stage 3 | -0.042 | -0.09 to 0.00 | 0.420 | 0.410 |
| After stage 4 | -0.014 | -0.05 to 0.02 | 0.519 | 0.514 |

### Forecasts for trucks on the road

A forecast made at the last scan goes stale while the next stage runs. The served forecast drops the past errors that the wait has already ruled out, so the ETA moves later as a stage overruns. Each test trip is scored once an hour while a stage is running, which weights long stages more heavily.

| Hourly snapshots while a stage runs | Forecasts | MAE ignoring the wait | MAE served | Median error | 80% interval coverage | ETAs already past if the wait is ignored |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 2,508 | 1.49 | **1.23** | 0.72 | 82% | 8% |
| Stage already over its typical time | 540 | 3.12 | **1.75** | 0.90 | 78% | 33% |

The interval gets extra width here, measured on held-out training trips: ruling errors out assumes later stages run to plan, but trips often win time back.

### Backtest

Each row rebuilds the plan, thresholds, priors and models using only trips that had arrived by that cutoff.

| Trained on trips arrived by | Train / test trips | Served MAE (h), stages 1 to 4 | Cascade alone (h) | Plan (h) | Coverage | Live MAE / coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018-09-22 03:58 | 1,050 / 354 | 1.34 / 1.27 / 1.16 / 1.04 | 1.33 / 1.30 / 1.15 / 1.05 | 1.47 / 1.39 / 1.25 / 1.11 | 77% / 79% / 82% / 85% | 1.83 / 85% |
| 2018-09-25 22:05 | 1,487 / 353 | 1.06 / 0.97 / 0.92 / 0.91 | 1.11 / 1.06 / 0.98 / 0.99 | 1.23 / 1.15 / 1.06 / 1.02 | 81% / 83% / 81% / 81% | 1.25 / 83% |
| 2018-09-28 23:47 (headline) | 1,840 / 470 | 0.91 / 0.86 / 0.83 / 0.77 | 0.94 / 0.91 / 0.87 / 0.79 | 1.04 / 0.96 / 0.93 / 0.83 | 83% / 82% / 82% / 82% | 1.23 / 82% |

### Late-risk calibration

| Predicted late risk | Forecasts | Mean predicted | Observed late |
| :--- | ---: | ---: | ---: |
| 0% to 10% | 1,103 | 5% | 3% |
| 10% to 30% | 488 | 17% | 14% |
| 30% to 60% | 159 | 42% | 38% |
| 60% to 80% | 48 | 69% | 52% |
| 80% to 100% | 82 | 94% | 96% |

### Where forecasts are weaker

| Trips | Test trips | MAE (h) | 80% interval coverage | Observed late | Mean predicted late |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Up to 4 typical hours | 73 | 0.42 | 83% | 20% | 24% |
| 4 to 8 hours | 218 | 0.82 | 84% | 18% | 19% |
| 8 to 16 hours | 116 | 0.98 | 81% | 9% | 11% |
| Over 16 hours | 63 | 1.16 | 80% | 3% | 8% |
| New route | 58 | 1.06 | 77% | 36% | 30% |
| Known route | 412 | 0.81 | 83% | 11% | 15% |

Interval width is calibrated separately for each trip length on held-out training trips. New routes have no past trips in training; their error was also higher in both backtests, so the workspace marks them.

### Alert levels

| Alert at late risk of | Late trips caught | Alerts that were right |
| :--- | ---: | ---: |
| 20% | 73% | 45% |
| 30% | 62% | 57% |
| 45% | 48% | 69% |
| 60% | 39% | 80% |

Users choose the level in the alerts panel; it starts at 30%. Shares count one forecast after each of the first four stages.

### Simulator effects

Speed and extra dwell are arithmetic: half the speed doubles the driving time left. The other two effects are measured on completed training trips by comparing visits to the same hub, or runs of the same leg, at the same hour of day.

| Effect | Estimate | 95% range | Stages |
| :--- | ---: | ---: | ---: |
| Hub stop when the 24 h load doubles | +2.1 min | -0.3 to +4.5 | 4,906 |
| Hub stop per hour of inherited delay | -0.6 min | -2.4 to +1.3 | 4,906 |
| Leg per hour of inherited delay | -1.9 min | -5.4 to +1.7 | 4,763 |

All three ranges include zero. In this feed a busy day at a hub barely lengthens a stop, and a delay is carried to the end of the trip almost unchanged. The simulator uses these estimates and shows the hub-load range with each result. They describe past trips and are not results of controlled tests.

### Hub positions on the map

The feed has no coordinates. Positions in `data/hub_locations.csv` come from GeoNames, matched by the postcode in the hub code or the city in its name, then checked against 2,557 road distances in the feed. 987 of the 1,040 hubs shown are placed and 53 are left out because nothing matched or the match was impossible. Positions are approximate, are used only for drawing, and never reach the model. To rebuild them, download [IN.zip](https://download.geonames.org/export/zip/IN.zip) and run `python -m src.data.locate_hubs IN.zip`, then the pipeline.

### Method

- **Split:** training trips had arrived by the cutoff and test trips departed after it. The 40 trips on the road at the cutoff are in neither set.
- **Leg and hub history:** past overruns are read as of the forecast time, so an outcome is invisible until it has happened.
- **Route and vehicle priors:** out-of-fold for training trips.
- **Dispatch timing:** hubs send out most trucks between 01:00 and 05:00 and run through the weekend, so the wait for the next departures is learned from training departures, not from fixed cutoff hours.
- **Hub load:** counts every truck in the feed, not only the modelled trips.
- **Rollout-aware training:** later stages are trained on predicted upstream state, which is what they see at inference.
- **Intervals and late risk:** both are read from the out-of-fold errors of the trip model, scaled by its predicted P10 to P90 width and a factor for the trip's length. While a stage is running the interval also gets a margin fitted on hourly looks at held-out training trips.
- **Tuning:** sharing one trip model across stages, the interval scaling, the handling of elapsed time, the margin on live intervals and dropping the separate late-risk classifier were all chosen on a chronological split inside the training window. So were the weights of the cascade's central estimate. The definition of "typical duration" was revised after seeing headline test results, so treat small differences between versions with care.

**Known limits:** the feed covers 24 days, so there is no seasonality. Simulator effects are averages over past trips, not results of controlled tests.

---

## 5. Quickstart Guide

### 5.1 Prerequisites
- Python 3.12+ (the pinned packages need it)
- Node.js 20+ and npm 9+

### 5.2 Environment Setup
```bash
# Clone the repository
git clone https://github.com/Manish-Desireddi/ETA.git
cd ETA

# Create and activate Python virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

### 5.3 Data Pipeline & Model Training
```bash
# Rebuild labels from the raw scans (about 10 s)
python -m src.data.pipeline

# Train Chained Stage-Cascade models, generate benchmarks, persist .joblib artifacts
python -m src.models.evaluate              # train and score
python -m src.models.evaluate --backtest   # also score two earlier cutoffs (about 3 min)
```

### 5.4 Starting FastAPI Simulation Backend
```bash
# Start backend server on port 8080 (configured via BACKEND_PORT=8080 in .env)
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload
```
API Documentation is accessible at `http://localhost:8080/docs`.

### 5.5 Starting Next.js Presentation Dashboard
```bash
# In a separate terminal:
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` to interact with the CascadeETA Control Plane (Next.js automatically proxies `/api/*` to the backend on port 8080).

### 5.6 Automated Test Suite
```bash
# Backend and model tests
python -m pytest tests/ -v

# UI tests in a real browser; starts both servers itself and uses your installed Chrome
cd frontend && npm run build && npm run test:ui
```

Every push to `main` and every pull request runs the full suite against the raw feed, the frontend type check and production build, an `npm audit` for high-severity issues, browser tests of the dashboard against the real API, and a Docker build that must start and return a live forecast under Render's free-plan limits (`.github/workflows/ci.yml`). Every six hours, or when started by hand, `live-check.yml` confirms that the live site is healthy, runs the latest commit and can forecast, explain and simulate a trip. GitHub emails the repository owner when a run fails. It is not started by a push, so that Render can be set to deploy only after a commit's checks pass.

---

## 6. Project Layout

```
.
├── README.md                           # Master Project Documentation & Quickstart
├── requirements.txt                    # Python Production & ML Dependencies
├── .env                                # Local Environment Configuration
├── .env.example                        # Template Environment Variables
├── LICENSE                             # MIT License
├── .github/workflows/ci.yml            # Tests, Frontend Build, Docker Smoke Test
├── .github/workflows/live-check.yml    # Six-Hourly Check of the Live Site
├── Dockerfile                          # Hugging Face Spaces Container Image
├── data/
│   ├── eta.duckdb                      # DuckDB Time-Series Telemetry Store
│   └── models/                         # Persisted .joblib ML Artifacts
├── docs/
│   ├── spec.md                         # Technical System Specification & Output Contract
│   ├── architecture.md                 # System Architecture & Layer Decomposition
│   └── report/
│       ├── technical_report.md         # Markdown Synchronization of Report
│       └── benchmark_metrics.json      # Machine-Readable Benchmark Results
├── frontend/                           # Next.js 15 Presentation Control Plane
│   ├── e2e/                            # Browser Tests (Playwright)
│   ├── scripts/
│   │   └── start-frontend.mjs          # Port 3000 to 3030 Auto-Failover Starter
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx                # Main Interactive Workspace
│   │   │   └── layout.tsx              # Root Layout & Theme Tokens
│   │   ├── components/
│   │   │   ├── AlertsMenu.tsx          # Trips Likely Late or Stuck
│   │   │   ├── CascadeTimelineDAG.tsx  # Dynamic Multi-Stage Timeline & Cones
│   │   │   ├── CohortExplorer.tsx      # Cohort List (Risk Sort, Carrier, Status)
│   │   │   ├── CookieConsentBanner.tsx # Consent Banner
│   │   │   ├── RouteMap.tsx            # Trip Route & Live Trucks Map
│   │   │   ├── ShapWaterfallPanel.tsx  # TreeSHAP Diverging-Bar Attribution
│   │   │   ├── StateBanner.tsx         # Status Banners & Simulation Toast
│   │   │   └── WhatIfSimulator.tsx     # Counterfactual Sliders & Baseline vs Scenario
│   │   └── lib/
│   │       ├── api.ts                  # Guarded apiFetch & HTML Proxy Interceptor
│   │       ├── export.ts               # CSV Export of the Listed Shipments
│   │       ├── formatters.ts           # Semantic Precision Formatters
│   │       └── telemetry.ts            # Client Telemetry Helpers
│   ├── package.json
│   └── postcss.config.mjs
├── src/                                # Core Python Engine
│   ├── config.py                       # Centralized Zero-Fallback Environment Settings
│   ├── api/                            # FastAPI Simulation Service
│   │   ├── access.py                   # API Key, Rate Limits, Metrics, Failure Logging
│   │   ├── main.py                     # API Routes & Lifespan Hooks
│   │   ├── schemas.py                  # Pydantic v2 Request/Response Contracts
│   │   └── service.py                  # Thread-Safe DuckDB Service & Telemetry
│   ├── data/                           # Data Pipeline & Feature Engineering
│   │   ├── download_raw.py             # Raw Dataset Fetcher
│   │   ├── features.py                 # 4-Tier Dynamic Feature Extractor
│   │   ├── locate_hubs.py              # Approximate Hub Positions for the Map
│   │   ├── imputer.py                  # Fallback for Feeds Without Arrival Scans (Unused Here)
│   │   ├── pipeline.py                 # Scan-Level Labels, Typical Durations, Replay Clock
│   │   └── schema.py                   # DuckDB DDL & Safe Thread Connections
│   └── models/                         # ML Model Architectures
│       ├── baselines.py                # Stage-Mean Heuristic
│       ├── arrival.py                  # Trip Arrival Model & Stage Reconciliation
│       ├── cascade.py                  # Chained Stage-Cascade LightGBM Regressor
│       ├── evaluate.py                 # Multi-Horizon Evaluation & Benchmark Runner
│       ├── explainer.py                # TreeSHAP Four-Bucket Attribution
│       ├── risk.py                     # Late Probability & Risk Tiers
│       ├── scenario.py                 # Measured What-If Effects
│       ├── train.py                    # Shared Training Path
│       └── split.py                    # Out-of-Time Split at One Instant
└── tests/
    ├── conftest.py                     # Shared Fixtures
    ├── test_access.py                  # Key, Rate Limit, Metrics & Health Tests
    ├── test_api.py                     # API Contract Tests
    └── test_pipeline_and_models.py     # Pipeline & Model Tests
```

---

## 7. Cloud Deployment Guide

### 7.1 FastAPI Backend on Hugging Face Spaces (Docker SDK)
The repository is pre-configured for deployment on Hugging Face Spaces using the Docker SDK:
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space), select **Docker** as the SDK, and choose **Blank**.
2. Push this repository to your Space:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<your-space-name>
   git push space main
   ```
3. The container builds via the root `Dockerfile` (Python 3.12-slim, non-root user `uid=1000`, port `7860`, with OpenMP runtime `libgomp1`) and serves the FastAPI simulation backend with live health checks at `GET /health` and `GET /api/health`.
4. In Space or Cloud settings, configure:
   - `CORS_ALLOWED_ORIGINS`: `https://<your-vercel-domain>.vercel.app,http://localhost:3000` to authorize requests from your Vercel deployment.

### 7.2 FastAPI Backend on Render
Create a Python web service from this repository with:
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **`PYTHON_VERSION`:** `3.12.16`. The variable overrides `.python-version`, and the pinned packages do not install on 3.11.
- **`CORS_ALLOWED_ORIGINS`:** your Vercel domain.

A free instance (512 MB, 0.15 CPU) sleeps when idle and takes about a minute to start. The dashboard shows a notice while it starts and loads by itself. Many wake-ups in a short time can make Render answer `429`; opening the service URL in a browser clears that.

### 7.3 Next.js Frontend on Vercel
1. Import the repository into [Vercel](https://vercel.com/new).
2. Set the **Root Directory** to `frontend`.
3. Set the required production environment variables:
   - `BACKEND_URL`: the backend URL from 7.1 or 7.2 (used for Next.js server-side `/api/*` rewrites and SSR).
   - `NEXT_PUBLIC_BACKEND_URL`: the same URL (used for client-side direct calls and CSP `connect-src`).
   - `NEXT_PUBLIC_APP_URL`: `https://<your-vercel-domain>.vercel.app` (used for canonical telemetry and metadata).
4. Deploy. The Next.js control plane proxies API requests through the guarded client with the guarded API client.
5. For later pushes, either connect the repository in Vercel, or let CI deploy. The `deploy` job in `.github/workflows/ci.yml` publishes `main` once every other job passes. It needs a `VERCEL_TOKEN` repository secret, and `VERCEL_ORG_ID` and `VERCEL_PROJECT_ID` in the workflow set to your own project. Use one or the other, or each push deploys twice.

### 7.4 Access Control
- **API key (optional):** set `API_KEY` on the backend and the same value as `BACKEND_API_KEY` on Vercel. Direct calls then need an `X-API-Key` header. The dashboard keeps working because its server adds the key, which never reaches the browser. Without `API_KEY` the API is open, and it logs a warning at startup. Set the Vercel value and redeploy Vercel first, so the dashboard never loses access.
- **Rate limits:** each client gets `RATE_LIMIT_PER_MINUTE` requests (240) and `SIMULATE_LIMIT_PER_MINUTE` simulations (60), with bursts of a quarter of that. All clients together get five times the request limit. Refused calls get `429` with `Retry-After`. `0` turns a limit off. Counters live in memory, so run one worker.
- **Client address:** with a key, limits use the address reported by the dashboard's server. Without one, they use a forwarded header that a determined caller can vary, and only the shared limit holds.
- `/health` and `/api/health` need no key and are not limited.

### 7.5 Monitoring
- **Health:** `/api/health` runs a real forecast and returns `503` with `DEGRADED` if it fails. It also reports the deployed commit and uptime.
- **Metrics:** `/metrics` serves request counts, latency by route and refused calls in Prometheus format. It needs the key when one is set.
- **Logs:** every response has an `X-Request-ID`. Errors and requests over 2 seconds are logged with it. `DEBUG=1` or `LOG_LEVEL=DEBUG` logs every request.

---

## 8. License & Attribution

Authored and engineered by **Manish Kumar Desireddi**. The code is released under the [MIT License](LICENSE). The licence does not cover the Delhivery trip data in `data/`, which belongs to its publisher. Hub positions in `data/hub_locations.csv` are derived from [GeoNames](https://www.geonames.org) postcode data, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
