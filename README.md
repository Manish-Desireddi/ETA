---
title: CascadeETA
colorFrom: gray
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CascadeETA: Non-Linear Delay Propagation & Uncertainty Quantification in Multi-Stage Freight Networks

**Author:** Manish Kumar Desireddi  
**Architecture:** Chained Stage-Cascade LightGBM Quantile Regressor, Kinematic Monotonicity Imputer, Platt-Calibrated SLA Breach Classifier, TreeSHAP Feature Attribution & Next.js Reactive Control Plane.

---

## 1. Problem Formulation & Delay Propagation Mechanics

Predicting Estimated Time of Arrival (ETA) in multi-stage freight transportation is fundamentally non-linear due to compound delay dynamics across interconnected logistics networks. Conventional point-estimate regression approaches predict end-to-end transit duration from initial origin features, treating intermediate waypoints as passive nodes. In reality, an upstream delay can trigger non-linear rollover cliffs ($\alpha_k \gg 1.0$) when shipments miss strict consolidation dispatch windows, rail intermodal departures, terminal tidal gates, or customs operating shifts.

### 1.1 Journey Representation as a Directed Acyclic Graph (DAG)
Each shipment journey $i$ is modeled as an ordered sequence of $K$ discrete stages $\mathcal{S} = \{s_1, \dots, s_K\}$ alternating between **Transit Edges** (drayage, ocean corridors, linehauls) and **Dwell Nodes** (consolidation hubs, customs gates, sorting centers):

- $d_{\text{sched}}^{(k)}$: Scheduled stage duration in hours.
- $d_{\text{act}}^{(k)}$: Realized stage duration in hours.
- $\Delta d^{(k)} = d_{\text{act}}^{(k)} - d_{\text{sched}}^{(k)}$: Stage duration residual shock.
- $\delta^{(k)} = \sum_{j=1}^k \Delta d^{(j)}$: Cumulative delay relative to master schedule.

### 1.2 Delay Propagation Dynamics & Amplification Ratio
Cumulative delay accumulates sequentially across stages:
$$\delta^{(k)} = \delta^{(k-1)} + \Delta d^{(k)}$$

The **Stage Amplification Ratio** $\alpha_k$ is formally defined as:
$$\alpha_k = \frac{\delta^{(k)}}{\delta^{(k-1)}} = 1 + \frac{\Delta d^{(k)}}{\delta^{(k-1)}} \quad (\text{for } \delta^{(k-1)} \neq 0)$$

Decomposing the residual shock $\Delta d^{(k)} = \gamma_k \delta^{(k-1)} + \epsilon^{(k)}$ into linear upstream delay transmission $\gamma_k$ and endogenous disturbance $\epsilon^{(k)}$ reveals three operational propagation regimes:
1. **Absorption ($\alpha_k < 1.0$):** Dwell buffer slack absorbs upstream lateness ($\Delta d^{(k)} < 0$).
2. **Linear Transmission ($\alpha_k = 1.0$):** Lateness transfers to downstream legs without distortion ($\Delta d^{(k)} = 0$).
3. **Compounding Rollover ($\alpha_k > 1.0$):** A marginal upstream delay causes missed shift cutoffs, gate slots, or weekend rollovers, inducing severe compounding delay shocks ($\Delta d^{(k)} > 0$).

### 1.3 Kinematic Monotonicity Imputer
Real-world logistics telemetry suffers from transponder dropouts and missing intermediate gate scans. When an intermediate arrival timestamp $T_{\text{arr}}^{(k)}$ is missing between valid departure scans $T_{\text{dep}}^{(k-1)}$ and $T_{\text{dep}}^{(k)}$, the Kinematic Monotonicity Imputer estimates:
$$\hat{T}_{\text{arr}}^{(k)} = T_{\text{dep}}^{(k-1)} + \left( T_{\text{dep}}^{(k)} - T_{\text{dep}}^{(k-1)} \right) \cdot \frac{\mu_{\text{transit}}^{(k-1 \to k)}}{\mu_{\text{transit}}^{(k-1 \to k)} + \mu_{\text{dwell}}^{(k)}}$$

where $\mu_{\text{transit}}$ is the route empirical mean transit time and $\mu_{\text{dwell}}$ is the node empirical mean processing dwell. Monotonicity bounds enforce $0.20 \le \text{transit\_share} \le 0.85$, mathematically guaranteeing:
$$T_1 \le T_2 \le \dots \le T_K, \quad \text{tagged with } \text{is\_imputed\_flag} = \text{True}$$

---

## 2. Three-Part Output Contract

For every inspection stage $s \in \{1, \dots, K-1\}$, CascadeETA delivers a unified three-part prediction contract:

```
+----------------------------------------------------------------------------------------------------+
|                                    CASCADEETA OUTPUT CONTRACT                                      |
+------------------------------------+--------------------------------+------------------------------+
| 1. Quantile Uncertainty Intervals  | 2. Calibrated SLA Breach Risk  | 3. TreeSHAP Attribution     |
| [P10 <= P50 <= P90]                | P(Breach) in [0.0, 1.0]        | Operational Decomposition    |
| Row-wise monotonic projection      | Platt (sigmoid) calibrated ens.| Sum(phi_i) = Shock - E[Shock]|
| Non-crossing confidence cones      | Risk: NO RISK/LOW/ELEV/CRITICAL| 4 Actionable Root Buckets    |
+------------------------------------+--------------------------------+------------------------------+
```

1. **Quantile Uncertainty Cones ($P_{10} \le P_{50} \le P_{90}$):** Quantile gradient boosted regressors optimizing pinball loss $\mathcal{L}_{\alpha}(y, \hat{y}) = \max(\alpha(y - \hat{y}), (\alpha - 1)(y - \hat{y}))$ with monotonic isotonic sorting preventing quantile crossing.
2. **Calibrated SLA Breach Probability:** Destination delivery breach probability calibrated via Platt (sigmoid) calibrated ensemble, with dynamic allowances conditioned on shipment-specific SLA targets.
3. **Four-Bucket TreeSHAP Feature Attribution:**
   - **Upstream Inherited Delay ($\phi_{\text{upstream}}$):** Accumulated delay $\delta^{(s)}$, delay velocity, schedule slack ratio.
   - **Hub Queue Congestion ($\phi_{\text{congestion}}$):** Rolling 24h arrival density, queue utilization $\rho$, Little's law proxy.
   - **Customs & Schedule Cutoffs ($\phi_{\text{cutoff}}$):** Cyclical arrival hour, weekend arrival indicators, hours to next dispatch cutoff.
   - **Route Resistance Dynamics ($\phi_{\text{route}}$):** Corridor detour factors, route historical delay rate, carrier reliability score.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph DataLayer ["Data & Telemetry Layer (DuckDB + Polars)"]
        Raw["Real Telemetry (Delhivery Logistics Dataset)"]
        Adapter["ColumnMappingConfig Dynamic Schema Adapter"]
        Pipeline["Multi-Stage Pipeline (K = 2M - 1 Topology Engine)"]
        Imputer["Kinematic Monotonicity Imputer (T1 <= T2 <= ... <= TK)"]
        DB[(DuckDB Database: data/eta.duckdb)]
        
        Raw --> Adapter --> Pipeline --> Imputer --> DB
    end

    subgraph MLLayer ["Sequential Chained Stage-Cascade ML Engine"]
        Splitter["Chronological Out-of-Time Train/Test Split (80/20)"]
        FeatureEng["Four-Tier Dynamic Feature Extractor"]
        StageCascade["Chained Stage-Cascade LightGBM (P10, P50, P90)"]
        PlattCalib["Platt-Calibrated SLA Breach Classifier"]
        TreeSHAP["TreeSHAP Attribution Explainer"]
        Artifacts[("data/models/*.joblib Persistence")]

        DB --> Splitter --> FeatureEng --> StageCascade --> Artifacts
        FeatureEng --> PlattCalib --> Artifacts
        StageCascade --> TreeSHAP --> Artifacts
    end

    subgraph ServiceLayer ["FastAPI Simulation & Orchestration Backend"]
        FastAPI["FastAPI High-Performance Engine (Port 8080)"]
        Concurrency["Thread-Safe DuckDB Read-Only Concurrency"]
        Endpoints["REST API (/shipments, /cascade, /simulate, /api/health)"]
        Simulator["Counterfactual What-If Simulator (+/- Dwell, Congestion, Speed)"]

        Artifacts --> FastAPI
        DB --> Concurrency --> FastAPI
        FastAPI --> Endpoints
        Endpoints --> Simulator
    end

    subgraph PresentationLayer ["Next.js Presentation Control Plane"]
        Next["Next.js 15 App Router + Tailwind CSS (Port 3000 / Failover 3030)"]
        Monochrome["Architectural Monochrome Design System (WCAG AAA)"]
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

## 4. Empirical Evaluation & Benchmarks

Benchmarked across 250 authentic multi-stage journeys (1,576 discrete stages; 200 train, 50 held-out out-of-time test journeys) derived from the verified Delhivery Logistics Telemetry Dataset (`ranitsarkar01/delhivery-dataset`) and Open Source Routing Machine (OSRM):

| Inspection Horizon | Model Architecture | MAE (hours) | RMSE (hours) | Pinball $P_{10}$ | Pinball $P_{50}$ | Pinball $P_{90}$ | 80% Coverage | Asym. Cost ($2\times$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Horizon 1 (Origin Departure)** | Baseline 1 (Constant-Offset Heuristic) | 3.603 | 4.669 | — | — | — | — | 5.088 |
| | Baseline 2 (Flat Monolithic LightGBM) | 1.950 | 2.683 | — | — | — | — | 2.555 |
| | **Chained Stage-Cascade (Ours)** | **1.318** | **2.027** | 0.327 | 0.659 | 0.400 | **88.0%** | **1.920** |
| **Horizon 2 (Consolidation Dwell)** | Baseline 1 (Constant-Offset Heuristic) | 2.991 | 4.050 | — | — | — | — | 4.277 |
| | Baseline 2 (Flat Monolithic LightGBM) | 1.867 | 2.652 | — | — | — | — | 2.473 |
| | **Chained Stage-Cascade (Ours)** | **1.237** | **1.859** | 0.278 | 0.619 | 0.319 | **88.0%** | **1.782** |
| **Horizon 3 (Mid-Corridor Linehaul)** | Baseline 1 (Constant-Offset Heuristic) | 2.334 | 3.199 | — | — | — | — | 3.282 |
| | Baseline 2 (Flat Monolithic LightGBM) | 1.728 | 2.296 | — | — | — | — | 2.172 |
| | **Chained Stage-Cascade (Ours)** | **0.946** | **1.525** | 0.215 | 0.473 | 0.227 | **86.0%** | **1.338** |

### Benchmark Highlights:
- **Horizon Dominance:** The Chained Stage-Cascade strictly outperforms baseline models across all evaluated horizons on MAE, RMSE, and Asymmetric Operational Cost.
- **Stage 1 Error Reduction:** At Horizon 1, our model achieves an MAE of **1.318h** (vs 1.950h for Baseline 2, 3.603h for Baseline 1) and RMSE of **2.027h** (vs 2.683h for Baseline 2).
- **Asymmetric Operational Advantage:** Across Horizons 1, 2, and 3, late arrivals are penalized at a $2\times$ cost factor, yielding reduced operational cost penalties (1.920 vs 2.555 at Stage 1; 1.782 vs 2.473 at Stage 2; 1.338 vs 2.172 at Stage 3).
- **Destination SLA Breach Classifier:**
  - **Horizon 1:** ROC-AUC: **0.991**, PR-AUC: **0.983**, F1-Score: **0.850**, Brier: **0.090**
  - **Horizon 2:** ROC-AUC: **0.979**, PR-AUC: **0.959**, F1-Score: **0.850**, Brier: **0.087**
  - **Horizon 3:** ROC-AUC: **0.984**, PR-AUC: **0.971**, F1-Score: **0.829**, Brier: **0.080**
  - **Overall Test Set:** ROC-AUC: **0.984**, PR-AUC: **0.969**, F1-Score: **0.843**, Brier: **0.086**

---

## 5. Quickstart Guide

### 5.1 Prerequisites
- Python 3.10+
- Node.js 18+ and npm 9+

### 5.2 Environment Setup
```bash
# Clone the repository
git clone https://github.com/manishkumar/cascade-eta.git
cd cascade-eta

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
# Ingest raw telemetry, execute kinematic imputation, build DuckDB database
python -m src.data.pipeline --target-journeys 250

# Train Chained Stage-Cascade models, generate benchmarks, persist .joblib artifacts
python -m src.models.evaluate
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
# Run pytest verification suite (all 33 tests)
python -m pytest tests/ -v
```

---

## 6. Project Layout

```
.
├── README.md                           # Master Project Documentation & Quickstart
├── requirements.txt                    # Python Production & ML Dependencies
├── .env                                # Tracked Environment Configuration
├── .env.example                        # Template Environment Variables
├── data/
│   ├── eta.duckdb                      # DuckDB Time-Series Telemetry Store
│   └── models/                         # Persisted .joblib ML Artifacts
├── docs/
│   ├── spec.md                         # Technical System Specification & Output Contract
│   ├── architecture.md                 # System Architecture & Layer Decomposition
│   └── report/
│       ├── technical_report.tex        # 3-Page Two-Column LaTeX Paper
│       ├── technical_report.md         # Markdown Synchronization of Report
│       └── benchmark_metrics.json      # Machine-Readable Benchmark Results
├── frontend/                           # Next.js 15 Presentation Control Plane
│   ├── scripts/
│   │   └── start-frontend.mjs          # Port 3000 to 3030 Auto-Failover Starter
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx                # Main Interactive Workspace
│   │   │   └── layout.tsx              # WCAG AAA Root Layout & Theme
│   │   ├── components/
│   │   │   ├── CascadeTimelineDAG.tsx  # Dynamic Multi-Stage Timeline & Cones
│   │   │   ├── CohortExplorer.tsx      # Cohort Filter Table (Carrier, Status)
│   │   │   └── WhatIfSimulator.tsx     # Counterfactual Sliders & TreeSHAP
│   │   └── lib/
│   │       ├── api.ts                  # Guarded apiFetch & HTML Proxy Interceptor
│   │       └── formatters.ts           # Semantic Precision Formatters
│   ├── package.json
│   └── postcss.config.mjs
├── src/                                # Core Python Engine
│   ├── config.py                       # Centralized Zero-Fallback Environment Settings
│   ├── api/                            # FastAPI Simulation Service
│   │   ├── main.py                     # API Routes & Lifespan Hooks
│   │   ├── schemas.py                  # Pydantic v2 Request/Response Contracts
│   │   └── service.py                  # Thread-Safe DuckDB Service & Telemetry
│   ├── data/                           # Data Pipeline & Feature Engineering
│   │   ├── features.py                 # 4-Tier Dynamic Feature Extractor
│   │   ├── imputer.py                  # Kinematic Monotonicity Imputer
│   │   ├── pipeline.py                 # Dynamic Multi-Stage Schema Pipeline
│   │   └── schema.py                   # DuckDB DDL & Safe Thread Connections
│   └── models/                         # ML Model Architectures
│       ├── baselines.py                # Constant-Offset & Monolithic Baselines
│       ├── cascade.py                  # Chained Stage-Cascade LightGBM Regressor
│       ├── evaluate.py                 # Multi-Horizon Evaluation & Benchmark Runner
│       └── split.py                    # Chronological Out-of-Time Partitioner
└── tests/
    └── test_pipeline_and_models.py     # End-to-End Automated Test Suite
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

### 7.2 Next.js Frontend on Vercel
1. Import the repository into [Vercel](https://vercel.com/new).
2. Set the **Root Directory** to `frontend`.
3. Set the required production environment variables:
   - `BACKEND_URL`: `https://<your-space-name>.hf.space` (used for Next.js server-side `/api/*` rewrites and SSR).
   - `NEXT_PUBLIC_BACKEND_URL`: `https://<your-space-name>.hf.space` (used for client-side direct calls and CSP `connect-src`).
   - `NEXT_PUBLIC_APP_URL`: `https://<your-vercel-domain>.vercel.app` (used for canonical telemetry and metadata).
4. Deploy. The Next.js control plane will compile with zero warnings, proxying API requests through the guarded client with WCAG AAA accessibility.

---

## 8. License & Attribution

Authored and engineered by **Manish Kumar Desireddi**. Released under the MIT License.