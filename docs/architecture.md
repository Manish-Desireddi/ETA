# CascadeETA Architecture Design: Multi-Stage Delay Propagation System

**Author & System Architect:** Manish Kumar Desireddi  
**System Name:** CascadeETA  

```mermaid
flowchart TD
    subgraph DataLayer ["Data & Telemetry Layer"]
        RAW["Real-World Telemetry Ingestion\n(Delhivery Logistics Dataset & OSRM)"]
        PLAN["Scan-Level Labels\n(departure, arrival, typical duration)"]
        POLARS["Polars Feature Store\n(Rolling 24h Queue Density, Dispatch Timing, Slack)"]
        DUCKDB[("DuckDB Storage\n(shipments, stages, telemetry, predictions)")]
        RAW --> PLAN --> POLARS --> DUCKDB
    end

    subgraph MLLayer ["Stage-Cascade ML & XAI Engine"]
        SPLIT["Split at One Instant\n(arrived before / departed after)"]
        M1["Stage 1 Regressor\n(Quantiles 10, 50, 90)"]
        M2["Stage 2 Regressor\n(Quantiles 10, 50, 90)"]
        M3["Stage 3 Regressor\n(Quantiles 10, 50, 90)"]
        M4["Stage 4 Regressor\n(Quantiles 10, 50, 90)"]
        M5["Stage 5 Regressor\n(Quantiles 10, 50, 90)"]
        TRIP["Trip Arrival Model\n(headline ETA, interval, late risk)"]
        SHAP["TreeSHAP Explainer\n(4 Operational Buckets)"]
        
        DUCKDB --> SPLIT
        SPLIT --> M1 --> M2 --> M3 --> M4 --> M5
        SPLIT --> TRIP
        TRIP -->|"fits stage totals"| M5
        M1 & M2 & M3 & M4 & M5 --> SHAP
    end

    subgraph APILayer ["FastAPI Simulation & Explainability Backend"]
        REST_GET_SHIPMENTS["GET /api/shipments\n(Filter by status, risk tier, route)"]
        REST_GET_CASCADE["GET /api/shipments/{id}/cascade\n(DAG nodes, actual vs pred, alpha_k)"]
        REST_POST_SIMULATE["POST /api/shipments/{id}/simulate\n(Counterfactual Congestion, Dwell, Speed)"]
        REST_GET_EXPLAIN["GET /api/shipments/{id}/explain\n(TreeSHAP Waterfall Values)"]
        
        M1 & M2 & M3 & M4 & M5 & TRIP & SHAP --> APILayer
    end

    subgraph UILayer ["Next.js Interactive Operator Workspace"]
        PANEL1["Panel 1: Cohort & Route Explorer\n(Risk badges, SLA status, filtering)"]
        PANEL2["Panel 2: Stage Timeline & Cascade DAG\n(P10/P50/P90 cones, alpha_k multipliers)"]
        PANEL3["Panel 3: SHAP Waterfall & What-If Simulator\n(Interactive sliders, live recalculation)"]
        
        APILayer --> UILayer
    end
```

## Layer Separation & Boundaries

### 1. Data Layer (`src/data/`)
- **Isolation:** Completely decoupled from ML models and web frameworks. Interacts solely with raw telemetry files, DuckDB tables, and Polars DataFrames.
- **Data Provenance:** Ingests authentic freight telemetry from the Delhivery Logistics Dataset (`ranitsarkar01/delhivery-dataset` on Hugging Face / Kaggle) combined with Open Source Routing Machine (OSRM) corridor routing and distance matrices across 198+ distinct Indian postal logistics hubs.
- **Components:**
  - `schema.py`: DuckDB DDL and connection managers.
  - `pipeline.py`: Observed departure and arrival scans per leg, typical durations from earlier trips, replay clock, hub load and leg history.
  - `imputer.py`: Fallback for feeds without arrival scans. Not used for this dataset.
  - `features.py`: Four-tier feature engineering (25 operational features) using vectorized Polars expressions with zero out-of-time temporal leakage.

### 2. ML & XAI Engine (`src/models/`)
- **Isolation:** Operates on pre-engineered feature sets passed from the Data Layer. Emits predictions, quantiles, and SHAP trees.
- **Components:**
  - `split.py`: Out-of-time split at one instant; trips in flight at the cutoff are dropped.
  - `baselines.py`: Stage-mean heuristic.
  - `arrival.py`: Trip-level arrival model, conditioning on time already elapsed, and the adjustment that makes cascade stages add up to it.
  - `risk.py`: Late-arrival probability and risk tiers.
  - `train.py`: Training path shared by the benchmark and API cold start.
  - `cascade.py`: Chained Stage-Cascade LightGBM Quantile Regressors ($M_{s \to s+1}$) with monotonic projection and dispatch timing re-evaluated at each projected arrival.
  - `scenario.py`: What-if effects of hub load and inherited delay, measured on training trips.
  - `explainer.py`: TreeSHAP attribution generator grouping feature impacts into 4 operational buckets.
  - `evaluate.py`: Multi-horizon benchmarking suite (MAE, RMSE, Pinball Loss, Interval Coverage, Brier score, Asymmetric cost) with dynamic cascade rollout.

### 3. FastAPI Simulation Backend (`src/api/`)
- **Isolation:** Stateless REST API communicating via Pydantic v2 schemas. Exposes simulation and inference endpoints with sub-2-second response latency.
- **Components:**
  - `schemas.py`: Strongly typed request/response models.
  - `main.py`: Endpoints for cohort query, cascade inspection, counterfactual simulation, and XAI explanation.
  - `service.py`: In-memory model caching, ISO-8601 serializing, and calibrated counterfactual rollout engine.

### 4. Interactive Next.js Presentation Layer (`frontend/`)
- **Isolation:** Modern Next.js 16 App Router web application with Tailwind CSS v4, SVG-native visualizations, and Lucide icons. Runs as an independent client consuming FastAPI REST contracts via relative `/api/...` proxies.
- **Components:**
  - `CohortExplorer`: Filterable list of active shipments with risk tiers (LOW, ELEVATED, CRITICAL).
  - `CascadeTimelineDAG`: Connected node-edge DAG with $P_{10}\text{--}P_{90}$ uncertainty fan, $\alpha_k$ multipliers, and interactive horizon selector ($s \in \{1, 2, 3, 4\}$).
  - `ShapWaterfallPanel`: Cumulative floating waterfall chart visualizing additive hour contributions by category.
  - `WhatIfSimulator`: Real-time interactive sliders for extra time at hubs and driving speed. Hub load can be changed through the API only, because its measured effect is a few minutes.
  - `StateBanner`: Global operational status banner covering offline, slow network, and system states.

---

## 5. Application Sitemap & Routing Flow

```mermaid
flowchart TD
    ROOT["/ (CascadeETA Operational Workspace)"]
    
    subgraph DashboardView ["Main Workspace (/)"]
        PANEL_COHORT["Panel 1: Cohort & Route Explorer\n- Search & Filter (Status, Risk Tier, Carrier)\n- Live Shipment Selector"]
        PANEL_DAG["Panel 2: Stage Cascade DAG & Timeline\n- Inspection Horizon Selector (s in 1..4)\n- Connected Nodes & Edges\n- P10..P90 Uncertainty Fan\n- Amplification Indicators (alpha_k)"]
        PANEL_SIM["Panel 3: Attributions & Simulator\n- Cumulative TreeSHAP Waterfall\n- 4 Operational Buckets\n- What-If Sliders (Hub Time, Speed)\n- Dynamic Cascade Re-projection"]
        
        PANEL_COHORT -->|Select Shipment| PANEL_DAG
        PANEL_DAG -->|Inspect Stage| PANEL_SIM
        PANEL_SIM -->|Simulate Perturbation| PANEL_DAG
    end
    
    ROOT --> DashboardView
    
    ROOT --> PRIVACY["/privacy (GDPR Privacy Policy & Data Governance)"]
    ROOT --> TERMS["/terms (Terms of Service & Telemetry Agreement)"]
    ROOT --> NOT_FOUND["404 (Custom Not Found Boundary)"]
```

---

## 6. Nine-State Operational UI State Machine

```mermaid
stateDiagram-v2
    [*] --> SkeletonLoading: App Mount / Initial Fetch

    SkeletonLoading --> Empty: Success (Zero Shipments)
    SkeletonLoading --> ErrorWithRetry: Network Error / API Unreachable
    SkeletonLoading --> SlowNetwork: Response Latency > 1500ms
    SkeletonLoading --> PermissionDenied403: HTTP 403 Forbidden
    SkeletonLoading --> SessionExpired401: HTTP 401 Unauthorized
    SkeletonLoading --> ActiveWorkspace: Success (Shipments Loaded)

    ActiveWorkspace --> NoSearchResults: Query Filters Match Zero
    NoSearchResults --> ActiveWorkspace: Reset Filter / Query
    
    ActiveWorkspace --> Offline: Window 'offline' Event
    Offline --> ActiveWorkspace: Window 'online' Event + Auto-revalidate

    ActiveWorkspace --> SimulationRunning: User Adjusts Perturbation Sliders
    SimulationRunning --> SimulationSuccessToast: Counterfactual Rollout Complete
    SimulationSuccessToast --> ActiveWorkspace: Toast Auto-Dismiss (4000ms)

    ErrorWithRetry --> SkeletonLoading: User Clicks 'Retry'
```