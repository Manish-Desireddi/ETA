# CascadeETA: Non-Linear Delay Propagation and Uncertainty Quantification in Multi-Stage Freight Networks via Chained Stage-Cascade LightGBM

**Author:** Manish Kumar Desireddi  
**Affiliation:** Independent AI & Systems Engineering Submission  
**Date:** October 2026  

---

## Abstract
Predicting Estimated Time of Arrival (ETA) in multi-stage freight transportation presents fundamental challenges due to the non-linear, compounding nature of logistics delays. Conventional point-estimate regression models predict end-to-end transit duration from initial origin features, treating intermediate waypoints as passive nodes. In reality, an upstream delay can trigger non-linear rollover cliffs ($\alpha_k \gg 1.0$) when shipments miss strict consolidation dispatch windows, terminal tidal gates, or customs operating shifts. We present **CascadeETA**, an end-to-end system combining:
1. Authentic multi-stage journey reconstruction with a kinematically bounded monotonicity imputer ($T_1 \le T_2 \le \dots \le T_K$),
2. A Chained Stage-Cascade LightGBM quantile regression engine ($\alpha \in \{0.10, 0.50, 0.90\}$) enforcing monotonic non-crossing intervals,
3. A Platt-calibrated (sigmoid) destination SLA breach classifier, and
4. TreeSHAP feature attribution decomposing variance into four operational buckets.

Benchmarking across 250 authentic multi-stage journeys (1,576 discrete stages; 200 train, 50 held-out out-of-time test) sourced from the Delhivery Logistics Telemetry Dataset (`ranitsarkar01/delhivery-dataset`) and Open Source Routing Machine (OSRM) shows the chained cascade outperforming both baselines at every horizon, reducing Stage 1 MAE by **33.6%** (1.409h vs 2.123h for monolithic LightGBM; 95% CI 1.064–1.818) and asymmetric late-arrival cost by **27.3%** (2.124 vs 2.922). The SLA breach classifier reaches an overall **ROC-AUC of 0.979** (PR-AUC: **0.957**, F1-score: **0.889**, Brier score: **0.064**) on leakage-controlled features.

---

## 1. Mathematical Formulation & Propagation Mechanics

### 1.1 Journey Representation as a DAG
Let a shipment journey $i$ consist of an ordered sequence of $K$ stages $\mathcal{S} = \{s_1, \dots, s_K\}$ alternating between Transit Edges (drayage, ocean corridor, linehaul) and Dwell Nodes (consolidation hub, customs gate, sorting center).
- $d_{\text{sched}}^{(k)}$: Scheduled stage duration in hours.
- $d_{\text{act}}^{(k)}$: Realized stage duration in hours.
- $\Delta d^{(k)} = d_{\text{act}}^{(k)} - d_{\text{sched}}^{(k)}$: Stage duration residual shock.
- $\delta^{(k)} = \sum_{j=1}^k \Delta d^{(j)}$: Cumulative delay relative to master schedule.

### 1.2 Delay Propagation Dynamics
Cumulative delay evolves from upstream delay and stage-specific residual shock:
$$\delta^{(k)} = \delta^{(k-1)} + \Delta d^{(k)}$$
where the **Stage Amplification Ratio** $\alpha_k$ is formally defined as:
$$\alpha_k = \frac{\delta^{(k)}}{\delta^{(k-1)}} = 1 + \frac{\Delta d^{(k)}}{\delta^{(k-1)}} \quad (\text{for } \delta^{(k-1)} \neq 0)$$
Decomposing the residual $\Delta d^{(k)} = \gamma_k \delta^{(k-1)} + \epsilon^{(k)}$ into linear upstream delay transmission $\gamma_k$ and endogenous disturbance $\epsilon^{(k)}$ yields:
$$\alpha_k = (1 + \gamma_k) + \frac{\epsilon^{(k)}}{\delta^{(k-1)}}$$

- $\alpha_k < 1.0$: **Delay Absorption** (dwell buffer slack absorbs upstream delay, $\Delta d^{(k)} < 0$).
- $\alpha_k = 1.0$: **Linear Transmission** (delay transfers without structural distortion, $\Delta d^{(k)} = 0$).
- $\alpha_k > 1.0$: **Compounding Rollover** (delay triggers a missed dispatch cutoff, gate slot, or weekend rollover, $\Delta d^{(k)} > 0$).

### 1.3 Kinematic Monotonicity Imputer
When an intermediate hub arrival timestamp $T_{\text{arr}}^{(k)}$ is missing between valid departure scans $T_{\text{dep}}^{(k-1)}$ and $T_{\text{dep}}^{(k)}$, the Kinematic Monotonicity Imputer computes:
$$\hat{T}_{\text{arr}}^{(k)} = T_{\text{dep}}^{(k-1)} + \left( T_{\text{dep}}^{(k)} - T_{\text{dep}}^{(k-1)} \right) \cdot \frac{\mu_{\text{transit}}^{(k-1 \to k)}}{\mu_{\text{transit}}^{(k-1 \to k)} + \mu_{\text{dwell}}^{(k)}}$$
where $\mu_{\text{transit}}$ is the route empirical mean transit time and $\mu_{\text{dwell}}$ is the node empirical mean dwell time. Because the bounded share satisfies $0.20 \le \frac{\mu_{\text{transit}}}{\mu_{\text{transit}} + \mu_{\text{dwell}}} \le 0.85$, chronological monotonicity is strictly guaranteed:
$$T_1 \le T_2 \le \dots \le T_K, \quad \text{tagged with } \text{is\_imputed\_flag} = \text{True}$$

---

## 2. Four-Tier Cross-Stage Feature Space (21 Operational Predictors)

| Tier | Feature Name | Description | Formula / Operational Source |
| :--- | :--- | :--- | :--- |
| **Tier 1: Upstream Memory & Stage State** | `accumulated_delay_at_stage_s` | Cumulative delay prior to current stage | $\delta^{(s)} = \sum_{j=1}^s \Delta d^{(j)}$ |
| | `delay_velocity` | First-order difference in delay | $\delta^{(s)} - \delta^{(s-1)}$ |
| | `remaining_schedule_slack_ratio` | Remaining buffer relative to total duration | $\frac{T_{\text{sched, arr}} - \hat{T}_{\text{arr}}^{(s)}}{\sum d_{\text{sched}}}$ |
| | `upstream_dwell_zscore` | Standardized deviation in upstream dwell | $\frac{d_{\text{act}} - \mu_{\text{dwell}}}{\sigma_{\text{dwell}}}$ |
| | `prev_alpha_k` | Prior stage delay amplification ratio | $\delta^{(s-1)} / \delta^{(s-2)}$ |
| | `stage_sequence` | Discrete target journey sequence index | $k \in [1, K]$ |
| **Tier 2: Cutoff Cliffs & Temporal Alignment** | `projected_arrival_hour_sin/cos` | Cyclical diurnal time representation (2 features) | $\sin(2\pi h / 24), \cos(2\pi h / 24)$ |
| | `is_weekend_arrival` | Indicator for Saturday/Sunday arrival | $\mathbb{I}(\text{weekday} \ge 5)$ |
| | `hours_until_next_cutoff` | Hours until nearest shift or Friday cliff | Distance to 14:00, 21:00 or Fri 20:00 |
| | `is_dwell_stage` | Binary indicator for node dwell vs transit edge | $\mathbb{I}(\text{type} = \text{DWELL})$ |
| **Tier 3: Queue Dynamics & Network Congestion** | `node_arrival_density_24h` | Rolling active shipments at downstream hub | Endogenous telemetry join |
| | `queue_utilization_ratio` | Facility capacity saturation proxy | $\min(0.95, \frac{\text{arrivals}}{30})$ |
| | `littles_law_queue_proxy` | Non-linear queueing delay factor | $\frac{\rho}{1 - \rho}$ |
| | `congestion_x_baseline_dwell` | Congestion $\times$ scheduled dwell interaction | $\text{density} \times d_{\text{sched}}$ |
| **Tier 4: Route Context & SLA Buffer Margins** | `corridor_detour_index` | Detour ratio of OSRM route to geodesic | $D_{\text{osrm}} / D_{\text{haversine}}$ |
| | `route_hist_delay_rate` | Out-of-fold historical mean route delay | Target-encoded route prior |
| | `route_duration_cv` | Route duration volatility coefficient of variation | $\sigma / \mu$ |
| | `carrier_reliability_score` | Historical on-time compliance score | Empirical SLA pass rate |
| | `sla_allowance` | Margin between committed SLA and scheduled duration | $T_{\text{sla}} - \sum d_{\text{sched}}$ |
| | `delay_to_sla_ratio` | Proportion of SLA allowance consumed by delay | $\delta^{(s)} / \text{allowance}$ |

---

## 3. Experimental Benchmarks & Evaluation

### 3.1 Stage-to-Stage Delay Autocorrelation
Calculated strictly on the Out-of-Time training split:
- **Stage 1 $\to$ Stage 2:** $\text{Corr} = \mathbf{0.859}$
- **Stage 2 $\to$ Stage 3:** $\text{Corr} = \mathbf{0.964}$
- **Stage 3 $\to$ Stage 4:** $\text{Corr} = \mathbf{0.969}$
- **Stage 4 $\to$ Stage 5:** $\text{Corr} = \mathbf{0.895}$
- **Stage 5 $\to$ Stage 6:** $\text{Corr} = \mathbf{0.983}$
- **Stage 6 $\to$ Stage 7:** $\text{Corr} = \mathbf{0.974}$
- **Stage 7 $\to$ Stage 8:** $\text{Corr} = \mathbf{0.998}$

The strong downstream autocorrelation ($> 0.85$ across active multi-leg transitions) mathematically confirms the sequential cascade hypothesis.

### 3.2 Multi-Horizon Model Comparison
Evaluated on 50 held-out Out-of-Time test shipments (322 test stage records) across decision horizons:

| Inspection Horizon | Model | MAE (hours) | MAE 95% CI | RMSE (hours) | Pinball $P_{10}$ | Pinball $P_{50}$ | Pinball $P_{90}$ | 80% Coverage | Asym. Cost ($2\times$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Horizon 1 (Origin Departure)** | Baseline 1 (Heuristic) | 3.603 | — | 4.669 | — | — | — | — | 5.088 |
| | Baseline 2 (Monolithic) | 2.123 | — | 2.694 | — | — | — | — | 2.922 |
| | **Chained Cascade (Ours)** | **1.409** | 1.064–1.818 | **1.971** | 0.256 | 0.705 | 0.408 | **90%** | **2.124** |
| **Horizon 2 (Consolidation Dwell)** | Baseline 1 (Heuristic) | 2.991 | — | 4.050 | — | — | — | — | 4.277 |
| | Baseline 2 (Monolithic) | 2.103 | — | 2.695 | — | — | — | — | 2.928 |
| | **Chained Cascade (Ours)** | **1.374** | 1.004–1.829 | **2.014** | 0.242 | 0.687 | 0.412 | **76%** | **2.111** |
| **Horizon 3 (Mid-Corridor Linehaul)** | Baseline 1 (Heuristic) | 2.334 | — | 3.199 | — | — | — | — | 3.282 |
| | Baseline 2 (Monolithic) | 1.962 | — | 2.478 | — | — | — | — | 2.642 |
| | **Chained Cascade (Ours)** | **1.063** | 0.767–1.457 | **1.631** | 0.191 | 0.531 | 0.309 | **86%** | **1.609** |
| **Horizon 4 (Final Approach)** | Baseline 1 (Heuristic) | 2.097 | — | 2.962 | — | — | — | — | 2.986 |
| | Baseline 2 (Monolithic) | 1.926 | — | 2.422 | — | — | — | — | 2.576 |
| | **Chained Cascade (Ours)** | **1.019** | 0.719–1.388 | **1.603** | 0.194 | 0.510 | 0.307 | **76%** | **1.468** |

### Key Benchmark Takeaways
1. **Horizon Dominance:** The Chained Stage-Cascade outperforms both baselines on MAE, RMSE and asymmetric cost at every horizon. MAE reduction versus the monolithic LightGBM: 33.6%, 34.7%, 45.8% and 47.1% at Horizons 1 to 4.
1. **Stage 1 Error:** MAE **1.409h** (95% bootstrap CI 1.064–1.818) vs 2.123h for Baseline 2 and 3.603h for Baseline 1.
1. **Asymmetric Operational Cost ($2\times$ late penalty):** 2.124 vs 2.922 at Stage 1, 2.111 vs 2.928 at Stage 2, 1.609 vs 2.642 at Stage 3, 1.468 vs 2.576 at Stage 4.
1. **Interval Calibration:** 80% interval coverage is 90%, 76%, 86%, 76% at Horizons 1 to 4 against a nominal 80%. Each horizon is scored on 50 shipments, so the coverage CIs are wide (e.g. Horizon 2: 0.640–0.860).
1. **Destination SLA Breach Classifier:**
  - **Horizon 1:** ROC-AUC: **0.989** (95% CI 0.961–1.000), PR-AUC: **0.982**, F1-Score: **0.889**, Brier: **0.057**
  - **Horizon 2:** ROC-AUC: **0.968** (95% CI 0.915–1.000), PR-AUC: **0.939**, F1-Score: **0.889**, Brier: **0.068**
  - **Horizon 3:** ROC-AUC: **0.975** (95% CI 0.931–1.000), PR-AUC: **0.952**, F1-Score: **0.889**, Brier: **0.066**
  - **Horizon 4:** ROC-AUC: **0.971** (95% CI 0.925–0.998), PR-AUC: **0.951**, F1-Score: **0.865**, Brier: **0.073**
  - **Overall Test Set (150 horizon-level predictions):** ROC-AUC: **0.979** (95% CI 0.958–0.993), PR-AUC: **0.957**, F1-Score: **0.889**, Brier: **0.064**

### Evaluation Methodology and Leakage Controls
- **Out-of-fold target encoding:** route and carrier priors for a training shipment are computed with its whole fold (5 folds) excluded. Leave-one-out encoding was rejected because trees decode it back into the label (train Brier 0.0, test collapse).
- **Telemetry causality:** realized stage duration and pace appear only at END events, and rollouts read telemetry only up to the inspection timestamp.
- **Rollout-aware training:** stage models are refit on rows built from grouped out-of-fold cascade rollouts, so they train on predicted upstream state, which is what they see at inference.
- **Conformal intervals:** the remaining-delay interval is the summed P50 shifted by split-conformal ratios fitted on out-of-fold rollouts, scaled by each rollout's summed P10–P90 spread. Summing per-stage quantiles directly assumes perfectly correlated errors and mis-covers.
- **Breach probability:** a blend of the standalone classifier (weight 0.15) and a Platt-scaled SLA z-score from the cascade (weight 0.85).
- **Uncertainty reporting:** bootstrap 95% CIs over shipments. AUC is reported as null when a test slice has a single class; no fallback values are substituted.
- **Known limits:** 50 test shipments per horizon; Horizon 4 has few training journeys with six or more stages; the Horizon 2 and 4 coverage sits below the 80% target.

---

## 4. Instance-Level Case Study: Delayed Freight Shipment

- **Trip ID:** trip-153721834717774994
- **Corridor Route:** CORRIDOR_IND712_IND501 (IND712311AAA $\to$ IND501359AAE)
- **Carrier:** DELHIVERY_FTL
- **Scheduled Duration:** 19.95 hours (SLA Target: 21.45 hours)
- **Actual Realized Duration:** 38.67 hours (+18.72 hours total delay, SLA Breached)
- **Propagation Dynamics:**
  - Stage 1 (Origin Drayage & Dispatch): Dispatched late (+4.52h residual, $T_{\text{act}} = 9.73\text{h}$)
  - Stage 2 (Origin Consolidation Hub): Dwell queue delay (+1.67h residual, $T_{\text{act}} = 2.67\text{h}$, $\alpha_2 = 1.37$)
  - Stage 3 (Corridor Linehaul Transit Leg 2): Transit linehaul shock (+3.18h residual, $T_{\text{act}} = 8.68\text{h}$, $\alpha_3 = 1.51$)
  - Stage 4 (Intermediate Clearance & Sorting): Sorting rollover (+2.09h residual, $T_{\text{act}} = 3.09\text{h}$, $\alpha_4 = 1.22$)
  - Stage 5 (Destination Last-Mile Delivery): Terminal last-mile delay (+7.27h residual, $T_{\text{act}} = 14.50\text{h}$, $\alpha_5 = 1.63$)
- **TreeSHAP Attribution Breakdown at Stage 3 (Next Predicted Stage 4):**
  - Upstream Inherited Delay: $+0.052\text{ hours}$
  - Hub Queue Congestion: $+0.021\text{ hours}$
  - Customs & Schedule Cutoff Alignment: $+0.118\text{ hours}$
  - Route Resistance Dynamics: $+0.823\text{ hours}$
  - Final Predicted Residual Shock: $+1.014\text{ hours}$
- **Outcome:** The system accurately identified the compounding delay risk at Stage 3, producing an SLA breach probability $> 0.90$ (calibrated 0.916) and enabling predictive intervention before destination delivery failure.


---

## References

1. Delhivery Logistics Telemetry Dataset, `ranitsarkar01/delhivery-dataset`, Kaggle / Open Source Logistics Corpus, 2018.
2. Luxen, D., & Vetter, C. (2011). Real-time routing with OpenStreetMap data. *Proceedings of the 19th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems*, 513-516.
3. Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3146-3154.
4. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4765-4774.
5. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 10(3), 61-74.