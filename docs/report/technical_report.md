# CascadeETA: Non-Linear Delay Propagation and Uncertainty Quantification in Multi-Stage Freight Networks via Chained Stage-Cascade LightGBM

**Author:** Manish Kumar Desireddi  
**Affiliation:** Independent AI & Systems Engineering Submission  
**Date:** October 2026  

---

## Abstract
CascadeETA forecasts arrival times for multi-leg truck trips from scan data. It rebuilds each trip as alternating transit and hub-dwell stages with observed start and end times, forecasts the final arrival with one trip-level LightGBM and splits it across the remaining stages with a chained cascade. It reports an 80% arrival interval, a calibrated late-arrival probability and a TreeSHAP attribution per stage.

On 470 out-of-time trips from the Delhivery feed, mean ETA error is 0.91 h after the first stage and 0.77 h after the fourth, against 1.04 h and 0.83 h for each leg's own typical duration. The 80% interval covers 82% to 84% of arrivals at stage ends and 82% while a stage is running. Using the time already elapsed cuts error on overdue stages from 3.15 h to 1.75 h. The trip-level model is more accurate than summing the cascade, which is kept for the per-stage output.

Earlier versions of this report scored against partly imputed arrivals on 50 trips. Those figures are withdrawn.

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

### 1.3 Labels From Observed Scans

Every row of a leg in the feed carries a cutoff scan and the remaining transit time. Adding the two gives the same arrival time on every row of a leg, to within one minute, for all 26,369 legs, and the earliest cutoff scan is the departure. Transit time and hub dwell are therefore observed. No stage is imputed.

- **Journeys:** 2,350 trips with at least three legs and an unbroken chain of hubs (15,648 stages). Trips with a gap in the chain are excluded. Round trips are included.
- **Typical duration:** the feed has no published schedule. Each leg and hub stop is planned at the median of its own earlier trips, as known when the trip departed. With fewer than five earlier trips it falls back to OSRM driving time scaled by the median pace for that vehicle type and distance.
- **Late:** the feed has no contractual SLA. A trip is late when it overruns its typical duration by more than the 80th percentile of training trips.
- **Replay clock:** the workspace is frozen at 3 Oct 2018, 04:26 IST. Status, and the furthest stage a forecast can start from, follow from that instant, so a truck on the road never exposes its outcome.
- **Time zone:** scan times are treated as Indian local time.

---

## 2. Four-Tier Cross-Stage Feature Space (25 Operational Predictors)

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
| | `queue_utilization_ratio` | Facility capacity saturation proxy | $\min(0.95, \text{arrivals} / P_{95})$, per hub |
| | `littles_law_queue_proxy` | Non-linear queueing delay factor | $\frac{\rho}{1 - \rho}$ |
| | `congestion_x_baseline_dwell` | Congestion $\times$ scheduled dwell interaction | $\text{density} \times d_{\text{sched}}$ |
| **Tier 4: Route Context & Lateness Margin** | `corridor_detour_index` | Mean pace of arrivals at the hub, last 24h | $d_{\text{act}} / d_{\text{plan}}$ |
| | `route_hist_delay_rate` | Out-of-fold historical mean route delay | Target-encoded route prior |
| | `route_duration_cv` | Route duration volatility coefficient of variation | $\sigma / \mu$ |
| | `carrier_reliability_score` | Historical on-time compliance score | Empirical SLA pass rate |
| | `sla_allowance` | Margin between committed SLA and scheduled duration | $T_{\text{sla}} - \sum d_{\text{sched}}$ |
| | `delay_to_sla_ratio` | Proportion of SLA allowance consumed by delay | $\delta^{(s)} / \text{allowance}$ |
| | `planned_stage_hours` | Typical duration of the target stage | Median of earlier trips |
| | `remaining_planned_hours` | Typical duration of all remaining stages | Sum of plans |
| | `stage_history_mean_residual` | Past overrun on this leg or hub, shrunken mean | As of forecast time |
| | `stage_history_recent_residual` | Mean overrun of its last five trips | As of forecast time |

---

## 3. Results

Scored on 470 trips that departed after the training cutoff, against the observed final arrival scan. Errors are ETA errors in hours.

The served forecast is one trip-level LightGBM for the headline ETA, interval and late risk. The cascade supplies the split across stages, adjusted so the stages add up to that ETA.

| Forecast made | Typical plan | Stage-mean heuristic | Cascade alone | Served forecast | Served 95% CI | Median error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| After stage 1 | 1.04 | 1.27 | 0.94 | **0.91** | 0.78 to 1.04 | 0.47 |
| After stage 2 | 0.96 | 1.20 | 0.91 | **0.86** | 0.74 to 0.99 | 0.47 |
| After stage 3 | 0.93 | 1.18 | 0.88 | **0.82** | 0.70 to 0.96 | 0.42 |
| After stage 4 | 0.83 | 1.10 | 0.80 | **0.77** | 0.65 to 0.91 | 0.36 |

| Forecast made | 80% interval coverage | Interval width (h) | Late-risk AUC | Brier | Brier of base rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| After stage 1 | 84% | 2.8 | 0.84 | 0.083 | 0.122 |
| After stage 2 | 84% | 2.7 | 0.85 | 0.081 | 0.122 |
| After stage 3 | 82% | 2.5 | 0.87 | 0.076 | 0.122 |
| After stage 4 | 83% | 2.4 | 0.88 | 0.074 | 0.122 |

- **Against the plan:** the served forecast cuts MAE by 12% after stage 1 and 7% after stage 4. Most of the accuracy comes from planning each leg on its own history.
- **Against the cascade alone:** lower error at every stage. The gap is statistically clear after stages 2 and 3 only. Fitting the stages to the trip total also lowers the error of the individual stages slightly.
- **Late risk:** AUC 0.86 overall and 0.81 when trips already past the threshold are excluded.

| Forecast made | Served minus cascade, MAE (h) | 95% CI | Error per stage: cascade | Error per stage: served |
| :--- | ---: | ---: | ---: | ---: |
| After stage 1 | -0.031 | -0.09 to 0.02 | 0.337 | 0.334 |
| After stage 2 | -0.048 | -0.10 to -0.01 | 0.363 | 0.359 |
| After stage 3 | -0.052 | -0.10 to -0.01 | 0.423 | 0.410 |
| After stage 4 | -0.027 | -0.06 to 0.01 | 0.525 | 0.512 |

### Forecasts for trucks on the road

A forecast made at the last scan goes stale while the next stage runs. The served forecast drops the past errors that the wait has already ruled out, so the ETA moves later as a stage overruns. Each test trip is scored once an hour while a stage is running, which weights long stages more heavily.

| Hourly snapshots while a stage runs | Forecasts | MAE ignoring the wait | MAE served | Median error | 80% interval coverage | ETAs already past if the wait is ignored |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 2,508 | 1.50 | **1.23** | 0.72 | 82% | 8% |
| Stage already over its typical time | 540 | 3.15 | **1.75** | 0.85 | 79% | 34% |

The interval gets extra width here, measured on held-out training trips: ruling errors out assumes later stages run to plan, but trips often win time back.

### Backtest

Each row rebuilds the plan, thresholds, priors and models using only trips that had arrived by that cutoff.

| Trained on trips arrived by | Train / test trips | Served MAE (h), stages 1 to 4 | Cascade alone (h) | Plan (h) | Coverage | Live MAE / coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018-09-22 03:58 | 1,050 / 354 | 1.34 / 1.29 / 1.17 / 1.06 | 1.35 / 1.34 / 1.18 / 1.08 | 1.47 / 1.39 / 1.25 / 1.11 | 78% / 80% / 81% / 85% | 1.81 / 83% |
| 2018-09-25 22:05 | 1,487 / 353 | 1.05 / 0.96 / 0.91 / 0.91 | 1.14 / 1.09 / 1.01 / 1.01 | 1.23 / 1.15 / 1.06 / 1.02 | 80% / 82% / 82% / 81% | 1.22 / 82% |
| 2018-09-28 23:47 (headline) | 1,840 / 470 | 0.91 / 0.86 / 0.82 / 0.77 | 0.94 / 0.91 / 0.88 / 0.80 | 1.04 / 0.96 / 0.93 / 0.83 | 84% / 84% / 82% / 83% | 1.23 / 82% |

### Late-risk calibration

| Predicted late risk | Forecasts | Mean predicted | Observed late |
| :--- | ---: | ---: | ---: |
| 0% to 10% | 1,091 | 5% | 3% |
| 10% to 30% | 498 | 18% | 14% |
| 30% to 60% | 169 | 43% | 36% |
| 60% to 80% | 46 | 68% | 61% |
| 80% to 100% | 76 | 95% | 97% |

### Stage-to-stage delay autocorrelation (training trips)

| Stages | Correlation of cumulative delay |
| :--- | ---: |
| 1 to 2 | 0.85 |
| 2 to 3 | 0.92 |
| 3 to 4 | 0.91 |
| 4 to 5 | 0.68 |
| 5 to 6 | 0.77 |
| 6 to 7 | 0.80 |

### Method

- **Split:** training trips had arrived by the cutoff and test trips departed after it. The 40 trips on the road at the cutoff are in neither set.
- **Leg and hub history:** past overruns are read as of the forecast time, so an outcome is invisible until it has happened.
- **Route and vehicle priors:** out-of-fold for training trips.
- **Hub load:** counts every truck in the feed, not only the modelled trips.
- **Rollout-aware training:** later stages are trained on predicted upstream state, which is what they see at inference.
- **Intervals and late risk:** both are read from the out-of-fold errors of the trip model, scaled by its predicted P10 to P90 width. While a stage is running the interval also gets a margin fitted on hourly looks at held-out training trips.
- **Tuning:** sharing one trip model across stages, the interval scaling, the handling of elapsed time, the margin on live intervals and dropping the separate late-risk classifier were all chosen on a chronological split inside the training window. So were the weights of the cascade's central estimate. The definition of "typical duration" was revised after seeing headline test results, so treat small differences between versions with care.

**Known limits:** the feed covers 24 days, so there is no seasonality. Simulator effects are heuristic, not learned from interventions.

---

## References

1. Delhivery Logistics Telemetry Dataset, `ranitsarkar01/delhivery-dataset`, Kaggle / Open Source Logistics Corpus, 2018.
2. Luxen, D., & Vetter, C. (2011). Real-time routing with OpenStreetMap data. *Proceedings of the 19th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems*, 513-516.
3. Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3146-3154.
4. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4765-4774.