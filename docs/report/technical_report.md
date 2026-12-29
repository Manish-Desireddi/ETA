# CascadeETA: Non-Linear Delay Propagation and Uncertainty Quantification in Multi-Stage Freight Networks via Chained Stage-Cascade LightGBM

**Author:** Manish Kumar Desireddi  
**Affiliation:** Independent AI & Systems Engineering Submission  
**Date:** October 2026  

---

## Abstract
CascadeETA forecasts arrival times for multi-leg truck trips from scan data. It rebuilds each trip as alternating transit and hub-dwell stages with observed start and end times, forecasts the final arrival with one trip-level LightGBM and splits it across the remaining stages with a chained cascade. It reports an 80% arrival interval, a calibrated late-arrival probability and a TreeSHAP attribution per stage.

On 470 out-of-time trips from the Delhivery feed, mean ETA error is 0.85 h after the first stage and 0.71 h after the fourth, against 0.88 h and 0.72 h for each leg's own typical duration. The 80% interval covers 82% to 84% of arrivals at stage ends and 81% while a stage is running. Using the time already elapsed cuts error on overdue stages from 3.07 h to 1.61 h. Over three test windows the trip-level model is more accurate than summing the cascade, which is kept for the per-stage output.

Earlier versions of this report scored against partly imputed arrivals on 50 trips. Those figures are withdrawn.

---

## 1. Mathematical Formulation & Propagation Mechanics

### 1.1 Journey Representation as a DAG
Let a shipment journey $i$ consist of an ordered sequence of $K$ stages $\mathcal{S} = \{s_1, \dots, s_K\}$ alternating between Transit Edges (truck legs between hubs) and Dwell Nodes (sorting and consolidation hubs).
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
- $\alpha_k > 1.0$: **Compounding Rollover** (delay triggers a missed departure or gate slot, $\Delta d^{(k)} > 0$).

### 1.3 Labels From Observed Scans

Every row of a leg in the feed carries a cutoff scan and the remaining transit time. Adding the two gives the same arrival time on every row of a leg, to within one minute, for all 26,369 legs, and the earliest cutoff scan is the departure. Transit time and hub dwell are therefore observed. No stage is imputed.

- **Journeys:** 2,350 trips with at least three legs and an unbroken chain of hubs (15,648 stages). Trips with a gap in the chain are excluded. Round trips are included.
- **Typical duration:** the feed has no published schedule. Each leg and hub stop is planned at the median of its own earlier runs, as known when the trip departed. An estimate counts as one more run: for a leg, OSRM driving time scaled by the median pace for that vehicle type and distance; for a stop, the median stop of that vehicle type. With no earlier runs the estimate is used alone.
- **Late:** the feed has no contractual SLA. A trip is late when it overruns its typical duration by more than the 80th percentile of training trips, and by at least half an hour.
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
| **Tier 2: Dispatch Timing** | `projected_arrival_hour_sin/cos` | Cyclical diurnal time representation (2 features) | $\sin(2\pi h / 24), \cos(2\pi h / 24)$ |
| | `is_weekend_arrival` | Indicator for Saturday/Sunday arrival | $\mathbb{I}(\text{weekday} \ge 5)$ |
| | `hours_to_dispatch` | Wait for the next wave of departures | Hours until a quarter of a day's hub departures have left, learned from training departures |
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
| After stage 1 | 0.88 | 0.95 | 0.83 | **0.85** | 0.72 to 0.98 | 0.43 |
| After stage 2 | 0.82 | 0.90 | 0.81 | **0.79** | 0.67 to 0.93 | 0.39 |
| After stage 3 | 0.78 | 0.87 | 0.78 | **0.76** | 0.64 to 0.90 | 0.36 |
| After stage 4 | 0.72 | 0.83 | 0.74 | **0.71** | 0.59 to 0.85 | 0.30 |

| Forecast made | 80% interval coverage | Interval width (h) | Late-risk AUC | Brier | Brier of base rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| After stage 1 | 83% | 2.5 | 0.73 | 0.111 | 0.134 |
| After stage 2 | 82% | 2.4 | 0.77 | 0.106 | 0.134 |
| After stage 3 | 82% | 2.3 | 0.80 | 0.102 | 0.134 |
| After stage 4 | 84% | 2.1 | 0.85 | 0.090 | 0.134 |

- **Against the typical time:** averaged over the four forecasts, the served error is 0.78 h against 0.80 h, a gain of 1.4 minutes per forecast (95% range 0.0 to 2.7). Most of the accuracy comes from the typical times themselves, which already use each leg's own history. The model adds 12 minutes when the rest of the trip runs over 2 h early or late, and about 0.5 minutes otherwise. Its other job is the range and the late risk, which a typical time cannot give.
- **Where the error is:** the worst 5% of forecasts make up 36% of the total error. The feed has no weather, traffic or breakdown data that could explain them.
- **Against the cascade alone:** lower error after stages 2 to 4 here, and after every stage in both backtests. No gap on this test window is statistically clear.
- **Late risk:** AUC 0.79 overall and 0.71 when trips already past the threshold are excluded.

| Forecast made | Served minus cascade, MAE (h) | 95% CI | Error per stage: cascade | Error per stage: served |
| :--- | ---: | ---: | ---: | ---: |
| After stage 1 | 0.013 | -0.02 to 0.05 | 0.320 | 0.321 |
| After stage 2 | -0.021 | -0.05 to 0.01 | 0.343 | 0.340 |
| After stage 3 | -0.027 | -0.06 to 0.00 | 0.397 | 0.394 |
| After stage 4 | -0.026 | -0.05 to 0.00 | 0.480 | 0.463 |

### Forecasts for trucks on the road

A forecast made at the last scan goes stale while the next stage runs. The served forecast drops the past errors that the wait has already ruled out, so the ETA moves later as a stage overruns. Each test trip is scored once an hour while a stage is running, which weights long stages more heavily.

| Hourly snapshots while a stage runs | Forecasts | MAE ignoring the wait | MAE served | Median error | 80% interval coverage | ETAs already past if the wait is ignored |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 2,508 | 1.39 | **1.12** | 0.62 | 81% | 7% |
| Stage already over its typical time | 473 | 3.07 | **1.61** | 0.68 | 76% | 36% |

The interval gets extra width here, measured on held-out training trips: ruling errors out assumes later stages run to plan, but trips often win time back.

### Backtest

Each row rebuilds the plan, thresholds, priors and models using only trips that had arrived by that cutoff.

| Trained on trips arrived by | Train / test trips | Served MAE (h), stages 1 to 4 | Cascade alone (h) | Plan (h) | Coverage | Live MAE / coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018-09-22 03:58 | 1,050 / 354 | 1.12 / 1.12 / 1.03 / 0.90 | 1.21 / 1.18 / 1.08 / 0.96 | 1.21 / 1.15 / 1.04 / 0.91 | 79% / 82% / 80% / 84% | 1.57 / 81% |
| 2018-09-25 22:05 | 1,487 / 353 | 1.01 / 0.94 / 0.87 / 0.84 | 1.03 / 0.97 / 0.91 / 0.88 | 1.06 / 0.97 / 0.90 / 0.86 | 78% / 80% / 84% / 84% | 1.30 / 82% |
| 2018-09-28 23:47 (headline) | 1,840 / 470 | 0.85 / 0.79 / 0.76 / 0.71 | 0.83 / 0.81 / 0.78 / 0.74 | 0.88 / 0.82 / 0.78 / 0.72 | 83% / 82% / 82% / 84% | 1.12 / 81% |

### Late-risk calibration

| Predicted late risk | Forecasts | Mean predicted | Observed late |
| :--- | ---: | ---: | ---: |
| 0% to 10% | 848 | 6% | 6% |
| 10% to 30% | 704 | 18% | 15% |
| 30% to 60% | 237 | 40% | 28% |
| 60% to 80% | 21 | 70% | 67% |
| 80% to 100% | 70 | 95% | 94% |

### Stage-to-stage delay autocorrelation (training trips)

| Stages | Correlation of cumulative delay |
| :--- | ---: |
| 1 to 2 | 0.87 |
| 2 to 3 | 0.94 |
| 3 to 4 | 0.90 |
| 4 to 5 | 0.68 |
| 5 to 6 | 0.77 |
| 6 to 7 | 0.79 |

Risks between 30% and 60% ran high here and in the earliest backtest, and low in the other one. The same risks are accurate on held-out training trips, and recalibrating them there did not help on any test window, so they are left as they are.

### Same trips, same deadlines

Typical times used to need five earlier runs of a leg before they used its history. Now the first run counts. That moves overruns that were predictable into the typical time, so the trips still called late are harder to foresee and the late-risk scores above cannot be compared with earlier versions. This table scores both versions on the same 1,880 forecasts with the deadlines held fixed.

| Deadlines from | Model | MAE (h) | Late-risk AUC | Brier |
| :--- | :--- | ---: | ---: | ---: |
| Previous typical times | Previous | 0.84 | 0.863 | 0.078 |
| Previous typical times | Current | **0.78** | **0.889** | **0.067** |
| Current typical times | Previous | 0.84 | 0.767 | 0.109 |
| Current typical times | Current | **0.78** | **0.789** | **0.102** |

Of the 695 legs with five or more completed trips, 29 now usually run more than half an hour off their typical time, down from 76.

### Where forecasts are weaker

| Trips | Test trips | MAE (h) | 80% interval coverage | Observed late | Mean predicted late |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Up to 4 typical hours | 64 | 0.26 | 85% | 20% | 23% |
| 4 to 8 hours | 219 | 0.75 | 84% | 20% | 21% |
| 8 to 16 hours | 122 | 0.94 | 83% | 8% | 17% |
| Over 16 hours | 65 | 1.08 | 74% | 11% | 11% |
| New route | 58 | 0.91 | 82% | 28% | 28% |
| Known route | 412 | 0.76 | 83% | 14% | 17% |

Interval width is calibrated separately for each trip length on held-out training trips, and it widens for stages whose typical time rests on few runs. New routes have no past trips in training; their error was also higher in both backtests, so the workspace marks them.

### Alert levels

| Alert at late risk of | Late trips caught | Alerts that were right |
| :--- | ---: | ---: |
| 20% | 66% | 34% |
| 30% | 49% | 44% |
| 45% | 35% | 69% |
| 60% | 27% | 88% |

Users choose the level in the alerts panel; it starts at 30%. Shares count one forecast after each of the first four stages.

### Simulator effects

Speed and extra dwell are arithmetic: half the speed doubles the driving time left. The other two effects are measured on completed training trips by comparing visits to the same hub, or runs of the same leg, at the same hour of day.

| Effect | Estimate | 95% range | Stages |
| :--- | ---: | ---: | ---: |
| Hub stop when the 24 h load doubles | +1.1 min | -1.2 to +3.5 | 4,906 |
| Hub stop per hour of inherited delay | -1.6 min | -3.5 to +0.3 | 4,906 |
| Leg per hour of inherited delay | -5.8 min | -10.8 to -0.9 | 4,763 |

Only the effect on legs is clearly different from zero: drivers win back about 6 minutes of each inherited hour per leg. A busy day at a hub barely lengthens a stop, and most of a delay is carried to the end of the trip. The simulator uses these estimates and shows the hub-load range with each result. They describe past trips and are not results of controlled tests.

### Method

- **Split:** training trips had arrived by the cutoff and test trips departed after it. The 40 trips on the road at the cutoff are in neither set.
- **Leg and hub history:** past overruns are read as of the forecast time, so an outcome is invisible until it has happened.
- **Route and vehicle priors:** out-of-fold for training trips.
- **Dispatch timing:** hubs send out most trucks between 01:00 and 05:00 and run through the weekend, so the wait for the next departures is learned from training departures, not from fixed cutoff hours.
- **Hub load:** counts every truck in the feed, not only the modelled trips.
- **Rollout-aware training:** later stages are trained on predicted upstream state, which is what they see at inference.
- **Intervals and late risk:** both are read from the out-of-fold errors of the trip model, scaled by its predicted P10 to P90 width and a factor for the trip's length. While a stage is running the interval also gets a margin fitted on hourly looks at held-out training trips.
- **Tuning:** sharing one trip model across stages, the interval scaling, the handling of elapsed time, the margin on live intervals and dropping the separate late-risk classifier were all chosen on a chronological split inside the training window. So were the weights of the cascade's central estimate. The current rule for typical duration was chosen on training-window runs, but the reason to revisit it came from headline test results, and tests of the late-risk calibration looked at all three windows, so treat small differences between versions with care.

**Known limits:** the feed covers 24 days, so there is no seasonality. Simulator effects are averages over past trips, not results of controlled tests.

---

## References

1. Delhivery Logistics Telemetry Dataset, `ranitsarkar01/delhivery-dataset`, Kaggle / Open Source Logistics Corpus, 2018.
2. Luxen, D., & Vetter, C. (2011). Real-time routing with OpenStreetMap data. *Proceedings of the 19th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems*, 513-516.
3. Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3146-3154.
4. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4765-4774.