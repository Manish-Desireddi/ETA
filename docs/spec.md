# CascadeETA: Multi-Stage Shipment ETA & Delay Propagation System — Formal Specification

**Author & System Architect:** Manish Kumar Desireddi  
**Document Type:** Technical System Specification  
**Version:** 3.0.0 (October 2026)  

## 1. System Vision & Objective
In modern multi-modal logistics networks, shipment delays rarely behave as isolated independent random variables. Instead, delays propagate sequentially across a Directed Acyclic Graph (DAG) of alternating transit corridors and processing hubs. When an upstream transport leg suffers a delay, the impact on subsequent legs can either be:
1. **Absorbed** via scheduled dwell buffer and slack capacity ($\alpha_k < 1.0$),
2. **Propagated linearly** due to rigid transit schedules ($\alpha_k \approx 1.0$), or
3. **Compound exponentially** if the shipment misses a departure tidal window, consolidation cutoff, customs operating shift, or encounters acute terminal queue congestion ($\alpha_k \gg 1.0$).

The **CascadeETA System** combines a trip-level arrival model for the headline ETA with a **Chained Stage-Cascade LightGBM Quantile and Explainability Engine** that predicts stage duration residuals $\Delta d^{(k)}$, tracks dynamic propagation multipliers $\alpha_k$, quantifies prediction intervals $[P_{10}, P_{50}, P_{90}]$, computes calibrated SLA breach probabilities, and explains variance via TreeSHAP feature attributions.

---

## 2. Mathematical Formulation

### 2.1 Journey Representation as a DAG
Let a shipment journey $i$ be represented as an ordered sequence of $K$ discrete stages:
$$\mathcal{S} = \{s_1, s_2, \dots, s_K\}$$
where stages alternate between **Transit Edges** (e.g., Drayage, Ocean/Air corridor, Linehaul transit) and **Node Dwells** (e.g., Origin Hub consolidation, Port terminal dwell, Customs clearance, Delivery station staging).

For each stage $k \in \{1, \dots, K\}$:
- $T_{\text{arr}}^{(k)}$: Timestamp of arrival at stage $k$.
- $T_{\text{dep}}^{(k)}$: Timestamp of departure from stage $k$.
- $d_{\text{sched}}^{(k)}$: Scheduled stage duration in hours.
- $d_{\text{act}}^{(k)}$: Actual realized stage duration in hours.
- $\Delta d^{(k)} = d_{\text{act}}^{(k)} - d_{\text{sched}}^{(k)}$: Stage duration residual in hours.
- $\delta^{(k)}$: Cumulative journey delay relative to master schedule at the completion of stage $k$:
  $$\delta^{(k)} = \sum_{j=1}^k \Delta d^{(j)}$$

### 2.2 Delay Propagation Dynamics
The cumulative delay at stage $k$ evolves from upstream delay $\delta^{(k-1)}$ and stage-specific residual shock $\Delta d^{(k)}$:
$$\delta^{(k)} = \delta^{(k-1)} + \Delta d^{(k)}$$
where the **Stage Amplification Ratio** $\alpha_k$ is formally defined as:
$$\alpha_k = \frac{\delta^{(k)}}{\delta^{(k-1)}} = 1 + \frac{\Delta d^{(k)}}{\delta^{(k-1)}} \quad (\text{for } \delta^{(k-1)} \neq 0)$$
Decomposing the stage duration residual as $\Delta d^{(k)} = \gamma_k \delta^{(k-1)} + \epsilon^{(k)}$, where $\gamma_k$ is the stage transmission coefficient and $\epsilon^{(k)}$ is endogenous node/corridor shock, yields:
$$\alpha_k = (1 + \gamma_k) + \frac{\epsilon^{(k)}}{\delta^{(k-1)}}$$

- $\alpha_k < 1.0$: Upstream delay is attenuated ($\Delta d^{(k)} < 0$, e.g., dwell buffer slack absorbs the delay).
- $\alpha_k = 1.0$: Upstream delay transferred without downstream distortion ($\Delta d^{(k)} = 0$).
- $\alpha_k > 1.0$: Upstream delay compounds ($\Delta d^{(k)} > 0$, e.g., missed dispatch cutoff, terminal congestion queueing, or weekend shutdown).

### 2.3 Residual Modeling Target
Under no circumstances does the system predict raw epoch timestamps directly. All regressors predict the stage duration residual:
$$\widehat{\Delta d}^{(k)} = f_k(X^{(k)})$$
The projected arrival timestamp at stage $k$ is iteratively updated:
$$\hat{T}_{\text{arr}}^{(k)} = \hat{T}_{\text{dep}}^{(k-1)} + d_{\text{sched}}^{(k-1 \to k)} + \widehat{\Delta d}^{(k-1 \to k)}$$

---

## 3. The Three-Part Output Contract

For every shipment evaluated at inspection stage $s \in \{1, \dots, K-1\}$, the inference engine emits a deterministic 3-part contract:

### Contract 1: Quantile ETA Intervals $[P_{10}, P_{50}, P_{90}]$
Three distinct LightGBM quantile regression heads optimize the pinball loss:
$$\mathcal{L}_{\alpha}(y, \hat{y}) = \max(\alpha (y - \hat{y}), (1 - \alpha)(\hat{y} - y))$$
for target percentiles $\alpha \in \{0.10, 0.50, 0.90\}$.
To guarantee physical validity, predictions undergo monotonic isotonic projection:
$$P_{10}^{(k)} \le P_{50}^{(k)} \le P_{90}^{(k)} \quad \forall k \in \{s+1, \dots, K\}$$

These heads describe single stages. The headline ETA and its interval come from the trip model. The gap between it and the summed stages is spread over the remaining stages in proportion to their P10 to P90 width, except for the part caused by waiting, which goes to the running stage. No stage can end before the time it has already used.

### Contract 2: Calibrated SLA Breach Probability
The feed has no contractual SLA. Let $\tau_{\text{SLA}}$ be the 80th percentile of training-trip overrun, relative to typical duration, at destination stage $K$. Let $m$ and $w$ be the trip model's predicted remaining delay and P10 to P90 width at stage $s$, and $e_1, \dots, e_n$ its out-of-fold errors divided by $w$. The probability is the share of those errors that ends past the threshold:
$$P(\text{Late}) = \frac{\#\{i : \delta^{(s)} + m + w e_i > \tau_{\text{SLA}},\ m + w e_i \ge r\}}{\#\{i : m + w e_i \ge r\}}$$
where $r$ is how far the running stage has already gone past its typical duration. At a stage end nothing has been ruled out and every error counts. The same restricted errors give the median ETA and the 80% arrival interval. While a stage is running the interval is also widened by a margin fitted on held-out trips, because later stages often win time back. At least 20 errors are kept, however long the wait.

### Contract 3: Additive TreeSHAP Variance Attribution
For the predicted median delay residual $\widehat{\Delta d}^{(k)}$, TreeSHAP calculates the exact additive feature contribution $\phi_i$ satisfying the local accuracy axiom:
$$\sum_{i=1}^M \phi_i = \widehat{\Delta d}^{(k)} - \mathbb{E}[\Delta d^{(k)}]$$
The served stage forecast adds the trip-level adjustment described in Contract 1 as a separate term.
These individual feature SHAP values are grouped into 4 high-level operational buckets:
1. **Upstream Inherited Delay**: $\phi_{\text{accumulated\_delay}} + \phi_{\text{delay\_velocity}} + \phi_{\text{upstream\_dwell\_zscore}}$
2. **Port / Hub Congestion Impact**: $\phi_{\text{node\_arrival\_density\_24h}} + \phi_{\text{congestion\_x\_dwell}} + \phi_{\text{queue\_utilization}}$
3. **Customs & Schedule Cutoff Alignment**: $\phi_{\text{hours\_until\_next\_cutoff}} + \phi_{\text{is\_weekend\_arrival}} + \phi_{\text{arrival\_hour\_cyclical}}$
4. **Route & Environmental Resistance**: $\phi_{\text{route\_hist\_delay}} + \phi_{\text{route\_duration\_cv}} + \phi_{\text{carrier\_reliability}}$

---

## 4. Anti-Leakage & Out-of-Time Protocols
1. **Strict Temporal Partitioning**: Training trips arrived by the cutoff and test trips departed after it. Trips on the road at the cutoff are in neither set.
2. **Horizon Information Barrier**: When evaluating prediction at stage $s$, all downstream features ($k > s$) must use dynamically projected timestamps $\hat{T}^{(k)}$ rather than realized actual timestamps $T_{\text{act}}^{(k)}$.
3. **Observed Labels Only**: Every transit and dwell duration comes from departure and arrival scans. Nothing is imputed.

---

## 5. Labels and Typical Durations
Every row of a leg in the feed carries a cutoff scan and the remaining transit time. Adding the two gives the same arrival time on every row of a leg, to within one minute, for all 26,369 legs, and the earliest cutoff scan is the departure. Transit time and hub dwell are therefore observed. No stage is imputed.

- **Journeys:** 2,350 trips with at least three legs and an unbroken chain of hubs (15,648 stages). Trips with a gap in the chain are excluded. Round trips are included.
- **Typical duration:** the feed has no published schedule. Each leg and hub stop is planned at the median of its own earlier trips, as known when the trip departed. With fewer than five earlier trips it falls back to OSRM driving time scaled by the median pace for that vehicle type and distance.
- **Late:** the feed has no contractual SLA. A trip is late when it overruns its typical duration by more than the 80th percentile of training trips.
- **Replay clock:** the workspace is frozen at 3 Oct 2018, 04:26 IST. Status, and the furthest stage a forecast can start from, follow from that instant, so a truck on the road never exposes its outcome.
- **Time zone:** scan times are treated as Indian local time.
