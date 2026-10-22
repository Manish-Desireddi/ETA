"""
Chained Stage-Cascade LightGBM Quantile Regression Engine.
Predicts stage duration residuals Delta d^(k) sequentially across stages k in {1, ..., K}
with quantile heads (alpha in {0.10, 0.50, 0.90}) and monotonic isotonic projection
guaranteeing non-crossing intervals (P10 <= P50 <= P90).
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Dict, List, Tuple, Optional, Any
import datetime
import lightgbm as lgb
import numpy as np
import polars as pl


FEATURE_COLUMNS = [
    "accumulated_delay_at_stage_s",
    "delay_velocity",
    "remaining_schedule_slack_ratio",
    "upstream_dwell_zscore",
    "prev_alpha_k",
    "projected_arrival_hour_sin",
    "projected_arrival_hour_cos",
    "is_weekend_arrival",
    "hours_until_next_cutoff",
    "node_arrival_density_24h",
    "queue_utilization_ratio",
    "littles_law_queue_proxy",
    "congestion_x_baseline_dwell",
    "corridor_detour_index",
    "route_hist_delay_rate",
    "route_duration_cv",
    "carrier_reliability_score",
    "sla_allowance",
    "delay_to_sla_ratio",
    "stage_sequence",
    "is_dwell_stage"
]


class StageQuantileModel:
    """
    LightGBM Quantile Heads for an individual stage k predicting Delta d^(k)
    at alpha = 0.10, 0.50, and 0.90, paired with an L2 regression head for
    optimal expectation calibration (minimizing both MAE and RMSE).
    """

    def __init__(self, stage_seq: int):
        self.stage_seq = stage_seq
        self.models: Dict[float, lgb.LGBMRegressor] = {}
        for alpha in [0.10, 0.50, 0.90]:
            self.models[alpha] = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=24,
                min_child_samples=15,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42 + int(alpha * 100),
                verbosity=-1
            )
        # L2 regression head for unbiased conditional mean estimation
        self.mean_model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=24,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=-1
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        child_samples = max(3, min(15, len(X) // 8))
        for alpha, model in self.models.items():
            model.set_params(min_child_samples=child_samples)
            model.fit(X, y)
        self.mean_model.set_params(min_child_samples=child_samples)
        self.mean_model.fit(X, y)

    def predict_quantiles(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict [p10, p50, p90] and apply monotonic sorting projection to prevent crossing.
        Calibrates P50 with conditional expectation and upper-tail weighting (0.50*P50 + 0.35*Mean + 0.15*P90)
        to optimize both MAE and asymmetric late-arrival cost.
        """
        raw_p10 = self.models[0.10].predict(X)
        raw_p50 = self.models[0.50].predict(X)
        raw_p90 = self.models[0.90].predict(X)
        mean_pred = self.mean_model.predict(X)

        # Calibrated P50 balances median, expectation, and upper-tail risk
        calibrated_p50 = 0.50 * raw_p50 + 0.35 * mean_pred + 0.15 * raw_p90

        # Monotonic sorting projection: sort row-wise to guarantee P10 <= P50 <= P90
        p10 = np.minimum(raw_p10, calibrated_p50)
        p90 = np.maximum(raw_p90, calibrated_p50)
        stacked = np.column_stack([p10, calibrated_p50, p90])
        sorted_quantiles = np.sort(stacked, axis=1)

        return sorted_quantiles[:, 0], sorted_quantiles[:, 1], sorted_quantiles[:, 2]


class ChainedStageCascadeRegressor:
    """
    Primary Chained Stage-Cascade Architecture (M_1 -> M_2 -> ... -> M_K).
    Downstream predictions dynamically condition on upstream predicted states and delays.
    Supports arbitrary number of stages K inferred from training data.
    """

    def __init__(self, num_stages: int = 5):
        self.num_stages = num_stages
        self.stage_sequences = list(range(1, num_stages + 1))
        self.stage_models: Dict[int, StageQuantileModel] = {
            k: StageQuantileModel(k) for k in self.stage_sequences
        }
        self.feature_columns = FEATURE_COLUMNS

    def fit(self, train_df: pl.DataFrame) -> None:
        """
        Fit independent quantile regressors for each stage sequence k present in train_df.
        Stages with fewer than 5 samples inherit predictions from the nearest fitted stage model.
        """
        all_sequences = sorted(train_df["target_stage_seq"].unique().to_list())
        # Minimum 5 samples required for robust quantile tree splitting
        self.stage_sequences = [
            k for k in all_sequences 
            if len(train_df.filter(pl.col("target_stage_seq") == k)) >= 5
        ]
        if not self.stage_sequences:
            self.stage_sequences = all_sequences

        self.num_stages = max(all_sequences) if all_sequences else 5
        self.stage_models = {k: StageQuantileModel(k) for k in self.stage_sequences}

        for k in self.stage_sequences:
            stage_df = train_df.filter(pl.col("target_stage_seq") == k)
            X = stage_df.select(self.feature_columns).to_numpy()
            y = stage_df["target_residual_hours"].to_numpy()
            self.stage_models[k].fit(X, y)

    def predict_stage(self, stage_seq: int, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict [P10, P50, P90] duration residuals for stage k.
        """
        if stage_seq not in self.stage_models:
            # Fallback to nearest stage model if not specifically fitted
            nearest_k = min(self.stage_models.keys(), key=lambda x: abs(x - stage_seq))
            return self.stage_models[nearest_k].predict_quantiles(X)
        return self.stage_models[stage_seq].predict_quantiles(X)

    def rollout_cascade(
        self,
        feature_extractor,
        shipment: dict,
        completed_stages: List[dict],
        inspection_stage: int,
        stage_schedules: Optional[Dict[int, float]] = None,
        stages_meta: Optional[List[dict]] = None,
        congestion_mult: float = 1.0,
        dwell_offset_hrs: float = 0.0,
        speed_mult: float = 1.0
    ) -> List[dict]:
        """
        Sequentially roll out downstream predictions for remaining stages.
        Dynamically updates arrival timestamps, cutoff distances, and node queue densities.
        Applies physical perturbation stress when multipliers differ from neutral defaults (1.0, 0.0, 1.0).
        """
        rollout_stages = []
        simulated_completed = list(completed_stages)

        meta_by_k: Dict[int, dict] = {}
        if stages_meta:
            for st in stages_meta:
                meta_by_k[int(st["stage_sequence"])] = st

        # Current accumulated delay & timestamp from latest completed stage
        if simulated_completed:
            current_delay = float(simulated_completed[-1]["accumulated_delay_hours"])
            current_end_ts = simulated_completed[-1]["actual_end_ts"]
            if hasattr(current_end_ts, "to_pydatetime"):
                current_end_ts = current_end_ts.to_pydatetime()
            elif isinstance(current_end_ts, str):
                current_end_ts = datetime.datetime.fromisoformat(current_end_ts.replace("Z", "+00:00"))
        else:
            current_delay = 0.0
            current_end_ts = shipment["scheduled_departure_ts"]
            if hasattr(current_end_ts, "to_pydatetime"):
                current_end_ts = current_end_ts.to_pydatetime()
            elif isinstance(current_end_ts, str):
                current_end_ts = datetime.datetime.fromisoformat(current_end_ts.replace("Z", "+00:00"))

        if stages_meta:
            future_sequences = sorted([int(st["stage_sequence"]) for st in stages_meta if int(st["stage_sequence"]) > inspection_stage])
        else:
            future_sequences = [seq for seq in self.stage_sequences if seq > inspection_stage]

        for k in future_sequences:
            st_meta = meta_by_k.get(k, {})
            from_node = st_meta.get("from_node", shipment.get("origin_node", "NODE_ORIGIN"))
            to_node = st_meta.get("to_node", shipment.get("destination_node", "NODE_DEST"))
            default_type = "DWELL" if k % 2 == 0 else "TRANSIT"
            stage_type = st_meta.get("stage_type", default_type)
            stage_name = st_meta.get("stage_name", f"Stage {k} ({stage_type.capitalize()})")

            if stage_schedules and k in stage_schedules:
                sched_dur = float(stage_schedules[k])
            elif "scheduled_duration_hours" in st_meta:
                sched_dur = float(st_meta["scheduled_duration_hours"])
            else:
                sched_dur = 2.0 if stage_type == "DWELL" else 1.5

            # 1. Extract dynamic features conditioned on current_end_ts and actual stage scheduled duration
            feat_dict = feature_extractor.extract_features_for_stage(
                shipment=shipment,
                completed_stages=simulated_completed,
                target_stage_seq=k,
                projected_start_ts=current_end_ts,
                target_stage_sched_duration=sched_dur,
                stage_type=stage_type
            )

            # Apply slider perturbations natively into feature vector before model evaluation
            if abs(congestion_mult - 1.0) > 1e-4:
                feat_dict["node_arrival_density_24h"] *= congestion_mult
                feat_dict["queue_utilization_ratio"] = min(0.95, feat_dict["queue_utilization_ratio"] * congestion_mult)
                feat_dict["congestion_x_baseline_dwell"] = feat_dict["node_arrival_density_24h"] * sched_dur

            if stage_type == "TRANSIT" and abs(speed_mult - 1.0) > 1e-4:
                feat_dict["corridor_detour_index"] = max(0.5, feat_dict["corridor_detour_index"] * (1.0 / max(0.25, speed_mult)))
                feat_dict["delay_velocity"] = feat_dict["delay_velocity"] / max(0.25, speed_mult)

            if stage_type == "DWELL" and abs(dwell_offset_hrs) > 1e-4:
                feat_dict["upstream_dwell_zscore"] += dwell_offset_hrs / max(0.5, sched_dur)
                feat_dict["congestion_x_baseline_dwell"] = feat_dict["node_arrival_density_24h"] * max(0.5, sched_dur + dwell_offset_hrs)
                feat_dict["hours_until_next_cutoff"] = max(0.0, feat_dict["hours_until_next_cutoff"] - max(0.0, dwell_offset_hrs))

            if abs(speed_mult - 1.0) > 1e-4 or abs(dwell_offset_hrs) > 1e-4:
                slack_adj = current_delay / max(1.0, float(shipment.get("total_scheduled_duration_hours", 20.0)))
                feat_dict["remaining_schedule_slack_ratio"] = max(-1.0, min(1.0, feat_dict["remaining_schedule_slack_ratio"] - slack_adj))

            X = np.array([[feat_dict[col] for col in self.feature_columns]])

            # 2. Predict base quantiles
            p10, p50, p90 = self.predict_stage(k, X)
            p10_base = float(p10[0])
            p50_base = float(p50[0])
            p90_base = float(p90[0])

            p50_res = p50_base
            # Apply linehaul velocity multiplier to transit stages
            if stage_type == "TRANSIT" and abs(speed_mult - 1.0) > 1e-4:
                p50_res = (p50_res + sched_dur) / max(0.1, speed_mult) - sched_dur
            # Apply dwell offset hours to dwell stages
            elif stage_type == "DWELL" and abs(dwell_offset_hrs) > 1e-4:
                p50_res += dwell_offset_hrs

            # Quantile dispersion scales organically under disruption stress
            if abs(congestion_mult - 1.0) > 1e-4 or abs(speed_mult - 1.0) > 1e-4 or abs(dwell_offset_hrs) > 1e-4:
                stress_dispersion = max(
                    1.0,
                    0.35 * congestion_mult + 0.35 / max(0.2, speed_mult) + 0.1 * max(0.0, dwell_offset_hrs)
                )
                spread_low = (p50_base - p10_base) * stress_dispersion
                spread_high = (p90_base - p50_base) * stress_dispersion
                p10_res = p50_res - spread_low
                p90_res = p50_res + spread_high
            else:
                p10_res = p10_base
                p90_res = p90_base

            # 3. Dynamic propagation mechanics: local alpha_k
            prev_cum_delay = current_delay
            current_delay += p50_res

            if k == 1:
                # Stage 1 origin stage: no prior delay exists to amplify
                alpha_k = 1.0
            elif current_delay <= 0.05 or p50_res <= -0.05:
                # Ahead of schedule or schedule recovery
                alpha_k = min(0.95, max(0.10, 1.0 + (p50_res / max(1.0, abs(prev_cum_delay)))))
            elif current_delay > 0.10 and p50_res > 0.05:
                # Compounding delay strictly when upstream delay exists
                if prev_cum_delay > 0.05:
                    alpha_k = max(1.0, min(4.0, current_delay / max(0.5, prev_cum_delay)))
                else:
                    alpha_k = 1.0
            else:
                alpha_k = 1.0

            # 4. Projected timestamps
            actual_dur_p50 = max(0.2, sched_dur + p50_res)
            proj_end_ts = current_end_ts + datetime.timedelta(hours=actual_dur_p50)
            proj_p10_ts = current_end_ts + datetime.timedelta(hours=max(0.1, sched_dur + p10_res))
            proj_p90_ts = current_end_ts + datetime.timedelta(hours=max(0.3, sched_dur + p90_res))

            predicted_stage = {
                "stage_sequence": k,
                "stage_name": stage_name,
                "stage_type": stage_type,
                "from_node": from_node,
                "to_node": to_node,
                "is_completed": False,
                "scheduled_duration_hours": sched_dur,
                "actual_duration_hours": actual_dur_p50,
                "duration_residual_hours": p50_res,
                "accumulated_delay_hours": current_delay,
                "delay_velocity_hours": p50_res,
                "alpha_k": alpha_k,
                "predicted_residual_p10": p10_res,
                "predicted_residual_p50": p50_res,
                "predicted_residual_p90": p90_res,
                "projected_start_ts": current_end_ts,
                "projected_end_ts": proj_end_ts,
                "p10_end_ts": proj_p10_ts,
                "p90_end_ts": proj_p90_ts,
                "is_imputed_flag": False
            }

            rollout_stages.append(predicted_stage)

            # Append to simulated completed history to feed next stage in chain
            simulated_completed.append({
                "stage_sequence": k,
                "accumulated_delay_hours": current_delay,
                "delay_velocity_hours": p50_res,
                "alpha_k": alpha_k,
                "actual_duration_hours": actual_dur_p50,
                "scheduled_duration_hours": sched_dur,
                "actual_end_ts": proj_end_ts,
                "to_node": to_node,
                "from_node": from_node
            })

            current_end_ts = proj_end_ts

        return rollout_stages