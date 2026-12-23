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
    "is_dwell_stage",
    "planned_stage_hours",
    "remaining_planned_hours",
    "stage_history_mean_residual",
    "stage_history_recent_residual"
]

# Weights of the (median, mean, P90) heads in the central estimate. Stage residuals are right-
# skewed, so summing pure medians along the chain under-predicts the journey total. Chosen by MAE
# on a chronological split inside the training window; the test window was not consulted.
CENTER_WEIGHTS = (0.80, 0.20, 0.00)
# Below this many rows a stage borrows the nearest fitted model of the same stage type.
MIN_STAGE_ROWS = 100
# Horizons with fewer calibration rollouts share one pooled interval.
MIN_CALIBRATION_ROLLOUTS = 100
# Shortest stage a forecast may contain. Applied to the residual itself so delay and ETA agree.
MIN_STAGE_HOURS = 0.05


def _booster_predict(model: lgb.LGBMRegressor, X: np.ndarray) -> np.ndarray:
    # The sklearn wrapper's validation and thread pool dominate at the 1-50 row batches used here.
    return model.booster_.predict(X, num_threads=1)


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
        The central estimate blends the heads with CENTER_WEIGHTS.
        """
        raw_p10 = _booster_predict(self.models[0.10], X)
        raw_p50 = _booster_predict(self.models[0.50], X)
        raw_p90 = _booster_predict(self.models[0.90], X)
        mean_pred = _booster_predict(self.mean_model, X)

        w50, w_mean, w90 = CENTER_WEIGHTS
        calibrated_p50 = w50 * raw_p50 + w_mean * mean_pred + w90 * raw_p90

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
        # horizon -> (lo_ratio, hi_ratio): normalized conformal offsets of the remaining-delay
        # error relative to the summed per-stage P10-P90 spread, learned from out-of-fold rollouts.
        self.interval_ratios: Dict[int, Tuple[float, float]] = {}
        # Platt parameters (slope, intercept) mapping the SLA z-score to breach probability,
        # fitted on out-of-fold rollouts; replaces the uncalibrated Gaussian tail.
        self.tail_platt: Optional[Tuple[float, float]] = None

    def fit(self, train_df: pl.DataFrame) -> None:
        """
        Fit independent quantile regressors for each stage sequence k present in train_df.
        Sparse late stages borrow the nearest model of the same type (see resolve_stage_key).
        """
        all_sequences = sorted(train_df["target_stage_seq"].unique().to_list())
        counts = dict(train_df.group_by("target_stage_seq").len().iter_rows())
        self.stage_sequences = [k for k in all_sequences if counts[k] >= MIN_STAGE_ROWS]

        self.num_stages = max(all_sequences) if all_sequences else 5
        self.stage_models = {k: StageQuantileModel(k) for k in self.stage_sequences}

        for k in self.stage_sequences:
            stage_df = train_df.filter(pl.col("target_stage_seq") == k)
            X = stage_df.select(self.feature_columns).to_numpy()
            y = stage_df["target_residual_hours"].to_numpy()
            self.stage_models[k].fit(X, y)

    def fit_rollout_aware(
        self,
        train_df: pl.DataFrame,
        feature_extractor,
        shipments: Dict[str, dict],
        stages_by_shipment: Dict[str, List[dict]],
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """
        Two-stage fit that closes the train/inference gap of the chain.

        Plain fit() trains each stage on TRUE upstream state, but inference conditions on the
        model's own PREDICTED upstream state, so errors compound unseen. Here, shipment-grouped
        out-of-fold cascades are rolled out on held-out training shipments; the predicted-state
        features (with the true stage residual as target) augment the stage training sets.
        The same OOF rollouts calibrate remaining-delay intervals (normalized split conformal),
        because summing per-stage quantiles assumes perfectly correlated stage errors.
        """
        from sklearn.model_selection import GroupKFold

        ids = sorted(
            sid for sid in train_df["shipment_id"].unique().to_list()
            if sid in shipments and sid in stages_by_shipment
        )
        aug_rows: List[Dict[str, float]] = []
        calib: Dict[int, List[Tuple[float, float]]] = {}
        tail_samples: List[Tuple[int, float, float, float, float, int]] = []
        id_arr = np.array(ids)
        for tr_idx, ho_idx in GroupKFold(n_splits=n_splits).split(id_arr, groups=id_arr):
            fold_model = ChainedStageCascadeRegressor()
            fold_model.fit(train_df.filter(pl.col("shipment_id").is_in(id_arr[tr_idx].tolist())))
            for sid in id_arr[ho_idx]:
                ship, stages = shipments[sid], stages_by_shipment[sid]
                sched = {int(st["stage_sequence"]): float(st["scheduled_duration_hours"]) for st in stages}
                for h in range(1, len(stages)):
                    roll = fold_model.rollout_cascade(
                        feature_extractor, ship, stages[:h], h, sched, stages,
                        capture_features=True, loo=True
                    )
                    if not roll:
                        continue
                    actual_rem = sum(float(st["duration_residual_hours"]) for st in stages[h:])
                    p50_sum = sum(float(r["predicted_residual_p50"]) for r in roll)
                    spread = max(0.5, sum(float(r["predicted_residual_p90"]) - float(r["predicted_residual_p10"]) for r in roll))
                    calib.setdefault(h, []).append((actual_rem - p50_sum, spread))
                    allowance = max(0.5, float(ship["sla_target_hours"]) - float(ship["total_scheduled_duration_hours"]))
                    acc = float(stages[h - 1]["accumulated_delay_hours"])
                    tail_samples.append((h, acc, allowance, p50_sum, spread, int(acc + actual_rem > allowance)))
                    for r in roll:
                        k = int(r["stage_sequence"])
                        if k == h + 1:
                            continue  # identical to the teacher-forced row already in train_df
                        row = dict(r["_features"])
                        row["target_stage_seq"] = k
                        row["target_residual_hours"] = float(stages[k - 1]["duration_residual_hours"])
                        aug_rows.append(row)

        cols = self.feature_columns + ["target_stage_seq", "target_residual_hours"]
        base = train_df.select(cols).cast(pl.Float64)
        if aug_rows:
            aug = pl.DataFrame(aug_rows).select(cols).cast(pl.Float64)
            combined = pl.concat([base, aug])
        else:
            combined = base
        combined = combined.with_columns(pl.col("target_stage_seq").cast(pl.Int64))
        self.fit(combined)

        self.interval_ratios = {}
        for h, own in calib.items():
            pairs = own if len(own) >= MIN_CALIBRATION_ROLLOUTS else [
                p for other, ps in calib.items() if other >= h - 2 for p in ps
            ]
            ratios = np.array([res / sp for res, sp in pairs])
            self.interval_ratios[h] = (
                float(min(0.0, np.quantile(ratios, 0.10))),
                float(max(0.0, np.quantile(ratios, 0.90))),
            )

        # Platt-scale the SLA z-score on OOF rollouts, using the just-learned interval ratios.
        from sklearn.linear_model import LogisticRegression
        z_vals, labels = [], []
        for h, acc, allowance, p50_sum, spread, label in tail_samples:
            lo, hi = self.interval_ratios[h]
            sigma = max(0.40, (hi - lo) * spread / 2.563)
            z_vals.append((allowance - acc - p50_sum) / sigma)
            labels.append(label)
        if len(set(labels)) > 1:
            lr = LogisticRegression(C=10.0).fit(np.array(z_vals).reshape(-1, 1), np.array(labels))
            self.tail_platt = (float(lr.coef_[0][0]), float(lr.intercept_[0]))
        return {"n_augmented_rows": len(aug_rows), "n_base_rows": len(base)}

    def calibrated_tail(self, z_sla: float) -> Optional[float]:
        """P(total delay > SLA allowance) from the Platt-scaled z-score; None if uncalibrated."""
        platt = getattr(self, "tail_platt", None)
        if platt is None:
            return None
        return float(1.0 / (1.0 + np.exp(-(platt[0] * z_sla + platt[1]))))

    def total_interval_offsets(self, rollout: List[dict], inspection_stage: int) -> Tuple[float, float]:
        """
        (lo, hi) offsets to add to the summed P50 remaining delay for an 80% interval.
        Uses OOF-calibrated ratios scaled by the rollout's own spread so stress scenarios widen.
        Falls back to summed per-stage quantile offsets for an uncalibrated model.
        """
        if not rollout:
            return 0.0, 0.0
        ratios = getattr(self, "interval_ratios", None)
        if not ratios:
            return (
                sum(float(r["predicted_residual_p10"]) - float(r["predicted_residual_p50"]) for r in rollout),
                sum(float(r["predicted_residual_p90"]) - float(r["predicted_residual_p50"]) for r in rollout),
            )
        spread = max(0.5, sum(float(r["predicted_residual_p90"]) - float(r["predicted_residual_p10"]) for r in rollout))
        h = min(ratios.keys(), key=lambda x: abs(x - inspection_stage))
        lo, hi = ratios[h]
        return lo * spread, hi * spread

    def predict_stage(self, stage_seq: int, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict [P10, P50, P90] duration residuals for stage k.
        """
        return self.stage_models[self.resolve_stage_key(stage_seq)].predict_quantiles(X)

    def resolve_stage_key(self, stage_seq: int) -> int:
        """Odd stages are transit and even stages dwell, so a stand-in must share parity."""
        if stage_seq in self.stage_models:
            return stage_seq
        same_type = [k for k in self.stage_models if k % 2 == stage_seq % 2] or list(self.stage_models)
        return min(same_type, key=lambda k: abs(k - stage_seq))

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
        speed_mult: float = 1.0,
        capture_features: bool = False,
        loo: bool = False
    ) -> List[dict]:
        """
        Sequentially roll out downstream predictions for remaining stages.
        Dynamically updates arrival timestamps, cutoff distances, and node queue densities.
        Applies physical perturbation stress when multipliers differ from neutral defaults (1.0, 0.0, 1.0).
        """
        rollout_stages = []
        simulated_completed = list(completed_stages)

        adverse = congestion_mult >= 1.0 and dwell_offset_hrs >= 0.0 and speed_mult <= 1.0
        favourable = congestion_mult <= 1.0 and dwell_offset_hrs <= 0.0 and speed_mult >= 1.0
        neutral_residual: Dict[int, float] = {}
        if adverse != favourable:
            neutral = self.rollout_cascade(
                feature_extractor, shipment, completed_stages, inspection_stage, stage_schedules, stages_meta
            )
            neutral_residual = {int(r["stage_sequence"]): float(r["duration_residual_hours"]) for r in neutral}

        meta_by_k: Dict[int, dict] = {}
        if stages_meta:
            for st in stages_meta:
                meta_by_k[int(st["stage_sequence"])] = st

        scenario_shift = 0.0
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

        # Inspection time: telemetry after this instant is unobservable when rolling forward.
        as_of_ts = current_end_ts
        if getattr(as_of_ts, "tzinfo", None) is not None:
            as_of_ts = as_of_ts.replace(tzinfo=None)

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
                stage_type=stage_type,
                as_of_ts=as_of_ts,
                exclude_shipment_id=shipment.get("shipment_id") if loo else None,
                target_nodes=(from_node, to_node)
            )
            captured = dict(feat_dict) if capture_features else None

            def _perturbed_row(cm: float) -> np.ndarray:
                f = dict(feat_dict)
                if abs(cm - 1.0) > 1e-4:
                    f["node_arrival_density_24h"] *= cm
                    f["queue_utilization_ratio"] = min(0.95, f["queue_utilization_ratio"] * cm)
                    f["congestion_x_baseline_dwell"] = f["node_arrival_density_24h"] * sched_dur

                if stage_type == "TRANSIT" and abs(speed_mult - 1.0) > 1e-4:
                    f["corridor_detour_index"] = max(0.5, f["corridor_detour_index"] * (1.0 / max(0.25, speed_mult)))
                    f["delay_velocity"] = f["delay_velocity"] / max(0.25, speed_mult)

                if stage_type == "DWELL" and abs(dwell_offset_hrs) > 1e-4:
                    f["upstream_dwell_zscore"] += dwell_offset_hrs / max(0.5, sched_dur)
                    f["congestion_x_baseline_dwell"] = f["node_arrival_density_24h"] * max(0.5, sched_dur + dwell_offset_hrs)
                    f["hours_until_next_cutoff"] = max(0.0, f["hours_until_next_cutoff"] - max(0.0, dwell_offset_hrs))

                if abs(scenario_shift) > 1e-6:
                    # Slack only erodes by the delay the scenario itself added upstream.
                    slack_adj = scenario_shift / max(1.0, float(shipment.get("total_scheduled_duration_hours", 20.0)))
                    f["remaining_schedule_slack_ratio"] = max(-1.0, min(1.0, f["remaining_schedule_slack_ratio"] - slack_adj))
                return np.array([[f[col] for col in self.feature_columns]])

            model_input = _perturbed_row(congestion_mult)

            # 2. Predict base quantiles
            if abs(congestion_mult - 1.0) > 1e-4:
                # Trees respond to the congestion features non-monotonically, so a raw point
                # prediction can show more congestion lowering delay. The effect is taken as the
                # running extremum of the response along the 1 -> congestion_mult path, which is
                # monotone in the slider by construction.
                grid = np.linspace(1.0, congestion_mult, max(2, int(abs(congestion_mult - 1.0) / 0.1) + 1))
                X_grid = np.vstack([_perturbed_row(float(m)) for m in grid])
                g10, g50, g90 = self.predict_stage(k, X_grid)
                d50 = g50 - g50[0]
                env = np.maximum.accumulate(d50) if congestion_mult > 1.0 else np.minimum.accumulate(d50)
                shift = float(env[-1] - d50[-1])
                p10_base = float(g10[-1]) + shift
                p50_base = float(g50[-1]) + shift
                p90_base = float(g90[-1]) + shift
            else:
                p10, p50, p90 = self.predict_stage(k, model_input)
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

            p50_res = max(p50_res, MIN_STAGE_HOURS - sched_dur)

            # A one-directional scenario also shifts the inputs of later stages, where tree noise can
            # answer with the opposite sign. No stage may improve under stress or worsen under relief.
            if k in neutral_residual:
                bound = max if adverse else min
                p50_res = bound(p50_res, neutral_residual[k])

            if abs(congestion_mult - 1.0) > 1e-4 or abs(speed_mult - 1.0) > 1e-4 or abs(dwell_offset_hrs) > 1e-4:
                _, neutral_p50, _ = self.predict_stage(k, np.array([[feat_dict[col] for col in self.feature_columns]]))
                scenario_shift += p50_res - float(neutral_p50[0])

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
                p10_res = min(p10_base, p50_res)
                p90_res = max(p90_base, p50_res)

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
            actual_dur_p50 = sched_dur + p50_res
            proj_end_ts = current_end_ts + datetime.timedelta(hours=actual_dur_p50)
            proj_p10_ts = current_end_ts + datetime.timedelta(hours=max(MIN_STAGE_HOURS, sched_dur + p10_res))
            proj_p90_ts = current_end_ts + datetime.timedelta(hours=sched_dur + p90_res)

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
                "is_imputed_flag": False,
                "model_input": model_input
            }

            if captured is not None:
                predicted_stage["_features"] = captured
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