"""
Stage-Cascade TreeSHAP Decomposition Calculator.
Decomposes LightGBM predictions into exact additive feature attributions in hours
and groups them into four logistics operational buckets:
1. Upstream Inherited Delay
2. Port / Hub Congestion Impact
3. Customs / Schedule Cutoff Alignment
4. Route & Resistance Dynamics
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Dict, List, Any, Tuple
import numpy as np
import shap

from src.models.cascade import CENTER_WEIGHTS, FEATURE_COLUMNS, ChainedStageCascadeRegressor


BUCKET_MAPPING = {
    "upstream_delay": [
        "accumulated_delay_at_stage_s",
        "delay_velocity",
        "upstream_dwell_zscore",
        "prev_alpha_k",
        "delay_to_sla_ratio"
    ],
    "hub_congestion": [
        "node_arrival_density_24h",
        "queue_utilization_ratio",
        "littles_law_queue_proxy",
        "congestion_x_baseline_dwell"
    ],
    "cutoff_alignment": [
        "hours_until_next_cutoff",
        "projected_arrival_hour_sin",
        "projected_arrival_hour_cos",
        "is_weekend_arrival",
        "stage_sequence",
        "is_dwell_stage"
    ],
    "route_resistance": [
        "route_hist_delay_rate",
        "route_duration_cv",
        "carrier_reliability_score",
        "remaining_schedule_slack_ratio",
        "corridor_detour_index",
        "sla_allowance",
        "planned_stage_hours",
        "remaining_planned_hours",
        "stage_history_mean_residual",
        "stage_history_recent_residual"
    ]
}


class StageCascadeTreeShapExplainer:
    """
    Computes local and global TreeSHAP attributions across cascade stages,
    blending median (P50) and expectation (mean) heads to guarantee exact additivity
    with the Chained Stage-Cascade predicted P50 residuals.
    """

    def __init__(self, cascade_model: ChainedStageCascadeRegressor):
        self.cascade_model = cascade_model
        self.explainers_p50: Dict[int, shap.TreeExplainer] = {}
        self.explainers_mean: Dict[int, shap.TreeExplainer] = {}
        self.explainers_p90: Dict[int, shap.TreeExplainer] = {}
        self.feature_columns = FEATURE_COLUMNS
        self._init_explainers()

    def _init_explainers(self) -> None:
        for k, stage_model in self.cascade_model.stage_models.items():
            # Build TreeExplainers for median (0.50), expectation (mean), and upper-tail (0.90) models
            self.explainers_p50[k] = shap.TreeExplainer(stage_model.models[0.50])
            self.explainers_mean[k] = shap.TreeExplainer(stage_model.mean_model)
            self.explainers_p90[k] = shap.TreeExplainer(stage_model.models[0.90])

    def explain_stage_prediction(self, stage_seq: int, X_sample: np.ndarray) -> Dict[str, Any]:
        """
        Compute blended TreeSHAP values for stage_seq and return individual & bucketed values.
        X_sample: 2D array of shape (1, num_features).
        Uses CENTER_WEIGHTS so attributions sum to StageQuantileModel's central estimate.
        """
        # Nearest-stage key resolution fallback for unseen or high stage sequence numbers
        k_key = self.cascade_model.resolve_stage_key(stage_seq)
        exp_p50 = self.explainers_p50[k_key]
        exp_mean = self.explainers_mean[k_key]
        exp_p90 = self.explainers_p90[k_key]

        raw_sv_p50 = exp_p50.shap_values(X_sample)
        raw_sv_mean = exp_mean.shap_values(X_sample)
        raw_sv_p90 = exp_p90.shap_values(X_sample)

        sv_p50 = raw_sv_p50[0].flatten() if isinstance(raw_sv_p50, list) else np.array(raw_sv_p50).flatten()
        sv_mean = raw_sv_mean[0].flatten() if isinstance(raw_sv_mean, list) else np.array(raw_sv_mean).flatten()
        sv_p90 = raw_sv_p90[0].flatten() if isinstance(raw_sv_p90, list) else np.array(raw_sv_p90).flatten()

        ev_p50 = float(exp_p50.expected_value if np.isscalar(exp_p50.expected_value) else exp_p50.expected_value[0])
        ev_mean = float(exp_mean.expected_value if np.isscalar(exp_mean.expected_value) else exp_mean.expected_value[0])
        ev_p90 = float(exp_p90.expected_value if np.isscalar(exp_p90.expected_value) else exp_p90.expected_value[0])

        # Blended SHAP values and base expected value matching calibrated_p50
        w50, w_mean, w90 = CENTER_WEIGHTS
        sv_blended = w50 * sv_p50 + w_mean * sv_mean + w90 * sv_p90
        ev_blended = w50 * ev_p50 + w_mean * ev_mean + w90 * ev_p90

        feature_shaps = {col: float(sv_blended[i]) for i, col in enumerate(self.feature_columns)}

        # Aggregate into four operational buckets
        bucketed_shaps = {
            "upstream_inherited_delay_hours": round(sum(feature_shaps.get(f, 0.0) for f in BUCKET_MAPPING["upstream_delay"]), 3),
            "hub_congestion_hours": round(sum(feature_shaps.get(f, 0.0) for f in BUCKET_MAPPING["hub_congestion"]), 3),
            "customs_cutoff_hours": round(sum(feature_shaps.get(f, 0.0) for f in BUCKET_MAPPING["cutoff_alignment"]), 3),
            "route_resistance_hours": round(sum(feature_shaps.get(f, 0.0) for f in BUCKET_MAPPING["route_resistance"]), 3),
        }

        total_attribution = sum(bucketed_shaps.values())
        predicted_residual = ev_blended + total_attribution

        return {
            "stage_sequence": stage_seq,
            "base_value_hours": round(ev_blended, 3),
            "predicted_residual_hours": round(predicted_residual, 3),
            "bucketed_attributions": bucketed_shaps,
            "top_features": sorted(feature_shaps.items(), key=lambda x: abs(x[1]), reverse=True)[:6]
        }