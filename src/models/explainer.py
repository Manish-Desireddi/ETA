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

from typing import Any, Dict
import numpy as np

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
        self.feature_columns = FEATURE_COLUMNS

    def explain_stage_prediction(self, stage_seq: int, X_sample: np.ndarray) -> Dict[str, Any]:
        """
        Compute blended TreeSHAP values for stage_seq and return individual & bucketed values.
        X_sample: 2D array of shape (1, num_features).
        Uses CENTER_WEIGHTS so attributions sum to StageQuantileModel's central estimate.
        """
        # Nearest-stage key resolution fallback for unseen or high stage sequence numbers
        k_key = self.cascade_model.resolve_stage_key(stage_seq)
        stage = self.cascade_model.stage_models[k_key]
        # LightGBM's own TreeSHAP: same values as the shap package, without its import and
        # per-tree setup, which cost seconds on a small container. The last column is the base value.
        contributions = sum(
            weight * head.booster_.predict(X_sample, pred_contrib=True, num_threads=1)[0]
            for weight, head in zip(CENTER_WEIGHTS, (stage.models[0.50], stage.mean_model, stage.models[0.90]))
            if weight > 0.0
        )
        sv_blended, ev_blended = contributions[:-1], float(contributions[-1])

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