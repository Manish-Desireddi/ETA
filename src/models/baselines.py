"""
Baseline Models for Logistics ETA & Delay Prediction:
1. Baseline 1: Naive Constant-Offset Heuristic (Empirical Stage Mean Residuals)
2. Baseline 2: Flat Monolithic LightGBM Regressor (Predicts End-to-End Total Delay from Origin Features)
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import polars as pl


class NaiveConstantOffsetBaseline:
    """
    Baseline 1: Predicts stage duration residual as the empirical mean of historical residuals
    for each stage sequence. Dynamically infers stage topology from training data.
    """

    def __init__(self):
        self.stage_means: Dict[int, float] = {}
        self.stage_sequences: List[int] = [1, 2, 3, 4, 5]

    def fit(self, train_df: pl.DataFrame) -> None:
        self.stage_sequences = sorted(train_df["target_stage_seq"].unique().to_list())
        for k in self.stage_sequences:
            stage_k = train_df.filter(pl.col("target_stage_seq") == k)
            mean_res = float(stage_k["target_residual_hours"].mean()) if len(stage_k) > 0 else 0.0
            self.stage_means[k] = mean_res

    def predict_stage_residual(self, stage_seq: int) -> float:
        return self.stage_means.get(stage_seq, 0.2)

    def predict_journey(self, inspection_stage: int) -> float:
        """
        Sum of expected residuals for remaining stages from inspection_stage + 1 onwards.
        """
        return sum(self.predict_stage_residual(k) for k in self.stage_sequences if k > inspection_stage)


class FlatMonolithicLightGBM:
    """
    Baseline 2: Flat monolithic gradient boosted trees predicting total end-to-end delay
    using static origin features (no stage-by-stage propagation or dynamic queue updates).
    """

    def __init__(self):
        self.model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbosity=-1
        )
        self.feature_cols = [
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
            "carrier_reliability_score"
        ]

    def fit(self, train_df: pl.DataFrame) -> None:
        # Fit on Stage 1 origin feature records predicting total_delay_hours
        origin_train = train_df.filter(pl.col("target_stage_seq") == 1)
        X = origin_train.select(self.feature_cols).to_numpy()
        y = origin_train["total_delay_hours"].to_numpy()
        self.model.fit(X, y)

    def predict(self, test_df: pl.DataFrame) -> np.ndarray:
        origin_test = test_df.filter(pl.col("target_stage_seq") == 1)
        X = origin_test.select(self.feature_cols).to_numpy()
        return self.model.predict(X)