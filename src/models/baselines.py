"""
Baseline Models for Logistics ETA & Delay Prediction:
1. Baseline 1: Naive Constant-Offset Heuristic (Empirical Stage Mean Residuals)
2. Baseline 2: Direct per-horizon LightGBM on the same features as the cascade
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import polars as pl

from src.models.cascade import FEATURE_COLUMNS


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


class DirectHorizonLightGBM:
    """
    Baseline 2: one LightGBM per horizon predicting the remaining delay in a single step. It gets
    the cascade's inputs plus an aggregate of the corridor / hub history of every remaining stage,
    which the cascade reads stage by stage. Without that the comparison would credit chaining for
    what is really extra information.
    """

    def __init__(self):
        self.models: Dict[int, lgb.LGBMRegressor] = {}

    @staticmethod
    def downstream_context(extractor, stages: List[dict], horizon: int) -> List[float]:
        now = stages[horizon - 1]["actual_end_ts"]
        remaining = stages[horizon:]
        history = [
            extractor.stage_history_residual(st["stage_type"], st["from_node"], st["to_node"], now)
            for st in remaining
        ]
        return [
            sum(long_run for long_run, _ in history),
            sum(recent for _, recent in history),
            float(len(remaining)),
            sum(float(st["scheduled_duration_hours"]) for st in remaining if st["stage_type"] == "DWELL"),
        ]

    def fit(self, train_df: pl.DataFrame, horizons: List[int], extractor, stages_by_shipment: Dict[str, List[dict]]) -> None:
        for h in horizons:
            rows = train_df.filter(pl.col("target_stage_seq") == h + 1)
            y = (rows["total_delay_hours"] - rows["accumulated_delay_at_stage_s"]).to_numpy()
            context = np.array([
                self.downstream_context(extractor, stages_by_shipment[sid], h) for sid in rows["shipment_id"]
            ])
            self.models[h] = lgb.LGBMRegressor(
                objective="l1", n_estimators=120, learning_rate=0.04, num_leaves=24,
                min_child_samples=15, subsample=0.85, colsample_bytree=0.85,
                random_state=42, verbosity=-1
            ).fit(np.hstack([rows.select(FEATURE_COLUMNS).to_numpy(), context]), y)

    def predict(self, horizon: int, X: np.ndarray, context: List[float]) -> np.ndarray:
        return self.models[horizon].booster_.predict(np.hstack([X, [context]]), num_threads=1)
