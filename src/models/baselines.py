"""
Stage-mean heuristic baseline for remaining-delay prediction.
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Dict, List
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
