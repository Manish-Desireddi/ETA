"""
Platt-Calibrated SLA Breach Probability Classifier.
Predicts P(delta^(K) > tau_SLA) with calibrated probabilities via GroupKFold Sigmoid / Platt scaling.
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import List
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold

from src.models.cascade import FEATURE_COLUMNS


class CalibratedSLABreachClassifier:
    """
    Predicts the calibrated probability of destination SLA breach:
        P(delta^(K) > tau_SLA | X_s)
    Uses LightGBM as base estimator and Platt (sigmoid) calibration over
    shipment-grouped cross-validation folds to eliminate cross-stage leakage.
    """

    def __init__(self):
        self.base_estimator = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=-1
        )
        self.calibrated_model = None
        self.feature_columns = FEATURE_COLUMNS

    def fit(self, train_df: pl.DataFrame) -> None:
        X = train_df.select(self.feature_columns).to_numpy()
        y = train_df["final_sla_breached"].to_numpy().astype(int)
        groups = train_df["shipment_id"].to_numpy()

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(X, y, groups=groups))

        self.calibrated_model = CalibratedClassifierCV(
            estimator=self.base_estimator,
            method="sigmoid",
            cv=splits
        )
        self.calibrated_model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns calibrated breach probabilities in [0, 1].
        """
        if self.calibrated_model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        probas = self.calibrated_model.predict_proba(X)
        return probas[:, 1]