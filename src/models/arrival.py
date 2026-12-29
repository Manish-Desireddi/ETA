"""
Trip-level arrival model and its reconciliation with the stage cascade.

One LightGBM, shared by every horizon, predicts the remaining delay of the whole trip in a single
step. It is more accurate than summing stage forecasts, so it owns the headline ETA, interval and
late probability. The cascade supplies the per-stage split, adjusted to add up to this total.
Authored and engineered by Manish Kumar Desireddi.
"""

from dataclasses import dataclass, replace
from typing import Dict, List, Sequence, Tuple
import datetime

import lightgbm as lgb
import numpy as np
import polars as pl

from src.models.cascade import FEATURE_COLUMNS, MIN_STAGE_HOURS, booster_predict, propagation_factor

N_FOLDS = 5
MIN_SCALE_HOURS = 0.5
# Trips up to 4, 8 and 16 typical hours, and longer ones, get their own range width.
TRIP_LENGTH_EDGES = (4.0, 8.0, 16.0)
# A spread read from fewer forecasts than this is mostly noise.
MIN_GROUP_ROWS = 100
# Conditioning on a very long wait leaves few historical errors; keep enough to read a tail from.
MIN_TAIL_ERRORS = 20
# The live margin is phased in over this long, so the range does not jump right after a scan.
MARGIN_RAMP_HOURS = 1.0
HEADS = {"median": ("l1", None), "p10": ("quantile", 0.10), "p90": ("quantile", 0.90)}


def _new_regressor(head: str) -> lgb.LGBMRegressor:
    objective, alpha = HEADS[head]
    return lgb.LGBMRegressor(
        objective=objective, n_estimators=120, learning_rate=0.04, num_leaves=24,
        min_child_samples=15, subsample=0.85, colsample_bytree=0.85, random_state=42, verbosity=-1,
        **({"alpha": alpha} if alpha is not None else {}),
    )


def _scale(p10: np.ndarray, p90: np.ndarray) -> np.ndarray:
    return np.maximum(MIN_SCALE_HOURS, p90 - p10)


def _length_group(planned_hours: np.ndarray) -> np.ndarray:
    return np.digitize(planned_hours, TRIP_LENGTH_EDGES)


def _planned_hours(stages: Sequence[dict]) -> float:
    return sum(float(st["scheduled_duration_hours"]) for st in stages)


def _spread(errors: np.ndarray) -> float:
    low, high = np.quantile(errors, (0.1, 0.9))
    return float(high - low)


@dataclass(frozen=True)
class ArrivalForecast:
    """Remaining delay in hours, beyond what the last completed stage already carries."""

    median: float
    p10: float
    p90: float
    elapsed_shift: float
    center: float
    scale: float
    errors: np.ndarray
    first_error: int

    def probability_above(self, remaining_delay: float) -> float:
        """Share of the historical errors still possible that would end above remaining_delay."""
        n = len(self.errors)
        k = int(np.searchsorted(self.errors, (remaining_delay - self.center) / self.scale, side="right"))
        return (n - max(k, self.first_error)) / (n - self.first_error)

    def shifted(self, hours: float) -> "ArrivalForecast":
        return replace(
            self, median=self.median + hours, p10=self.p10 + hours, p90=self.p90 + hours,
            center=self.center + hours,
        )


class TripArrivalModel:
    def __init__(self) -> None:
        self.heads: Dict[str, lgb.LGBMRegressor] = {}
        # Sorted out-of-fold errors in units of the predicted P10-P90 width.
        self.errors: np.ndarray = np.empty(0)
        # Per trip-length group: how much wider or narrower its errors run than the predicted width.
        self.length_factors: np.ndarray = np.ones(len(TRIP_LENGTH_EDGES) + 1)
        # Extra (low, high) width, in the same units, while a stage is running.
        self.live_margin: Tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def downstream_context(extractor, stages: Sequence[dict], horizon: int) -> List[float]:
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
            # A typical time read from one or two runs is a guess; this lets the range widen for it.
            sum(1.0 / (1 + extractor.stage_history_count(st["stage_type"], st["from_node"], st["to_node"], now))
                for st in remaining),
        ]

    def fit(self, train_df: pl.DataFrame, extractor, stages_by_shipment: Dict[str, List[dict]]) -> None:
        from sklearn.model_selection import GroupKFold

        rows = train_df.filter(pl.col("target_stage_seq") > 1)
        context = np.array([
            self.downstream_context(extractor, stages_by_shipment[sid], int(k) - 1)
            for sid, k in rows.select("shipment_id", "target_stage_seq").iter_rows()
        ])
        X = np.hstack([rows.select(FEATURE_COLUMNS).to_numpy(), context])
        y = (rows["total_delay_hours"] - rows["accumulated_delay_at_stage_s"]).to_numpy()

        held_out = {head: np.empty(len(y)) for head in HEADS}
        for fit_idx, out_idx in GroupKFold(n_splits=N_FOLDS).split(X, groups=rows["shipment_id"].to_numpy()):
            for head, pred in held_out.items():
                pred[out_idx] = _new_regressor(head).fit(X[fit_idx], y[fit_idx]).predict(X[out_idx])
        scale = _scale(held_out["p10"], held_out["p90"])
        group = _length_group(np.array([_planned_hours(stages_by_shipment[sid]) for sid in rows["shipment_id"]]))
        errors = (y - held_out["median"]) / scale
        overall = _spread(errors)
        self.length_factors = np.array([
            _spread(errors[group == g]) / overall if (group == g).sum() >= MIN_GROUP_ROWS else 1.0
            for g in range(len(self.length_factors))
        ])
        scale = scale * self.length_factors[group]
        self.errors = np.sort((y - held_out["median"]) / scale)
        self.live_margin = self._fit_live_margin(
            y, held_out["median"], scale,
            rows["target_actual_duration"].to_numpy(), rows["planned_stage_hours"].to_numpy(),
        )
        self.heads = {head: _new_regressor(head).fit(X, y) for head in HEADS}

    def _surviving_errors(self, overrun: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Index of the first error a stage that is already `overrun` hours past typical still allows."""
        first = np.searchsorted(self.errors, (overrun - center) / scale)
        return np.minimum(first, len(self.errors) - MIN_TAIL_ERRORS)

    def _error_quantile(self, first: np.ndarray, q: float) -> np.ndarray:
        n = len(self.errors)
        return self.errors[np.minimum(first + (q * (n - first)).astype(int), n - 1)]

    def _fit_live_margin(
        self, y: np.ndarray, center: np.ndarray, scale: np.ndarray, actual: np.ndarray, planned: np.ndarray
    ) -> Tuple[float, float]:
        """
        Ruling errors out by the running stage's overrun assumes later stages run to plan, but they
        often win time back, so arrivals land below the range too often. Measured on held-out trips
        looked at once an hour, the way the live board sees them.
        """
        hours = np.maximum(0, np.ceil(actual) - 1).astype(int)
        i = np.repeat(np.arange(len(y)), hours)
        if len(i) == 0:
            return 0.0, 0.0
        elapsed = np.concatenate([np.arange(1, n + 1) for n in hours])
        error = (y[i] - center[i]) / scale[i]
        first = self._surviving_errors(elapsed - planned[i], center[i], scale[i])
        low = np.quantile(self._error_quantile(first, 0.1) - error, 0.9)
        high = np.quantile(error - self._error_quantile(first, 0.9), 0.9)
        return max(0.0, float(low)), max(0.0, float(high))

    def predict(
        self, extractor, features: Dict[str, float], stages: Sequence[dict], horizon: int
    ) -> Tuple[float, float]:
        """(center, scale) of the remaining delay; `features` is the row for stage horizon + 1."""
        row = [features[c] for c in FEATURE_COLUMNS] + self.downstream_context(extractor, stages, horizon)
        X = np.array([row])
        head = {name: float(booster_predict(model, X)[0]) for name, model in self.heads.items()}
        factor = self.length_factors[_length_group(_planned_hours(stages))]
        return head["median"], float(_scale(head["p10"], head["p90"]) * factor)

    def forecast(
        self, center: float, scale: float, remaining: Sequence[dict], elapsed_hours: float = 0.0
    ) -> ArrivalForecast:
        """
        elapsed_hours is how long the first remaining stage has already been running. Errors the
        wait has ruled out are dropped, so the ETA moves later as a stage overruns instead of
        falling behind the clock.
        """
        first = 0
        if elapsed_hours > 0.0:
            overrun = elapsed_hours - float(remaining[0]["scheduled_duration_hours"])
            first = int(self._surviving_errors(np.array(overrun), center, scale))
        quantile = lambda q: float(self._error_quantile(np.array(first), q))  # noqa: E731
        ramp = min(1.0, elapsed_hours / MARGIN_RAMP_HOURS)
        low, high = (ramp * margin for margin in self.live_margin)

        shift = max(0.0, quantile(0.5) - float(self.errors[len(self.errors) // 2])) * scale
        # Even if every remaining stage ran at its minimum the truck cannot arrive before this.
        earliest = sum(stage_floors(remaining, elapsed_hours))
        median = max(center + shift, earliest)
        return ArrivalForecast(
            median=median,
            p10=max(earliest, min(median, center + (quantile(0.1) - low) * scale)),
            p90=max(median, center + (quantile(0.9) + high) * scale),
            elapsed_shift=shift, center=center, scale=scale, errors=self.errors, first_error=first,
        )


def stage_floors(remaining: Sequence[dict], elapsed_hours: float) -> List[float]:
    """Lowest residual each remaining stage can have; the running one has already used elapsed_hours."""
    return [
        MIN_STAGE_HOURS + (elapsed_hours if i == 0 else 0.0) - float(st["scheduled_duration_hours"])
        for i, st in enumerate(remaining)
    ]


def stage_adjustments(rollout: Sequence[dict], forecast: ArrivalForecast, elapsed_hours: float) -> List[float]:
    """
    Hours to add to each cascade stage so the stages sum to the trip forecast. The part caused by
    the running stage's wait goes to that stage; the rest is split by P10-P90 width, so stages the
    cascade is unsure about absorb most of it.
    """
    floors = np.array(stage_floors(rollout, elapsed_hours))
    raw = np.array([r["predicted_residual_p50"] for r in rollout], dtype=float)
    width = np.array([r["predicted_residual_p90"] - r["predicted_residual_p10"] for r in rollout], dtype=float)
    width = np.maximum(width, 1e-3)

    values = raw.copy()
    values[0] += forecast.elapsed_shift
    values = np.maximum(values, floors)
    free = np.ones(len(values), dtype=bool)
    # Each pass either finishes or pins at least one more stage at its floor.
    for _ in range(len(values)):
        gap = forecast.median - values.sum()
        if abs(gap) < 1e-9 or not free.any():
            break
        values[free] += gap * width[free] / width[free].sum()
        below = values < floors
        values[below] = floors[below]
        free &= ~below
    return (values - raw).tolist()


def apply_adjustments(rollout: Sequence[dict], adjustments: Sequence[float], elapsed_hours: float) -> List[dict]:
    """Rollout with adjusted residuals and every dependent delay and timestamp recomputed."""
    if not rollout:
        return []
    first = rollout[0]
    delay = float(first["accumulated_delay_hours"]) - float(first["predicted_residual_p50"])
    start = first["projected_start_ts"]
    adjusted = []
    for stage, extra, floor in zip(rollout, adjustments, stage_floors(rollout, elapsed_hours)):
        planned = float(stage["scheduled_duration_hours"])
        residual = max(floor, float(stage["predicted_residual_p50"]) + extra)
        moved = residual - float(stage["predicted_residual_p50"])
        p10 = min(residual, max(floor, float(stage["predicted_residual_p10"]) + moved))
        p90 = float(stage["predicted_residual_p90"]) + moved
        before, delay = delay, delay + residual
        at = lambda r: start + datetime.timedelta(hours=planned + r)  # noqa: E731
        adjusted.append({
            **stage,
            "adjustment_hours": moved,
            "actual_duration_hours": planned + residual,
            "duration_residual_hours": residual,
            "delay_velocity_hours": residual,
            "accumulated_delay_hours": delay,
            "alpha_k": propagation_factor(int(stage["stage_sequence"]), before, residual),
            "predicted_residual_p10": p10, "predicted_residual_p50": residual, "predicted_residual_p90": p90,
            "projected_start_ts": start, "projected_end_ts": at(residual),
            "p10_end_ts": at(p10), "p90_end_ts": at(p90),
        })
        start = at(residual)
    return adjusted
