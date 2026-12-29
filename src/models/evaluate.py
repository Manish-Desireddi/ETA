"""
Benchmark runner for CascadeETA.

Scores the served forecast against the observed final arrival scan. The delay target and the
arrival scan differ only by the plan, so delay error in hours is ETA error in hours.

Compared with:
  0. Plan carry-forward: remaining stages run exactly to the typical plan.
  1. Stage-mean heuristic: remaining stages run at their historical mean residual.
  2. Cascade alone: the sum of the stage forecasts before they are fitted to the trip total.

Trips are scored at the end of a stage and, for the live board, once an hour while the next stage
is still running.

`--backtest` adds earlier origins, each with its own pipeline build so plan, thresholds, priors
and models only ever see trips that had arrived by that origin.
Authored and engineered by Manish Kumar Desireddi.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import argparse
import datetime
import json
import tempfile

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from src.config import settings
from src.data.features import FeatureExtractor
from src.data.pipeline import run_pipeline
from src.data.schema import get_db_connection
from src.models.arrival import TRIP_LENGTH_EDGES, apply_adjustments, stage_adjustments
from src.models.baselines import NaiveConstantOffsetBaseline
from src.models.explainer import StageCascadeTreeShapExplainer
from src.models.risk import late_risk
from src.models.split import create_out_of_time_split
from src.models.train import JourneyStore, TrainedModels, load_journeys, save_models, train_models

HORIZONS = (1, 2, 3, 4)
LIVE_STEP_HOURS = 1.0
# Remaining delay, early or late, beyond which the typical time was no use to a dispatcher.
LARGE_MISS_HOURS = 2.0
# Risk levels a dispatcher can choose to be alerted at.
ALERT_LEVELS = (0.2, 0.3, 0.45, 0.6)
# (train quantile, test-end quantile) of departures; the last origin is the headline split.
BACKTEST_ORIGINS = ((0.50, 0.65), (0.65, 0.80))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def asymmetric_cost(y_true: np.ndarray, y_pred: np.ndarray, late_multiplier: float = 2.0) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.where(diff > 0, late_multiplier * diff, -diff)))


def bootstrap_ci(metric_fn: Callable, *arrays: np.ndarray, n_boot: int = 1000, seed: int = 7) -> List[Optional[float]]:
    """95% percentile bootstrap; [None, None] when the metric is undefined on most resamples."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            value = float(metric_fn(*[a[idx] for a in arrays]))
        except ValueError:
            continue
        if np.isfinite(value):
            stats.append(value)
    if len(stats) < n_boot // 2:
        return [None, None]
    return [round(float(v), 3) for v in np.percentile(stats, [2.5, 97.5])]


def point_metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    err = np.abs(y - pred)
    return {
        "mae": round(float(err.mean()), 3),
        "median_ae": round(float(np.median(err)), 3),
        "rmse": round(float(np.sqrt(np.mean((y - pred) ** 2))), 3),
        "bias": round(float(np.mean(pred - y)), 3),
        "asymmetric_cost": round(asymmetric_cost(y, pred), 3),
    }


def classifier_metrics(y: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Ranking metrics are null on single-class slices, never a placeholder."""
    two_class = len(np.unique(y)) > 1
    base_rate = float(y.mean())
    return {
        "roc_auc": round(float(roc_auc_score(y, probs)), 3) if two_class else None,
        "roc_auc_ci95": bootstrap_ci(roc_auc_score, y, probs) if two_class else [None, None],
        "pr_auc": round(float(average_precision_score(y, probs)), 3) if two_class else None,
        "f1_score": round(float(f1_score(y, probs >= 0.5, zero_division=0)), 3),
        "brier_score": round(float(brier_score_loss(y, probs)), 3),
        "brier_base_rate": round(base_rate * (1.0 - base_rate), 3),
        "late_rate": round(base_rate, 3),
        "n_samples": int(len(y)),
    }


def reliability_table(y: np.ndarray, probs: np.ndarray) -> List[Dict[str, Any]]:
    edges = [0.0, 0.1, 0.3, 0.6, 0.8, 1.0]
    table = []
    for lo, hi in zip(edges, edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.any():
            table.append({
                "bin": [lo, hi], "n": int(mask.sum()),
                "predicted": round(float(probs[mask].mean()), 3), "observed": round(float(y[mask].mean()), 3),
            })
    return table


def alert_table(y: np.ndarray, probs: np.ndarray) -> List[Dict[str, Any]]:
    """For each alert level: the share of late trips it flags and the share of its flags that are late."""
    table = []
    for level in ALERT_LEVELS:
        flagged = probs >= level
        hits = int((flagged & (y == 1)).sum())
        table.append({
            "level": level, "n_flagged": int(flagged.sum()),
            "late_caught": round(hits / max(1, int(y.sum())), 3),
            "flags_correct": round(hits / max(1, int(flagged.sum())), 3),
        })
    return table


def error_block(part: pl.DataFrame) -> Dict[str, Any]:
    y = part["y"].to_numpy()
    covered = (y >= part["lo"].to_numpy()) & (y <= part["hi"].to_numpy())
    return {
        "n_shipments": part["shipment_id"].n_unique(), "n_forecasts": len(part),
        "mae": point_metrics(y, part["arrival"].to_numpy())["mae"],
        "interval_coverage_80": round(float(covered.mean()), 3),
        "late_rate": round(float(part["late"].mean()), 3),
        "mean_late_probability": round(float(part["prob"].mean()), 3),
    }


def summarize_segments(scores: pl.DataFrame) -> Dict[str, Any]:
    edges = (0.0, *TRIP_LENGTH_EDGES, float("inf"))
    by_length = {}
    for lo, hi in zip(edges, edges[1:]):
        part = scores.filter((pl.col("planned_hours") >= lo) & (pl.col("planned_hours") < hi))
        if len(part):
            by_length[f"{lo:g}h+" if hi == float("inf") else f"{lo:g}-{hi:g}h"] = error_block(part)
    by_route = {
        name: error_block(part)
        for name, part in (("new", scores.filter(pl.col("route_trips") == 0)), ("known", scores.filter(pl.col("route_trips") > 0)))
        if len(part)
    }
    return {"trip_length": by_length, "route_history": by_route}


def compare_with_plan(scores: pl.DataFrame) -> Dict[str, Any]:
    """
    Paired against simply assuming the typical time. Forecasts of one trip are not independent, so
    the interval resamples trips. The split shows where the gain comes from.
    """
    y, pred = scores["y"].to_numpy(), scores["arrival"].to_numpy()
    error = np.abs(y - pred)
    gain = np.abs(y) - error
    _, trip = np.unique(scores["shipment_id"].to_numpy(), return_inverse=True)
    total, count = np.bincount(trip, gain), np.bincount(trip)
    large = np.abs(y) > LARGE_MISS_HOURS
    worst = np.sort(error)[::-1][:max(1, len(error) // 20)]
    return {
        "plan_mae": round(float(np.abs(y).mean()), 3), "served_mae": round(float(error.mean()), 3),
        "gain_hours": round(float(gain.mean()), 3),
        "gain_hours_ci95": bootstrap_ci(lambda t, n: t.sum() / n.sum(), total, count),
        "share_better": round(float((gain > 0).mean()), 3),
        "large_miss": {"hours": LARGE_MISS_HOURS, "n_forecasts": int(large.sum()), "gain_hours": round(float(gain[large].mean()), 3)},
        "other": {"n_forecasts": int((~large).sum()), "gain_hours": round(float(gain[~large].mean()), 3)},
        "error_share_of_worst_5pct": round(float(worst.sum() / error.sum()), 3),
    }


def score_journeys(
    models: TrainedModels, extractor: FeatureExtractor, journeys: JourneyStore, test_df: pl.DataFrame,
    heuristic: NaiveConstantOffsetBaseline,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Every model's remaining-delay prediction at each stage end, and hourly while a stage runs."""
    rows, live = [], []
    for sid in sorted(test_df["shipment_id"].unique().to_list()):
        ship, stages = journeys.shipments[sid], journeys.stages[sid]
        plan = {int(st["stage_sequence"]): float(st["scheduled_duration_hours"]) for st in stages}
        allowance = max(0.5, float(ship["sla_target_hours"]) - float(ship["total_scheduled_duration_hours"]))
        for h in range(1, len(stages)):
            done, nxt = stages[:h], stages[h]
            feat = extractor.extract_features_for_stage(
                ship, done, h + 1, done[-1]["actual_end_ts"], float(nxt["scheduled_duration_hours"]),
                nxt["stage_type"], target_nodes=(nxt["from_node"], nxt["to_node"]),
            )
            known = float(done[-1]["accumulated_delay_hours"])
            y = sum(float(st["duration_residual_hours"]) for st in stages[h:])
            center, scale = models.arrival.predict(extractor, feat, stages, h)
            forecast = models.arrival.forecast(center, scale, stages[h:])
            prob, _ = late_risk(forecast.probability_above(allowance - known))
            planned_rest = sum(plan[int(st["stage_sequence"])] for st in stages[h:])

            for elapsed in np.arange(LIVE_STEP_HOURS, float(nxt["actual_duration_hours"]), LIVE_STEP_HOURS):
                now = models.arrival.forecast(center, scale, stages[h:], float(elapsed))
                live.append({
                    "shipment_id": sid, "y": y, "at_stage_end": forecast.median,
                    "live": now.median, "lo": now.p10, "hi": now.p90,
                    "overdue": bool(elapsed > float(nxt["scheduled_duration_hours"])),
                    "behind_clock": bool(planned_rest + forecast.median < elapsed),
                    "late": int(ship["sla_breached"]),
                    "prob": late_risk(now.probability_above(allowance - known))[0],
                })
            if h not in HORIZONS:
                continue

            rollout = models.cascade.rollout_cascade(extractor, ship, done, h, plan, stages)
            served = apply_adjustments(rollout, stage_adjustments(rollout, forecast, 0.0), 0.0)
            actual = [float(st["duration_residual_hours"]) for st in stages[h:]]
            rows.append({
                "shipment_id": sid, "horizon": h,
                "planned_hours": sum(plan.values()), "route_trips": extractor.route_trip_count(ship["route_id"]),
                "inspected_at": done[-1]["actual_end_ts"],
                "eta_p50": served[-1]["projected_end_ts"],
                "y": y,
                "arrival": forecast.median, "lo": forecast.p10, "hi": forecast.p90,
                "cascade": sum(r["predicted_residual_p50"] for r in rollout),
                "stage_mae_cascade": float(np.mean([abs(a - r["predicted_residual_p50"]) for a, r in zip(actual, rollout)])),
                "stage_mae_served": float(np.mean([abs(a - r["predicted_residual_p50"]) for a, r in zip(actual, served)])),
                "plan": 0.0,
                "heuristic": sum(heuristic.predict_stage_residual(int(st["stage_sequence"])) for st in stages[h:]),
                "late": int(ship["sla_breached"]), "already_late": int(known > allowance), "prob": prob,
            })
    return pl.DataFrame(rows), pl.DataFrame(live)


def summarize_live(live: pl.DataFrame) -> Dict[str, Any]:
    def block(part: pl.DataFrame) -> Dict[str, Any]:
        y = part["y"].to_numpy()
        return {
            "n_snapshots": len(part), "n_shipments": part["shipment_id"].n_unique(),
            "mae_ignoring_elapsed": point_metrics(y, part["at_stage_end"].to_numpy())["mae"],
            **point_metrics(y, part["live"].to_numpy()),
            "interval_coverage_80": round(float(((y >= part["lo"].to_numpy()) & (y <= part["hi"].to_numpy())).mean()), 3),
            "eta_already_passed_ignoring_elapsed": round(float(part["behind_clock"].mean()), 3),
        }
    return {
        "all": block(live), "stage_overdue": block(live.filter(pl.col("overdue"))),
        "late_risk": classifier_metrics(live["late"].to_numpy(), live["prob"].to_numpy()),
    }


def summarize(scores: pl.DataFrame) -> Dict[str, Any]:
    by_horizon = {}
    for h in HORIZONS:
        part = scores.filter(pl.col("horizon") == h)
        y, arrival, cascade = (part[c].to_numpy() for c in ("y", "arrival", "cascade"))
        lo, hi = part["lo"].to_numpy(), part["hi"].to_numpy()
        covered = ((y >= lo) & (y <= hi)).astype(float)
        gain = np.abs(y - arrival) - np.abs(y - cascade)
        by_horizon[f"horizon_stage_{h}"] = {
            "n_shipments": len(part),
            "baseline_0_plan": point_metrics(y, part["plan"].to_numpy()),
            "baseline_1_heuristic": point_metrics(y, part["heuristic"].to_numpy()),
            "cascade_alone": point_metrics(y, cascade),
            "served_forecast": {
                **point_metrics(y, arrival),
                "mae_ci95": bootstrap_ci(lambda a, b: np.mean(np.abs(a - b)), y, arrival),
                "mae_minus_cascade": round(float(gain.mean()), 3),
                "mae_minus_cascade_ci95": bootstrap_ci(np.mean, gain),
                "pinball_loss_p10": round(pinball_loss(y, lo, 0.10), 3),
                "pinball_loss_p50": round(pinball_loss(y, arrival, 0.50), 3),
                "pinball_loss_p90": round(pinball_loss(y, hi, 0.90), 3),
                "interval_coverage_80": round(float(covered.mean()), 3),
                "interval_coverage_80_ci95": bootstrap_ci(np.mean, covered),
                "interval_width_hours": round(float(np.mean(hi - lo)), 2),
            },
            "stage_split": {
                "mae_per_stage_cascade": round(float(part["stage_mae_cascade"].mean()), 3),
                "mae_per_stage_served": round(float(part["stage_mae_served"].mean()), 3),
            },
            "late_risk": classifier_metrics(part["late"].to_numpy(), part["prob"].to_numpy()),
        }
    late, prob = scores["late"].to_numpy(), scores["prob"].to_numpy()
    open_mask = scores["already_late"].to_numpy() == 0
    return {
        "horizons": by_horizon,
        "against_plan": compare_with_plan(scores),
        "overall_late_risk": classifier_metrics(late, prob),
        "undecided_late_risk": classifier_metrics(late[open_mask], prob[open_mask]),
        "reliability": reliability_table(late, prob),
        "alert_levels": alert_table(late, prob),
        "segments": summarize_segments(scores),
    }


def fit_and_score(db_path: Path, test_end_quantile: float = 1.0):
    extractor = FeatureExtractor(db_path=db_path)
    matrix = extractor.build_dataset_matrix()
    test_end = matrix.unique("shipment_id")["scheduled_departure_ts"].quantile(test_end_quantile, "higher")
    train_df, test_df, meta = create_out_of_time_split(
        matrix, extractor.train_cutoff_ts, None if test_end_quantile >= 1.0 else test_end
    )
    journeys = load_journeys(db_path)
    models = train_models(train_df, extractor, journeys)
    heuristic = NaiveConstantOffsetBaseline()
    heuristic.fit(train_df)
    scores, live = score_journeys(models, extractor, journeys, test_df, heuristic)
    return models, extractor, journeys, scores, live, meta


def run_backtest_origin(origin) -> Dict[str, Any]:
    train_q, test_q = origin
    with tempfile.TemporaryDirectory(prefix="cascade_backtest_") as tmp:
        db_path = Path(tmp) / "eta.duckdb"
        run_pipeline(db_path=db_path, train_quantile=train_q)
        *_, scores, live, meta = fit_and_score(db_path, test_q)
    summary = summarize(scores)
    return {
        "train_cutoff_ts": meta["train_cutoff_ts"],
        "n_train_shipments": meta["n_train_shipments"], "n_test_shipments": meta["n_test_shipments"],
        "overall_late_risk": summary["overall_late_risk"],
        "against_plan": summary["against_plan"],
        "reliability": summary["reliability"],
        "live": summarize_live(live)["all"],
        "segments": summary["segments"],
        "horizons": {
            name: {
                "served_mae": h["served_forecast"]["mae"],
                "cascade_mae": h["cascade_alone"]["mae"],
                "plan_mae": h["baseline_0_plan"]["mae"],
                "interval_coverage_80": h["served_forecast"]["interval_coverage_80"],
            } for name, h in summary["horizons"].items()
        },
    }


def write_predictions(db_path: Path, models: TrainedModels, extractor: FeatureExtractor,
                      journeys: JourneyStore, scores: pl.DataFrame, explainer) -> None:
    records = []
    for r in scores.iter_rows(named=True):
        ship, stages, h = journeys.shipments[r["shipment_id"]], journeys.stages[r["shipment_id"]], r["horizon"]
        nxt = stages[h]
        feat = extractor.extract_features_for_stage(
            ship, stages[:h], h + 1, r["inspected_at"], float(nxt["scheduled_duration_hours"]),
            nxt["stage_type"], target_nodes=(nxt["from_node"], nxt["to_node"]),
        )
        X = np.array([[feat[c] for c in models.cascade.feature_columns]])
        shap = explainer.explain_stage_prediction(h + 1, X)["bucketed_attributions"]
        offset = lambda q: r["eta_p50"] + datetime.timedelta(hours=q - r["arrival"])
        records.append((
            f"{r['shipment_id']}_H{h}_CASCADE", r["shipment_id"], h, "CHAINED_CASCADE", r["inspected_at"],
            offset(r["lo"]), r["eta_p50"], offset(r["hi"]), r["lo"], r["arrival"], r["hi"], r["prob"],
            shap["upstream_inherited_delay_hours"], shap["hub_congestion_hours"],
            shap["schedule_cutoff_hours"], shap["route_resistance_hours"],
        ))
    columns = [
        "prediction_id", "shipment_id", "inspection_stage", "model_type", "predicted_at_ts",
        "p10_eta_ts", "p50_eta_ts", "p90_eta_ts", "p10_delay_hours", "p50_delay_hours", "p90_delay_hours",
        "sla_breach_probability", "shap_upstream_hours", "shap_congestion_hours",
        "shap_cutoff_hours", "shap_resistance_hours",
    ]
    frame = pl.DataFrame(records, schema=columns, orient="row").to_arrow()  # noqa: F841 - DuckDB replacement scan
    conn = get_db_connection(db_path, read_only=False)
    try:
        conn.execute("DELETE FROM eta_predictions WHERE model_type = 'CHAINED_CASCADE'")
        names = ", ".join(columns)
        conn.execute(f"INSERT INTO eta_predictions ({names}) SELECT {names} FROM frame")
    finally:
        conn.close()


def evaluate_all_models(backtest: bool = False) -> Dict[str, Any]:
    db_path = Path(settings.database_path)
    models, extractor, journeys, scores, live, meta = fit_and_score(db_path)
    save_models(models, settings.models_dir)
    explainer = StageCascadeTreeShapExplainer(models.cascade)
    report = {
        "dataset_metadata": meta, **summarize(scores), "live": summarize_live(live),
        "scenario_effects": asdict(models.scenario),
    }
    if backtest:
        with ProcessPoolExecutor(max_workers=len(BACKTEST_ORIGINS)) as pool:
            report["backtest"] = list(pool.map(run_backtest_origin, BACKTEST_ORIGINS))
    write_predictions(db_path, models, extractor, journeys, scores, explainer)

    path = settings.benchmark_metrics_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, h in report["horizons"].items():
        c = h["served_forecast"]
        print(
            f"{name}: served {c['mae']:.3f} {c['mae_ci95']} | cascade {h['cascade_alone']['mae']:.3f} "
            f"| heuristic {h['baseline_1_heuristic']['mae']:.3f} | plan {h['baseline_0_plan']['mae']:.3f} "
            f"| coverage {c['interval_coverage_80']:.0%}"
        )
    print(f"Metrics written to {path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CascadeETA training and benchmark")
    parser.add_argument("--backtest", action="store_true", help="also score earlier forecast origins")
    evaluate_all_models(backtest=parser.parse_args().backtest)
