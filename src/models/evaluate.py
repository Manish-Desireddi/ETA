"""
Evaluation & Benchmarking Suite for CascadeETA Multi-Stage System.
Compares Chained Stage-Cascade LightGBM against:
1. Baseline 1: Naive Constant-Offset Heuristic
2. Baseline 2: Flat Monolithic LightGBM
Evaluated at inspection horizons dynamically inferred from stage topology.
Reports MAE, RMSE, Pinball Loss, Interval Coverage, ROC-AUC, PR-AUC, F1, Brier, and Asymmetric Operational Cost.
Populates eta_predictions in DuckDB and saves metrics to docs/report/benchmark_metrics.json.
Authored and engineered by Manish Kumar Desireddi.
"""

from pathlib import Path
from typing import Dict, Any, List
import json
import math
import datetime
import numpy as np
import polars as pl
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    average_precision_score,
    f1_score,
    brier_score_loss
)

from src.data.features import FeatureExtractor
from src.models.split import create_out_of_time_split
from src.models.baselines import NaiveConstantOffsetBaseline, FlatMonolithicLightGBM
from src.models.cascade import ChainedStageCascadeRegressor, FEATURE_COLUMNS
from src.models.classifier import CalibratedSLABreachClassifier
from src.api.service import CascadeETAMLService
from src.config import settings


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def asymmetric_cost(y_true: np.ndarray, y_pred: np.ndarray, late_multiplier: float = 2.0) -> float:
    diff = y_true - y_pred
    cost = np.where(diff > 0, late_multiplier * diff, -1.0 * diff)
    return float(np.mean(cost))


def bootstrap_ci(metric_fn, *arrays: np.ndarray, n_boot: int = 1000, seed: int = 7) -> List[float]:
    """
    95% percentile bootstrap CI, resampling shipments. Test sets are ~50 shipments per horizon,
    so point estimates alone overstate precision. Returns [None, None] when the metric is
    undefined on a resample-wide basis (e.g. single-class labels for AUC).
    """
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            stats.append(float(metric_fn(*[a[idx] for a in arrays])))
        except ValueError:
            continue
    if len(stats) < n_boot // 2:
        return [None, None]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def safe_clf_metrics(y: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Classifier metrics; undefined ranking metrics are reported as null, never a placeholder."""
    preds = (probs >= 0.5).astype(int)
    two_class = len(np.unique(y)) > 1
    return {
        "roc_auc": round(float(roc_auc_score(y, probs)), 3) if two_class else None,
        "roc_auc_ci95": bootstrap_ci(roc_auc_score, y, probs) if two_class else [None, None],
        "pr_auc": round(float(average_precision_score(y, probs)), 3) if two_class else None,
        "f1_score": round(float(f1_score(y, preds, zero_division=0)), 3),
        "brier_score": round(float(brier_score_loss(y, probs)), 3),
        "n_samples": int(len(y)),
    }


def evaluate_all_models() -> Dict[str, Any]:
    print("Extracting feature matrices for evaluation...")
    fe = FeatureExtractor()
    full_df = fe.build_dataset_matrix()

    train_df, test_df, split_meta = create_out_of_time_split(full_df, train_ratio=0.80)
    print(f"Dataset split: {split_meta['n_train_shipments']} train shipments, {split_meta['n_test_shipments']} test shipments.")

    # Get test shipments with their actual total delays and database entities
    from src.data.schema import get_db_connection
    db_conn = get_db_connection(fe.db_path, read_only=True)
    shipments_db = {row["shipment_id"]: row for row in db_conn.execute("SELECT * FROM shipments").df().to_dict(orient="records")}
    stages_db = {}
    for row in db_conn.execute("SELECT * FROM shipment_stages ORDER BY shipment_id, stage_sequence").df().to_dict(orient="records"):
        stages_db.setdefault(row["shipment_id"], []).append(row)
    db_conn.close()


    # 1. Fit Baselines
    print("Training Baseline 1 (Naive Constant-Offset Heuristic)...")
    b1 = NaiveConstantOffsetBaseline()
    b1.fit(train_df)

    print("Training Baseline 2 (Flat Monolithic LightGBM)...")
    b2 = FlatMonolithicLightGBM()
    b2.fit(train_df)

    # 2. Fit Primary Chained Cascade
    print("Training Primary Chained Stage-Cascade LightGBM Regressors...")
    cascade = ChainedStageCascadeRegressor()
    train_ids = set(train_df["shipment_id"].unique().to_list())
    fit_info = cascade.fit_rollout_aware(
        train_df, fe,
        {sid: shipments_db[sid] for sid in train_ids if sid in shipments_db},
        {sid: stages_db[sid] for sid in train_ids if sid in stages_db},
    )
    CascadeETAMLService._tail_calibrator = cascade.calibrated_tail
    print(f"Rollout-aware fit: {fit_info['n_augmented_rows']} predicted-state rows added to {fit_info['n_base_rows']} teacher-forced rows.")

    # 3. Fit Calibrated SLA Breach Classifier
    print("Training Platt-Calibrated SLA Breach Classifier...")
    classifier = CalibratedSLABreachClassifier()
    classifier.fit(train_df)

    # Persist trained models for sub-100ms API inference startup
    import joblib
    from src.models.explainer import StageCascadeTreeShapExplainer
    models_dir = settings.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(cascade, models_dir / "cascade_model.joblib")
    joblib.dump(classifier, models_dir / "classifier.joblib")
    try:
        explainer = StageCascadeTreeShapExplainer(cascade)
        joblib.dump(explainer, models_dir / "explainer.joblib")
    except Exception as e:
        print(f"Notice: Explainer will initialize dynamically on demand: {e}")
    print(f"Persisted trained ML model artifacts to {models_dir}/*.joblib")

    test_shipment_ids = list(set(test_df["shipment_id"].to_list()))
    test_shipments_dict = {}
    for row in test_df.iter_rows(named=True):
        s_id = row["shipment_id"]
        test_shipments_dict.setdefault(s_id, []).append(row)

    max_stage = max(int(st["stage_sequence"]) for stages in stages_db.values() for st in stages) if stages_db else 5
    # Infer dynamic evaluation horizons up to max_stage - 1 (ensuring at least 1, 2, 3)
    horizons = list(range(1, max(4, max_stage - 1)))
    results_by_horizon = {}
    eta_pred_rows = []

    for horizon in horizons:
        y_true_rem = []
        b1_preds = []
        b2_preds = []
        cascade_p10 = []
        cascade_p50 = []
        cascade_p90 = []

        for s_id in test_shipment_ids:
            if s_id not in shipments_db or s_id not in stages_db:
                continue
            ship_dict = shipments_db[s_id]
            all_stages = stages_db[s_id]
            s_rows = test_shipments_dict.get(s_id, [])
            s_rows.sort(key=lambda x: x["target_stage_seq"])
            if len(all_stages) <= horizon or len(s_rows) <= horizon:
                continue

            # Actual remaining delay: sum of residuals from horizon onwards
            rem_actual = sum(float(all_stages[k]["duration_residual_hours"]) for k in range(horizon, len(all_stages)))
            y_true_rem.append(rem_actual)

            # Baseline 1 prediction: sum of historical stage means for remaining stages
            b1_rem = sum(b1.predict_stage_residual(int(st["stage_sequence"])) for st in all_stages[horizon:])
            b1_preds.append(b1_rem)

            # Baseline 2 prediction
            known_delay = float(all_stages[horizon - 1]["accumulated_delay_hours"])
            X_orig = np.array([[s_rows[0][col] for col in b2.feature_cols]])
            b2_total = float(b2.model.predict(X_orig)[0])
            b2_rem = max(-1.0, b2_total - known_delay)
            b2_preds.append(b2_rem)

            # Chained Cascade dynamic rollout
            completed_stages = all_stages[:horizon]
            stage_schedules = {st["stage_sequence"]: float(st["scheduled_duration_hours"]) for st in all_stages}
            rollout_result = cascade.rollout_cascade(
                feature_extractor=fe,
                shipment=ship_dict,
                completed_stages=completed_stages,
                inspection_stage=horizon,
                stage_schedules=stage_schedules,
                stages_meta=all_stages
            )

            c_p50_sum = sum(float(st["predicted_residual_p50"]) for st in rollout_result)
            lo_off, hi_off = cascade.total_interval_offsets(rollout_result, horizon)
            c_p10_sum = c_p50_sum + lo_off
            c_p90_sum = c_p50_sum + hi_off

            cascade_p10.append(c_p10_sum)
            cascade_p50.append(c_p50_sum)
            cascade_p90.append(c_p90_sum)

            if rollout_result:
                final_proj = rollout_result[-1]
                sched_dep = ship_dict["scheduled_departure_ts"]
                p10_ts = final_proj["p10_end_ts"]
                p50_ts = final_proj["projected_end_ts"]
                p90_ts = final_proj["p90_end_ts"]

                # Exceedance probability
                sla_allowance = max(0.5, float(ship_dict["sla_target_hours"]) - float(ship_dict["total_scheduled_duration_hours"]))
                acc_delay = float(completed_stages[-1]["accumulated_delay_hours"]) if completed_stages else 0.0
                total_p10 = acc_delay + c_p10_sum
                total_p50 = acc_delay + c_p50_sum
                total_p90 = acc_delay + c_p90_sum
                spread = max(0.40, (total_p90 - total_p10) / 2.563)
                z_score = (sla_allowance - total_p50) / spread
                tail_prob = float(0.5 * (1.0 - math.erf(z_score / math.sqrt(2.0))))
                # Compute genuine 4-bucket TreeSHAP values and classifier prob for next predicted stage
                target_stage = rollout_result[0]
                target_seq = int(target_stage["stage_sequence"])
                shap_proj_start = completed_stages[-1]["actual_end_ts"] if completed_stages else ship_dict["scheduled_departure_ts"]
                if hasattr(shap_proj_start, "to_pydatetime"):
                    shap_proj_start = shap_proj_start.to_pydatetime()
                feat_dict = fe.extract_features_for_stage(
                    shipment=ship_dict,
                    completed_stages=completed_stages,
                    target_stage_seq=target_seq,
                    projected_start_ts=shap_proj_start,
                    target_stage_sched_duration=float(target_stage["scheduled_duration_hours"]),
                    stage_type=target_stage.get("stage_type")
                )
                X_clf = np.array([[feat_dict[col] for col in classifier.feature_columns]])
                clf_prob = float(classifier.predict_proba(X_clf)[0])

                exceed_prob, _ = CascadeETAMLService._compute_breach_prob_and_tier(
                    total_p10, total_p50, total_p90, sla_allowance, clf_prob
                )

                X_shap = np.array([[feat_dict[col] for col in cascade.feature_columns]])
                exp_res = explainer.explain_stage_prediction(target_seq, X_shap)
                b_shaps = exp_res["bucketed_attributions"]
                shap_up = float(b_shaps["upstream_inherited_delay_hours"])
                shap_cong = float(b_shaps["hub_congestion_hours"])
                shap_cut = float(b_shaps["customs_cutoff_hours"])
                shap_res = float(b_shaps["route_resistance_hours"])

                eta_pred_rows.append((
                    f"{s_id}_H{horizon}_CASCADE",
                    s_id,
                    horizon,
                    "CHAINED_CASCADE",
                    sched_dep,
                    p10_ts,
                    p50_ts,
                    p90_ts,
                    float(c_p10_sum),
                    float(c_p50_sum),
                    float(c_p90_sum),
                    float(min(0.99, max(0.01, exceed_prob))),
                    shap_up,
                    shap_cong,
                    shap_cut,
                    shap_res
                ))

        if len(y_true_rem) < 25:
            continue

        y_true = np.array(y_true_rem)
        b1_arr = np.array(b1_preds)
        b2_arr = np.array(b2_preds)
        c_p10_arr = np.array(cascade_p10)
        c_p50_arr = np.array(cascade_p50)
        c_p90_arr = np.array(cascade_p90)

        # Horizon operational SLA breach classifier evaluation
        horizon_test = test_df.filter(pl.col("target_stage_seq") == horizon)
        y_clf = horizon_test["final_sla_breached"].to_numpy().astype(int)

        h_probs = []
        for h_row in horizon_test.iter_rows(named=True):
            s_id = h_row["shipment_id"]
            ship = shipments_db[s_id]
            all_st = stages_db[s_id]
            comp = all_st[:horizon]
            st_scheds = {st["stage_sequence"]: float(st["scheduled_duration_hours"]) for st in all_st}
            r_res = cascade.rollout_cascade(fe, ship, comp, horizon, st_scheds, all_st)
            p50_s = sum(float(st["predicted_residual_p50"]) for st in r_res)
            _lo, _hi = cascade.total_interval_offsets(r_res, horizon)
            p10_s = p50_s + _lo
            p90_s = p50_s + _hi
            sla_al = float(h_row["sla_allowance"])
            acc_d = float(comp[-1]["accumulated_delay_hours"]) if comp else 0.0
            tot_p10 = acc_d + p10_s
            tot_p50 = acc_d + p50_s
            tot_p90 = acc_d + p90_s
            sp = max(0.40, (tot_p90 - tot_p10) / 2.563)
            z = (sla_al - tot_p50) / sp
            tp = float(0.5 * (1.0 - math.erf(z / math.sqrt(2.0))))

            # Extract features for classifier at horizon stage
            clf_stage_seq = horizon + 1 if horizon < len(all_st) else len(all_st)
            target_sched_dur = float(all_st[clf_stage_seq - 1]["scheduled_duration_hours"])
            feat_dict = fe.extract_features_for_stage(
                shipment=ship,
                completed_stages=comp,
                target_stage_seq=clf_stage_seq,
                projected_start_ts=comp[-1]["actual_end_ts"] if comp else ship["scheduled_departure_ts"],
                target_stage_sched_duration=target_sched_dur,
                stage_type=all_st[clf_stage_seq - 1].get("stage_type")
            )
            X_clf = np.array([[feat_dict[col] for col in classifier.feature_columns]])
            clf_prob = float(classifier.predict_proba(X_clf)[0])

            bp, _ = CascadeETAMLService._compute_breach_prob_and_tier(
                tot_p10, tot_p50, tot_p90, sla_al, clf_prob
            )
            h_probs.append(bp)

        clf_metrics = safe_clf_metrics(y_clf, np.array(h_probs))

        results_by_horizon[f"horizon_stage_{horizon}"] = {
            "baseline_1_heuristic": {
                "mae": round(float(mean_absolute_error(y_true, b1_arr)), 3),
                "rmse": round(float(np.sqrt(mean_squared_error(y_true, b1_arr))), 3),
                "asymmetric_cost": round(float(asymmetric_cost(y_true, b1_arr)), 3)
            },
            "baseline_2_monolithic": {
                "mae": round(float(mean_absolute_error(y_true, b2_arr)), 3),
                "rmse": round(float(np.sqrt(mean_squared_error(y_true, b2_arr))), 3),
                "asymmetric_cost": round(float(asymmetric_cost(y_true, b2_arr)), 3)
            },
            "chained_stage_cascade": {
                "mae": round(float(mean_absolute_error(y_true, c_p50_arr)), 3),
                "mae_ci95": bootstrap_ci(mean_absolute_error, y_true, c_p50_arr),
                "n_shipments": int(len(y_true)),
                "rmse": round(float(np.sqrt(mean_squared_error(y_true, c_p50_arr))), 3),
                "pinball_loss_p10": round(float(pinball_loss(y_true, c_p10_arr, 0.10)), 3),
                "pinball_loss_p50": round(float(pinball_loss(y_true, c_p50_arr, 0.50)), 3),
                "pinball_loss_p90": round(float(pinball_loss(y_true, c_p90_arr, 0.90)), 3),
                "interval_coverage_80": round(float(np.mean((y_true >= c_p10_arr) & (y_true <= c_p90_arr))), 3),
                "interval_coverage_80_ci95": bootstrap_ci(
                    lambda y, lo, hi: np.mean((y >= lo) & (y <= hi)), y_true, c_p10_arr, c_p90_arr
                ),
                "asymmetric_cost": round(float(asymmetric_cost(y_true, c_p50_arr)), 3)
            },
            "sla_breach_classifier": clf_metrics
        }

    # Overall SLA Breach Classifier on held-out test shipments across decision horizons h in {1, 2, 3}
    y_test_clf = []
    all_test_probs = []
    for s_id in test_shipment_ids:
        if s_id not in shipments_db or s_id not in stages_db:
            continue
        ship = shipments_db[s_id]
        all_st = stages_db[s_id]
        sla_al = max(0.5, float(ship["sla_target_hours"]) - float(ship["total_scheduled_duration_hours"]))
        st_scheds = {st["stage_sequence"]: float(st["scheduled_duration_hours"]) for st in all_st}
        is_breached = int(float(ship["total_delay_hours"]) > sla_al)

        for h_eval in [1, 2, 3]:
            if len(all_st) <= h_eval:
                continue
            comp = all_st[:h_eval]
            r_res = cascade.rollout_cascade(fe, ship, comp, h_eval, st_scheds, all_st)
            p50_s = sum(float(st["predicted_residual_p50"]) for st in r_res)
            _lo, _hi = cascade.total_interval_offsets(r_res, h_eval)
            p10_s = p50_s + _lo
            p90_s = p50_s + _hi
            acc_d = float(comp[-1]["accumulated_delay_hours"]) if comp else 0.0
            tot_p10 = acc_d + p10_s
            tot_p50 = acc_d + p50_s
            tot_p90 = acc_d + p90_s
            sp = max(0.40, (tot_p90 - tot_p10) / 2.563)
            z = (sla_al - tot_p50) / sp
            tp = float(0.5 * (1.0 - math.erf(z / math.sqrt(2.0))))

            clf_stage_seq = min(h_eval + 1, len(all_st))
            target_sched_dur = float(all_st[clf_stage_seq - 1]["scheduled_duration_hours"])
            feat_dict = fe.extract_features_for_stage(
                shipment=ship,
                completed_stages=comp,
                target_stage_seq=clf_stage_seq,
                projected_start_ts=comp[-1]["actual_end_ts"] if comp else ship["scheduled_departure_ts"],
                target_stage_sched_duration=target_sched_dur,
                stage_type=all_st[clf_stage_seq - 1].get("stage_type")
            )
            X_clf = np.array([[feat_dict[col] for col in classifier.feature_columns]])
            clf_prob = float(classifier.predict_proba(X_clf)[0])

            bp, _ = CascadeETAMLService._compute_breach_prob_and_tier(
                tot_p10, tot_p50, tot_p90, sla_al, clf_prob
            )
            y_test_clf.append(is_breached)
            all_test_probs.append(bp)

    y_test_clf = np.array(y_test_clf)
    test_probs = np.array(all_test_probs)
    overall_clf_metrics = safe_clf_metrics(y_test_clf, test_probs)

    benchmark_summary = {
        "dataset_metadata": split_meta,
        "horizons": results_by_horizon,
        "overall_sla_breach_classifier": overall_clf_metrics
    }

    # Save benchmark metrics to disk
    report_path = settings.benchmark_metrics_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(benchmark_summary, f, indent=2)

    print(f"Benchmark metrics saved to {report_path}")

    # Write evaluation predictions to DuckDB
    from src.data.schema import get_db_connection
    conn = get_db_connection(fe.db_path, read_only=False)
    conn.execute("DELETE FROM eta_predictions WHERE model_type = 'CHAINED_CASCADE';")
    conn.executemany("""
    INSERT INTO eta_predictions (
        prediction_id, shipment_id, inspection_stage, model_type,
        predicted_at_ts, p10_eta_ts, p50_eta_ts, p90_eta_ts,
        p10_delay_hours, p50_delay_hours, p90_delay_hours,
        sla_breach_probability, shap_upstream_hours, shap_congestion_hours,
        shap_cutoff_hours, shap_resistance_hours
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, eta_pred_rows)
    pred_count = conn.execute("SELECT COUNT(*) FROM eta_predictions").fetchone()[0]
    conn.close()
    print(f"Populated eta_predictions table with {pred_count} out-of-time test predictions.")

    return benchmark_summary


if __name__ == "__main__":
    evaluate_all_models()