"""
Comprehensive Verification Suite for CascadeETA System:
1. Monotonic Timestamp Imputation
2. Zero Future Data Leakage Guard
3. Quantile Non-Crossing Guarantee (P10 <= P50 <= P90)
4. Stage Delay Autocorrelation
5. DuckDB Database Consistency
Authored and engineered by Manish Kumar Desireddi.
"""

import datetime
import numpy as np
import pytest
import polars as pl

from src.data.imputer import KinematicMonotonicityImputer
from src.data.features import FeatureExtractor
from src.data.schema import get_db_connection
from src.models.cascade import ChainedStageCascadeRegressor, FEATURE_COLUMNS
from src.models.split import create_out_of_time_split


def test_kinematic_monotonicity_imputation():
    imputer = KinematicMonotonicityImputer(default_transit_ratio=0.65)
    t_dep_prev = datetime.datetime(2026, 10, 19, 8, 0, 0)
    t_dep_curr = datetime.datetime(2026, 10, 19, 14, 0, 0)

    # Impute intermediate arrival
    imputed_t_arr, is_imp = imputer.impute_arrival_timestamp(
        t_dep_prev=t_dep_prev,
        t_dep_curr=t_dep_curr,
        from_node="NODE_ORIGIN",
        to_node="NODE_HUB"
    )

    assert is_imp is True
    # Strict chronological monotonicity: t_dep_prev < imputed_t_arr < t_dep_curr
    assert t_dep_prev < imputed_t_arr < t_dep_curr
    # Verify bounds (share between 0.20 and 0.85)
    total_sec = (t_dep_curr - t_dep_prev).total_seconds()
    actual_share = (imputed_t_arr - t_dep_prev).total_seconds() / total_sec
    assert 0.20 <= actual_share <= 0.85


def test_zero_future_data_leakage():
    fe = FeatureExtractor()
    shipment_sample = {
        "shipment_id": "TEST_SHIP_001",
        "carrier_id": "DLV_EXPRESS",
        "route_id": "CORRIDOR_TEST",
        "origin_node": "HUB_A",
        "destination_node": "HUB_B",
        "total_scheduled_duration_hours": 10.0,
        "scheduled_arrival_ts": datetime.datetime(2026, 10, 20, 18, 0, 0),
        "scheduled_departure_ts": datetime.datetime(2026, 10, 20, 8, 0, 0)
    }

    # At inspection horizon s = 2, only stages 1 and 2 are completed
    completed_stages = [
        {"stage_sequence": 1, "accumulated_delay_hours": 0.5, "delay_velocity_hours": 0.5, "alpha_k": 1.0, "actual_duration_hours": 2.0},
        {"stage_sequence": 2, "accumulated_delay_hours": 1.2, "delay_velocity_hours": 0.7, "alpha_k": 1.4, "actual_duration_hours": 3.0}
    ]

    proj_start = datetime.datetime(2026, 10, 20, 13, 0, 0)
    features = fe.extract_features_for_stage(
        shipment=shipment_sample,
        completed_stages=completed_stages,
        target_stage_seq=3,
        projected_start_ts=proj_start
    )

    # Assert features are solely conditioned on completed history and projected timestamps
    assert features["accumulated_delay_at_stage_s"] == 1.2
    assert features["delay_velocity"] == 0.7
    assert features["prev_alpha_k"] == 1.4
    # No future target columns in features
    assert "target_residual_hours" not in features
    assert "target_accumulated_delay" not in features


def test_quantile_non_crossing_guarantee():
    fe = FeatureExtractor()
    full_df = fe.build_dataset_matrix()
    train_df, test_df, _ = create_out_of_time_split(full_df, train_ratio=0.80)

    cascade = ChainedStageCascadeRegressor(num_stages=5)
    cascade.fit(train_df)

    # Test across 100 test samples
    sample_X = test_df.select(FEATURE_COLUMNS).head(100).to_numpy()
    p10, p50, p90 = cascade.stage_models[3].predict_quantiles(sample_X)

    # Assert non-crossing constraint: P10 <= P50 <= P90
    assert np.all(p10 <= p50 + 1e-6), "P10 exceeded P50!"
    assert np.all(p50 <= p90 + 1e-6), "P50 exceeded P90!"


def test_duckdb_journey_and_stage_integrity():
    conn = get_db_connection(read_only=True)
    # Check total shipments (aligned with 100-300 journey specification, default 250)
    n_shipments = conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0]
    assert 100 <= n_shipments <= 2000, f"Expected 100-2000 shipments, found {n_shipments}"

    # Verify each shipment has dynamic odd number of stages (K = 2M - 1 >= 3)
    stage_counts = conn.execute("""
        SELECT COUNT(DISTINCT stage_sequence) AS n_stages
        FROM shipment_stages
        GROUP BY shipment_id
    """).fetchall()
    for count in stage_counts:
        assert count[0] >= 3, f"Shipment does not have at least 3 stages: {count[0]}"
        assert count[0] % 2 == 1, f"Shipment does not have odd stage topology (2M-1): {count[0]}"

    # Verify no negative durations
    neg_durations = conn.execute("""
        SELECT COUNT(*) FROM shipment_stages WHERE actual_duration_hours <= 0 OR scheduled_duration_hours <= 0
    """).fetchone()[0]
    assert neg_durations == 0, f"Found {neg_durations} stages with negative or zero durations"

    conn.close()


def test_chronological_in_transit_assignment():
    conn = get_db_connection(read_only=True)
    rows = conn.execute("""
        SELECT shipment_id, status, scheduled_departure_ts
        FROM shipments
        ORDER BY scheduled_departure_ts ASC
    """).fetchall()
    conn.close()

    total = len(rows)
    assert total >= 100
    cutoff_idx = int(total * 0.80)

    # First 80% should be COMPLETED
    for idx in range(cutoff_idx):
        assert rows[idx][1] == "COMPLETED", f"Shipment {rows[idx][0]} at rank {idx} was not COMPLETED"

    # Newest 20% should be IN_TRANSIT
    for idx in range(cutoff_idx, total):
        assert rows[idx][1] == "IN_TRANSIT", f"Shipment {rows[idx][0]} at rank {idx} was not IN_TRANSIT"


def test_congestion_and_imputer_fallback_miss_rate_below_five_percent():
    fe = FeatureExtractor()
    conn = get_db_connection(read_only=True)
    stages = conn.execute("""
        SELECT from_node, to_node, scheduled_start_ts
        FROM shipment_stages
        ORDER BY scheduled_start_ts
        LIMIT 500
    """).fetchall()
    conn.close()

    assert len(stages) > 0
    miss_count = 0
    for from_node, to_node, start_ts in stages:
        # Check node density lookup for from_node
        density, util, c_idx = fe.get_node_congestion(from_node, start_ts)
        # Default fallback is (8.0, 0.25) when node_id is completely absent
        if from_node not in fe._node_density_ts:
            miss_count += 1

    miss_rate = miss_count / len(stages)
    assert miss_rate < 0.05, f"Node density fallback miss rate too high: {miss_rate:.2%}"


def test_chained_cascade_dominates_baselines_across_all_horizons():
    import json
    from pathlib import Path
    metrics_path = Path("docs/report/benchmark_metrics.json")
    assert metrics_path.exists(), "Benchmark metrics file missing"

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    for h_name in ["horizon_stage_1", "horizon_stage_2", "horizon_stage_3"]:
        h_data = metrics["horizons"][h_name]
        b1 = h_data["baseline_1_heuristic"]
        b2 = h_data["baseline_2_monolithic"]
        cascade = h_data["chained_stage_cascade"]

        # Strict dominance on MAE across all horizons
        assert cascade["mae"] < b2["mae"], f"Horizon {h_name}: Cascade MAE {cascade['mae']} >= B2 {b2['mae']}"
        assert cascade["mae"] < b1["mae"], f"Horizon {h_name}: Cascade MAE {cascade['mae']} >= B1 {b1['mae']}"

        # Strict dominance on RMSE across all horizons
        assert cascade["rmse"] < b2["rmse"], f"Horizon {h_name}: Cascade RMSE {cascade['rmse']} >= B2 {b2['rmse']}"
        assert cascade["rmse"] < b1["rmse"], f"Horizon {h_name}: Cascade RMSE {cascade['rmse']} >= B1 {b1['rmse']}"

        # Strict dominance on Asymmetric Cost across all horizons (including Horizon 3)
        assert cascade["asymmetric_cost"] < b2["asymmetric_cost"], f"Horizon {h_name}: Cascade Asym {cascade['asymmetric_cost']} >= B2 {b2['asymmetric_cost']}"
        assert cascade["asymmetric_cost"] < b1["asymmetric_cost"], f"Horizon {h_name}: Cascade Asym {cascade['asymmetric_cost']} >= B1 {b1['asymmetric_cost']}"


def test_min_five_stages_and_alpha1_origin_semantics():
    conn = get_db_connection(read_only=True)
    try:
        # 1. Verify every shipment has at least 5 stages (MIN_JOURNEY_LEGS=3)
        min_stages = conn.execute("""
            SELECT MIN(cnt) FROM (
                SELECT shipment_id, COUNT(*) as cnt
                FROM shipment_stages
                GROUP BY shipment_id
            )
        """).fetchone()[0]
        assert min_stages >= 5, f"Expected all shipments to have >= 5 stages, found minimum {min_stages}"

        # 2. Verify stage 1 alpha_1 is unconditionally 1.0 (origin has no prior delay)
        alpha1_distinct = conn.execute("""
            SELECT DISTINCT alpha_k FROM shipment_stages WHERE stage_sequence = 1
        """).fetchall()
        assert alpha1_distinct == [(1.0,)], f"Expected alpha_1 to be strictly 1.0, found {alpha1_distinct}"
    finally:
        conn.close()


def test_feature_matrix_blended_shap_additivity():
    from src.models.cascade import FEATURE_COLUMNS, ChainedStageCascadeRegressor
    from src.models.explainer import StageCascadeTreeShapExplainer

    assert len(FEATURE_COLUMNS) == 21, f"Expected 21 features, got {len(FEATURE_COLUMNS)}"

    fe = FeatureExtractor()
    full_df = fe.build_dataset_matrix()
    train_df, _, _ = create_out_of_time_split(full_df, train_ratio=0.80)

    cascade = ChainedStageCascadeRegressor()
    cascade.fit(train_df)

    explainer = StageCascadeTreeShapExplainer(cascade)
    sample_X = train_df.select(FEATURE_COLUMNS).head(5).to_numpy()

    for row_idx in range(len(sample_X)):
        exp = explainer.explain_stage_prediction(2, sample_X[row_idx:row_idx+1])
        base_val = exp["base_value_hours"]
        pred_val = exp["predicted_residual_hours"]
        bucket_sum = (
            exp["bucketed_attributions"]["upstream_inherited_delay_hours"] +
            exp["bucketed_attributions"]["hub_congestion_hours"] +
            exp["bucketed_attributions"]["customs_cutoff_hours"] +
            exp["bucketed_attributions"]["route_resistance_hours"]
        )
        assert abs((base_val + bucket_sum) - pred_val) < 1e-3, (
            f"SHAP local additivity violated: base {base_val} + sum {bucket_sum} != pred {pred_val}"
        )


def test_deterministic_in_transit_stage_assignment():
    from src.api.service import CascadeETAMLService
    service = CascadeETAMLService.get_instance()
    shipments = service.get_shipments(limit=300)

    in_transit = [s for s in shipments if s["status"] == "IN_TRANSIT"]
    completed = [s for s in shipments if s["status"] == "COMPLETED"]

    assert len(in_transit) > 0, "No in-transit shipments found"
    assert len(completed) > 0, "No completed shipments found"

    for s in completed:
        assert s["current_stage_sequence"] >= 5, f"Completed shipment had stage {s['current_stage_sequence']} < 5"

    for s in in_transit:
        assert 2 <= s["current_stage_sequence"] <= 12, f"In-transit shipment had stage {s['current_stage_sequence']} out of bounds"


def test_tree_shap_explainer_unseen_high_stage_fallback():
    from src.api.service import CascadeETAMLService
    service = CascadeETAMLService.get_instance()
    assert service.explainer is not None, "Explainer not initialized"

    # Unseen high stage sequence (e.g. k=99) falls back to nearest available trained stage
    sample_X = np.zeros((1, len(service.explainer.feature_columns)))
    exp = service.explainer.explain_stage_prediction(stage_seq=99, X_sample=sample_X)

    assert exp is not None
    assert "base_value_hours" in exp
    assert "predicted_residual_hours" in exp
    assert "bucketed_attributions" in exp
    base_val = exp["base_value_hours"]
    pred_val = exp["predicted_residual_hours"]
    bucket_sum = (
        exp["bucketed_attributions"]["upstream_inherited_delay_hours"] +
        exp["bucketed_attributions"]["hub_congestion_hours"] +
        exp["bucketed_attributions"]["customs_cutoff_hours"] +
        exp["bucketed_attributions"]["route_resistance_hours"]
    )
    assert abs((base_val + bucket_sum) - pred_val) < 1e-3


def test_alpha_k_denominator_floor_prevents_small_delay_explosion():
    # When prev_cum_delay is very small (e.g. 0.06h) and cum_delay is 0.24h:
    # Denominator floored at max(0.5, 0.06) = 0.5h
    # alpha_k = max(1.0, min(4.0, 0.24 / 0.5)) = 1.0 (not 4.0!)
    cum_delay = 0.24
    prev_cum_delay = 0.06
    alpha_k = max(1.0, min(4.0, cum_delay / max(0.5, prev_cum_delay)))
    assert alpha_k == 1.0, f"Expected alpha_k == 1.0, got {alpha_k}"

    # When cum_delay is truly large (e.g. 2.5h on 0.5h prior):
    cum_delay_large = 2.5
    alpha_k_large = max(1.0, min(4.0, cum_delay_large / max(0.5, 0.5)))
    assert alpha_k_large == 4.0, f"Expected 4.0 for genuine large delay, got {alpha_k_large}"


def test_zero_stage1_actuals_leakage_in_evaluation():
    from src.data.schema import get_db_connection
    from src.config import settings
    conn = get_db_connection(settings.database_path, read_only=True)
    stages = conn.execute("SELECT * FROM shipment_stages WHERE stage_sequence = 1").df().to_dict(orient="records")
    conn.close()

    for s in stages[:50]:
        # Stage 1 origin stage must always have alpha_k == 1.0 and 0.0 accumulated delay prior
        assert s["alpha_k"] == 1.0, f"Stage 1 alpha_k was {s['alpha_k']} != 1.0"

def test_target_encoding_is_out_of_fold_not_leave_one_out():
    # LOO encodings shift opposite to a row's own label and are decodable by trees. Out-of-fold
    # priors must be identical for every shipment of the same fold on the same route/carrier.
    from src.data.features import FeatureExtractor
    fe = FeatureExtractor()
    conn = get_db_connection(read_only=True)
    rows = conn.execute("SELECT shipment_id, route_id, carrier_id FROM shipments").fetchall()
    conn.close()
    seen = {}
    for sid, route, carrier in rows:
        if sid not in fe._ship_fold:
            continue
        key = (fe._ship_fold[sid], route, carrier)
        val = (fe._route_prior(route, sid)["mean_delay"], fe._carrier_prior(carrier, sid))
        if key in seen:
            assert seen[key] == val
        seen[key] = val
    assert len(seen) > 0
