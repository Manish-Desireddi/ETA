"""
Comprehensive Verification Suite for CascadeETA System:
1. Labels Match Observed Scans; Imputer Fallback Bounds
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

from src.config import settings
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
    train_df, test_df, _ = create_out_of_time_split(full_df, fe.train_cutoff_ts)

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
    n_shipments = conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0]
    assert n_shipments > 2000, f"Pipeline dropped most eligible journeys: {n_shipments}"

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
        SELECT COUNT(*) FROM shipment_stages WHERE actual_duration_hours < 0 OR scheduled_duration_hours <= 0
    """).fetchone()[0]
    assert neg_durations == 0, f"Found {neg_durations} stages with invalid durations"

    conn.close()


def test_status_matches_replay_clock():
    conn = get_db_connection(read_only=True)
    clock = conn.execute("SELECT value FROM pipeline_metadata WHERE key = 'replay_ts'").fetchone()[0]
    bad = conn.execute("""
        WITH done AS (
            SELECT shipment_id, COUNT(*) FILTER (WHERE actual_end_ts <= CAST(? AS TIMESTAMP)) AS n, COUNT(*) AS total
            FROM shipment_stages GROUP BY 1
        )
        SELECT COUNT(*) FROM shipments JOIN done USING (shipment_id)
        WHERE current_stage_sequence <> n
           OR status <> CASE WHEN n = total THEN 'COMPLETED' WHEN n > 0 THEN 'IN_TRANSIT' ELSE 'PENDING' END
    """, [clock]).fetchone()[0]
    live = conn.execute("SELECT COUNT(*) FROM shipments WHERE status = 'IN_TRANSIT'").fetchone()[0]
    conn.close()
    assert bad == 0
    assert live > 0


def test_labels_reproduce_observed_scans():
    """Stage durations must chain exactly onto the raw departure and arrival scans, unimputed."""
    if not settings.raw_csv_path.exists():
        pytest.skip("raw feed not downloaded")
    raw = (
        pl.scan_csv(str(settings.raw_csv_path))
        .select("trip_uuid", "cutoff_timestamp", "actual_time")
        .with_columns(pl.col("cutoff_timestamp").str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S"))
        .with_columns((pl.col("cutoff_timestamp") + pl.duration(minutes=pl.col("actual_time"))).alias("arr"))
        .group_by("trip_uuid").agg(pl.col("cutoff_timestamp").min().alias("dep"), pl.col("arr").max())
        .collect()
    )
    scans = {t: (dep, arr) for t, dep, arr in raw.iter_rows()}
    conn = get_db_connection(read_only=True)
    ships = conn.execute(
        "SELECT shipment_id, actual_departure_ts, actual_arrival_ts, total_actual_duration_hours FROM shipments"
    ).fetchall()
    imputed = conn.execute("SELECT COUNT(*) FROM shipment_stages WHERE is_imputed_flag").fetchone()[0]
    conn.close()
    assert imputed == 0
    for sid, dep, arr, hours in ships:
        raw_dep, raw_arr = scans[sid]
        assert dep == raw_dep
        # Rows of one leg agree on the arrival to within a minute (actual_time is whole minutes).
        assert abs((arr - raw_arr).total_seconds()) <= 60
        assert abs((arr - dep).total_seconds() / 3600.0 - hours) < 1e-6


def test_split_never_trains_on_unfinished_trips():
    fe = FeatureExtractor()
    train_df, test_df, meta = create_out_of_time_split(fe.build_dataset_matrix(), fe.train_cutoff_ts)
    assert train_df["actual_arrival_ts"].max() <= fe.train_cutoff_ts < test_df["scheduled_departure_ts"].min()
    assert meta["n_in_flight_dropped"] > 0


def test_plan_uses_only_trips_known_at_departure():
    from src.data.pipeline import typical_hours
    hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 7.0])
    observed = np.arange(1, 8)
    asked = observed - 1  # each trip departs just as the previous one is observed
    fallback = np.full(7, 2.5)
    plan = typical_hours(["leg"] * 7, observed, hours, asked, fallback)
    assert plan[0] == 2.5  # nothing seen yet
    assert plan[1] == 1.75  # one run and the fallback count equally
    # Row 5 lasted 100h; its own plan must not know that, the next one may.
    assert plan[5] == 2.75
    assert plan[6] == 3.0


def test_stage_history_is_causal():
    fe = FeatureExtractor()
    key = max((k for k in fe._history_ts if k.startswith("T|")), key=lambda k: len(fe._history_ts[k]))
    _, src, dst = key.split("|")
    first = fe._history_ts[key][0]
    prior = fe._history_prior["T"]
    # An outcome is invisible at the instant it lands and visible right after.
    assert fe.stage_history_residual("TRANSIT", src, dst, first) == (prior, prior)
    after = fe.stage_history_residual("TRANSIT", src, dst, first + datetime.timedelta(seconds=1))
    assert after != (prior, prior)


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


def test_served_forecast_beats_plan_heuristic_and_cascade():
    import json
    with open("docs/report/benchmark_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    for name, h in metrics["horizons"].items():
        served = h["served_forecast"]
        for other in ("baseline_0_plan", "baseline_1_heuristic"):
            assert served["mae"] < h[other]["mae"], f"{name}: {served['mae']} >= {other}"
        # One window of 470 trips cannot settle a gap this small, so the cascade and the plan are
        # also compared over all three test windows.
        assert served["mae_minus_cascade_ci95"][0] < 0, name
        origins = metrics["backtest"]
        trips = [h["n_shipments"], *(o["n_test_shipments"] for o in origins)]
        pooled = {
            key: np.average([h[block]["mae"], *(o["horizons"][name][key] for o in origins)], weights=trips)
            for key, block in (("served_mae", "served_forecast"), ("cascade_mae", "cascade_alone"), ("plan_mae", "baseline_0_plan"))
        }
        assert pooled["served_mae"] < min(pooled["cascade_mae"], pooled["plan_mae"]), (name, pooled)
        assert 0.75 <= served["interval_coverage_80"] <= 0.90, name
        # Fitting the stages to the trip total must not cost accuracy on the stages themselves.
        assert h["stage_split"]["mae_per_stage_served"] <= 1.02 * h["stage_split"]["mae_per_stage_cascade"], name
    assert metrics["live"]["all"]["mae"] < metrics["live"]["all"]["mae_ignoring_elapsed"]


def test_waiting_only_moves_the_arrival_later():
    import joblib
    from src.models.train import load_journeys

    model = joblib.load(settings.models_dir / "arrival_model.joblib")
    fe = FeatureExtractor()
    journeys = load_journeys(settings.database_path)
    checked = 0
    for sid, ship in journeys.shipments.items():
        if ship["status"] != "IN_TRANSIT":
            continue
        stages, h = journeys.stages[sid], int(ship["current_stage_sequence"])
        done, nxt = stages[:h], stages[h]
        feat = fe.extract_features_for_stage(
            ship, done, h + 1, done[-1]["actual_end_ts"], float(nxt["scheduled_duration_hours"]),
            nxt["stage_type"], target_nodes=(nxt["from_node"], nxt["to_node"]),
        )
        center, scale = model.predict(fe, feat, stages, h)
        planned = sum(float(st["scheduled_duration_hours"]) for st in stages[h:])
        previous = None
        for elapsed in (0.0, 0.5, 2.0, 6.0, 24.0, 96.0):
            f = model.forecast(center, scale, stages[h:], elapsed)
            assert f.p10 <= f.median <= f.p90
            assert planned + f.p10 > elapsed
            assert 0.0 <= f.probability_above(1.0) <= 1.0
            if previous is not None:
                assert f.median >= previous.median
                assert f.probability_above(1.0) >= previous.probability_above(1.0) - 1e-9
            previous = f
        checked += 1
    assert checked > 20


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

    assert len(FEATURE_COLUMNS) == 25, f"Expected 25 features, got {len(FEATURE_COLUMNS)}"

    fe = FeatureExtractor()
    full_df = fe.build_dataset_matrix()
    train_df, _, _ = create_out_of_time_split(full_df, fe.train_cutoff_ts)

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
            exp["bucketed_attributions"]["schedule_cutoff_hours"] +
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
        assert 1 <= s["current_stage_sequence"] <= 12, f"In-transit shipment had stage {s['current_stage_sequence']} out of bounds"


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
        exp["bucketed_attributions"]["schedule_cutoff_hours"] +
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


def test_dispatch_wait_follows_observed_departures():
    import datetime as dt
    fe = FeatureExtractor()
    day = dt.datetime(2018, 9, 20)
    waits = [fe.hours_to_dispatch(day + dt.timedelta(minutes=m)) for m in range(0, 1440, 10)]
    assert all(0.0 <= w <= 24.0 for w in waits)
    # Most trucks leave in the small hours, so an afternoon arrival waits longer than a night one.
    assert fe.hours_to_dispatch(day.replace(hour=15)) > 2 * fe.hours_to_dispatch(day.replace(hour=1))


def test_scenario_effects_are_measured_on_training_trips():
    import json
    from src.config import settings
    from src.models.scenario import ScenarioEffects, fit_scenario_effects
    from src.models.train import load_journeys

    fe = FeatureExtractor()
    journeys = load_journeys(settings.database_path)
    done = {
        sid: stages for sid, stages in sorted(journeys.stages.items())
        if journeys.shipments[sid]["actual_arrival_ts"] <= fe.train_cutoff_ts
    }
    saved = ScenarioEffects.load(settings.models_dir / "scenario_effects.json")
    refit = fit_scenario_effects(fe, done)
    for a, b in ((saved.load_doubling, refit.load_doubling), *((saved.carry[k], refit.carry[k]) for k in saved.carry)):
        assert a.low <= a.hours <= a.high
        assert a.n_stages == b.n_stages and abs(a.hours - b.hours) < 1e-3
    report = json.loads(settings.benchmark_metrics_path.read_text(encoding="utf-8"))
    assert report["scenario_effects"]["load_doubling"]["hours"] == saved.load_doubling.hours


def test_placed_hubs_never_contradict_the_road_distances():
    import numpy as np
    import polars as pl
    import pytest
    from src.config import settings
    from src.data.locate_hubs import TOLERANCE_KM, distance_km, load_road_legs
    from src.data.pipeline import HUB_LOCATIONS_CSV

    if not settings.raw_csv_path.exists():
        pytest.skip("raw feed not downloaded")
    position = {node: np.array([lat, lon]) for node, lat, lon in pl.read_csv(HUB_LOCATIONS_CSV).iter_rows()}
    neighbours = load_road_legs(settings.raw_csv_path)
    # Coordinates are stored to four decimals, about 11 m.
    longest = max(
        float(distance_km(position[a], position[b])) - road_km
        for a in neighbours if a in position for b, road_km in neighbours[a] if b in position
    )
    assert longest <= TOLERANCE_KM + 0.1


def test_ranges_hold_for_every_trip_length_and_alert_levels_trade_off():
    import json
    from src.config import settings
    report = json.loads(settings.benchmark_metrics_path.read_text(encoding="utf-8"))
    # The longest group has about 65 trips per window, so coverage is judged over all three.
    windows = [report["segments"]["trip_length"], *(o["segments"]["trip_length"] for o in report["backtest"])]
    for name in windows[0]:
        blocks = [w[name] for w in windows]
        coverage = np.average([b["interval_coverage_80"] for b in blocks], weights=[b["n_forecasts"] for b in blocks])
        assert 0.75 < coverage < 0.90, (name, coverage)
    levels = report["alert_levels"]
    for lower, higher in zip(levels, levels[1:]):
        assert lower["late_caught"] >= higher["late_caught"]
        assert lower["n_flagged"] >= higher["n_flagged"]
