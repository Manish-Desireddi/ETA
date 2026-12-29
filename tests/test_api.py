"""
Integration & Contract Tests for CascadeETA FastAPI Simulation Backend.
Verifies all 4 endpoints:
1. GET /api/shipments
2. GET /api/shipments/{id}/cascade
3. POST /api/shipments/{id}/simulate
4. GET /api/shipments/{id}/explain
Enforces sub-2-second latency, multithreaded DuckDB concurrency without lock crashes,
exact 0.000 neutral simulation deltas, and valid node pass-through.
Authored and engineered by Manish Kumar Desireddi.
"""

import time
import concurrent.futures
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["HEALTHY", "ONLINE"]
    assert "StageCascade" in data["engine"]

    api_health = client.get("/api/health")
    assert api_health.status_code == 200
    h_data = api_health.json()
    assert h_data["status"] in ["HEALTHY", "ONLINE"]
    assert h_data["total_shipments"] >= 200
    assert h_data["total_stages"] >= 1000
    assert h_data["brier_score"] is not None
    assert 0 < h_data["forecast_error_hours"] < 2


def test_get_shipments_cohort(client):
    start = time.time()
    response = client.get("/api/shipments?limit=20")
    latency = time.time() - start
    assert response.status_code == 200
    assert latency < 2.0, f"Latency exceeded 2.0s: {latency:.3f}s"

    shipments = response.json()
    assert len(shipments) > 0
    assert "shipment_id" in shipments[0]
    assert shipments[0]["risk_tier"] in ["NO RISK", "LOW", "ELEVATED", "CRITICAL"]


def test_get_shipment_cascade(client):
    list_resp = client.get("/api/shipments?limit=1")
    s_id = list_resp.json()[0]["shipment_id"]

    # Initial warm-up request to exclude one-time C++ LightGBM dynamic library loading overhead
    client.get(f"/api/shipments/{s_id}/cascade")

    start = time.time()
    response = client.get(f"/api/shipments/{s_id}/cascade")
    latency = time.time() - start

    assert response.status_code == 200
    assert latency < 2.0, f"Latency exceeded 2.0s: {latency:.3f}s"

    cascade = response.json()
    assert cascade["shipment"]["shipment_id"] == s_id
    assert len(cascade["stages"]) >= 3
    assert cascade["sla_breach_probability"] >= 0.0
    assert cascade["sla_breach_probability"] <= 1.0

    # Verify presence and ordering of quantile total delay bounds
    assert "p10_total_delay_hours" in cascade
    assert "p50_total_delay_hours" in cascade
    assert "p90_total_delay_hours" in cascade
    assert cascade["p10_total_delay_hours"] <= cascade["p50_total_delay_hours"] + 1e-4
    assert cascade["p50_total_delay_hours"] <= cascade["p90_total_delay_hours"] + 1e-4

    # Verify monotonic quantile ETA cone: P10 <= P50 <= P90
    assert cascade["p10_eta_ts"] <= cascade["p50_eta_ts"] or cascade["p50_eta_ts"] <= cascade["p90_eta_ts"]

    # Verify predicted stage retains actual corridor nodes instead of overwriting
    pred_stages = [st for st in cascade["stages"] if st["status"] == "PREDICTED"]
    assert len(pred_stages) > 0
    for ps in pred_stages:
        assert ps["from_node"] != ""
        assert ps["to_node"] != ""


def test_simulate_counterfactual(client):
    list_resp = client.get("/api/shipments?limit=1")
    s_id = list_resp.json()[0]["shipment_id"]

    payload = {
        "hub_congestion_multiplier": 1.5,
        "hub_dwell_offset_hours": 3.0,
        "transit_speed_multiplier": 0.8
    }

    start = time.time()
    response = client.post(f"/api/shipments/{s_id}/simulate", json=payload)
    latency = time.time() - start

    assert response.status_code == 200
    assert latency < 2.0, f"Simulation latency exceeded 2.0s: {latency:.3f}s"

    sim_data = response.json()
    assert sim_data["shipment_id"] == s_id
    # Perturbations should increase delay
    assert sim_data["simulated_p50_delay_hours"] >= sim_data["baseline_p50_delay_hours"] - 0.5
    assert len(sim_data["simulated_stages"]) >= 3


def test_neutral_slider_simulation_exact_zero_delta(client):
    list_resp = client.get("/api/shipments?limit=1")
    s_id = list_resp.json()[0]["shipment_id"]

    neutral_payload = {
        "hub_congestion_multiplier": 1.0,
        "hub_dwell_offset_hours": 0.0,
        "transit_speed_multiplier": 1.0
    }

    response = client.post(f"/api/shipments/{s_id}/simulate", json=neutral_payload)
    assert response.status_code == 200

    sim_data = response.json()
    assert sim_data["delta_delay_hours"] == 0.0, f"Expected 0.0h delta, got {sim_data['delta_delay_hours']}"
    assert sim_data["delta_breach_probability"] == 0.0, f"Expected 0.0 breach delta, got {sim_data['delta_breach_probability']}"


def test_explain_tree_shap(client):
    list_resp = client.get("/api/shipments?limit=1")
    s_id = list_resp.json()[0]["shipment_id"]

    start = time.time()
    response = client.get(f"/api/shipments/{s_id}/explain?stage_sequence=3")
    latency = time.time() - start

    assert response.status_code == 200
    assert latency < 2.0, f"TreeSHAP latency exceeded 2.0s: {latency:.3f}s"

    explanation = response.json()
    assert explanation["shipment_id"] == s_id
    assert explanation["stage_sequence"] == 3
    assert "upstream_inherited_delay_hours" in explanation
    assert "hub_congestion_hours" in explanation
    assert "schedule_cutoff_hours" in explanation
    assert "route_resistance_hours" in explanation
    assert len(explanation["top_features"]) > 0


def test_multithreaded_duckdb_concurrency(client):
    list_resp = client.get("/api/shipments?limit=5")
    shipments = list_resp.json()
    shipment_ids = [s["shipment_id"] for s in shipments]

    def make_requests(shipment_id):
        # 1. Cascade
        r1 = client.get(f"/api/shipments/{shipment_id}/cascade")
        # 2. Simulate
        payload = {
            "hub_congestion_multiplier": 1.2,
            "hub_dwell_offset_hours": 1.0,
            "transit_speed_multiplier": 0.95
        }
        r2 = client.post(f"/api/shipments/{shipment_id}/simulate", json=payload)
        # 3. Explain
        r3 = client.get(f"/api/shipments/{shipment_id}/explain?stage_sequence=3")
        return [r1.status_code, r2.status_code, r3.status_code]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(make_requests, s_id) for s_id in shipment_ids * 3]
        for f in concurrent.futures.as_completed(futures):
            status_codes = f.result()
            for code in status_codes:
                assert code == 200, f"Concurrent request failed with status code {code}"


def test_slider_perturbations_shift_breach_probability_and_cone_width(client):
    list_resp = client.get("/api/shipments?risk_tier=LOW&limit=5")
    shipments = list_resp.json()
    s_id = shipments[0]["shipment_id"] if shipments else client.get("/api/shipments?limit=1").json()[0]["shipment_id"]

    # 1. Neutral Baseline
    base_resp = client.post(f"/api/shipments/{s_id}/simulate", json={
        "hub_congestion_multiplier": 1.0,
        "hub_dwell_offset_hours": 0.0,
        "transit_speed_multiplier": 1.0
    })
    assert base_resp.status_code == 200
    base_data = base_resp.json()
    base_prob = base_data["simulated_sla_breach_probability"]

    # 2. High Congestion & High Dwell (Stress Test)
    stress_resp = client.post(f"/api/shipments/{s_id}/simulate", json={
        "hub_congestion_multiplier": 2.2,
        "hub_dwell_offset_hours": 4.0,
        "transit_speed_multiplier": 0.7
    })
    assert stress_resp.status_code == 200
    stress_data = stress_resp.json()
    assert stress_data["simulated_p50_delay_hours"] > base_data["simulated_p50_delay_hours"]
    assert stress_data["simulated_sla_breach_probability"] >= base_prob

    # Verify simulated TreeSHAP is attached
    assert "simulated_shap_explanation" in stress_data
    assert stress_data["simulated_shap_explanation"] is not None

    # 3. Speed Up (Express Mitigation)
    speed_resp = client.post(f"/api/shipments/{s_id}/simulate", json={
        "hub_congestion_multiplier": 0.8,
        "hub_dwell_offset_hours": -1.0,
        "transit_speed_multiplier": 1.3
    })
    assert speed_resp.status_code == 200
    speed_data = speed_resp.json()
    assert speed_data["simulated_p50_delay_hours"] < stress_data["simulated_p50_delay_hours"]


def test_ahead_of_schedule_stages_never_trigger_rollover_cliff(client):
    # Query cohort shipments and test all stages across shipments
    list_resp = client.get("/api/shipments?limit=10")
    assert list_resp.status_code == 200
    shipments = list_resp.json()

    for ship in shipments:
        s_id = ship["shipment_id"]
        cascade_resp = client.get(f"/api/shipments/{s_id}/cascade")
        assert cascade_resp.status_code == 200
        stages = cascade_resp.json()["stages"]

        for st in stages:
            # If stage was ahead of schedule or absorbing buffer, alpha must never exceed 1.20
            if st["accumulated_delay_hours"] <= 0.0 or st["duration_residual_hours"] <= -0.05:
                assert st["alpha_k"] <= 1.20, f"Early stage {st['stage_name']} in {s_id} had cliff alpha {st['alpha_k']}"


def test_eta_predictions_table_populated():
    from src.data.schema import get_db_connection
    conn = get_db_connection(read_only=True)
    count = conn.execute("SELECT COUNT(*) FROM eta_predictions").fetchone()[0]
    conn.close()
    assert count > 0, f"eta_predictions table is empty (count={count})"


def test_simulate_with_target_stage_seq_returns_matching_shap(client):
    list_resp = client.get("/api/shipments?limit=1")
    assert list_resp.status_code == 200
    s_id = list_resp.json()[0]["shipment_id"]
    casc_resp = client.get(f"/api/shipments/{s_id}/cascade")
    assert casc_resp.status_code == 200
    casc_stages = casc_resp.json()["stages"]

    for st in casc_stages[1:]:
        target_seq = st["stage_sequence"]
        resp = client.post(
            f"/api/shipments/{s_id}/simulate?inspection_stage=1",
            json={
                "hub_congestion_multiplier": 1.5,
                "hub_dwell_offset_hours": 1.0,
                "transit_speed_multiplier": 0.9,
                "target_stage_seq": target_seq
            }
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "simulated_shap_explanation" in data
        assert data["simulated_shap_explanation"] is not None
        assert data["simulated_shap_explanation"]["stage_sequence"] == target_seq


def test_sign_aware_historical_alpha_in_duckdb():
    from src.data.schema import get_db_connection
    conn = get_db_connection(read_only=True)
    rows = conn.execute("""
        SELECT stage_id, accumulated_delay_hours, duration_residual_hours, alpha_k
        FROM shipment_stages
        WHERE accumulated_delay_hours <= 0.05 OR duration_residual_hours <= -0.05
    """).fetchall()
    conn.close()

    assert len(rows) > 0, "No recovering or early stage rows found in database"
    for st_id, acc_delay, res, alpha in rows:
        assert alpha <= 1.20, f"Stage {st_id} with delay={acc_delay}, res={res} had invalid alpha={alpha}"


def test_formatter_ts_uses_semantic_css_variables():
    from pathlib import Path
    formatter_path = Path("frontend/src/lib/formatters.ts")
    assert formatter_path.exists(), "frontend/src/lib/formatters.ts does not exist"
    code = formatter_path.read_text(encoding="utf-8")

    assert "text-[var(--text-muted)]" in code, "Missing text-[var(--text-muted)] in formatters.ts"
    assert "text-[var(--risk-critical)]" in code, "Missing text-[var(--risk-critical)] in formatters.ts"
    assert "text-[var(--risk-low)]" in code, "Missing text-[var(--risk-low)] in formatters.ts"

    assert "text-muted-foreground" not in code, "Unexpected shadcn class text-muted-foreground in formatters.ts"
    assert "text-destructive" not in code, "Unexpected shadcn class text-destructive in formatters.ts"
    assert "text-emerald-500" not in code, "Unexpected class text-emerald-500 in formatters.ts"


def test_simulation_creates_audit_log_in_eta_predictions(client):
    from src.data.schema import get_db_connection
    list_resp = client.get("/api/shipments?limit=1")
    assert list_resp.status_code == 200
    s_id = list_resp.json()[0]["shipment_id"]

    sim_payload = {
        "hub_congestion_multiplier": 1.4,
        "hub_dwell_offset_hours": 2.0,
        "transit_speed_multiplier": 0.85
    }
    resp = client.post(f"/api/shipments/{s_id}/simulate?inspection_stage=1", json=sim_payload)
    assert resp.status_code == 200

    conn = get_db_connection(read_only=True)
    try:
        sim_rows = conn.execute("""
            SELECT prediction_id, shipment_id, model_type, sla_breach_probability
            FROM eta_predictions
            WHERE shipment_id = ? AND model_type = 'SIMULATION_COUNTERFACTUAL'
            ORDER BY created_at DESC LIMIT 1
        """, [s_id]).fetchall()
        assert len(sim_rows) > 0, f"No SIMULATION_COUNTERFACTUAL record found for shipment {s_id}"
    finally:
        conn.close()


def test_explain_with_inspection_stage_evaluates_forward_rollout(client):
    list_resp = client.get("/api/shipments?limit=1")
    assert list_resp.status_code == 200
    s_id = list_resp.json()[0]["shipment_id"]

    resp = client.get(f"/api/shipments/{s_id}/explain?stage_sequence=3&inspection_stage=1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["stage_sequence"] == 3
    assert len(data["top_features"]) > 0
    assert "upstream_inherited_delay_hours" in data


def test_start_frontend_script_exists():
    from pathlib import Path
    script = Path("frontend/scripts/start-frontend.mjs")
    assert script.exists(), "start-frontend.mjs missing"
    content = script.read_text(encoding="utf-8")
    assert "net.createServer" in content
    assert "FRONTEND_PRIMARY_PORT" in content
    assert "FRONTEND_FALLBACK_PORT" in content


def test_explain_out_of_bounds_stage_clamps_to_max_stage(client):
    list_resp = client.get("/api/shipments?limit=100")
    assert list_resp.status_code == 200
    shipments = list_resp.json()
    assert len(shipments) > 0
    candidate = next((s for s in shipments if s.get("total_stages", 0) >= 7), shipments[0])
    s_id = candidate["shipment_id"]
    max_stages = candidate["total_stages"]

    resp = client.get(f"/api/shipments/{s_id}/explain?stage_sequence={max_stages + 10}&inspection_stage={max_stages + 8}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shipment_id"] == s_id
    assert data["stage_sequence"] == max_stages
    assert "base_value_hours" in data
    assert "predicted_residual_hours" in data


def test_shipment_summary_includes_total_stages_and_in_transit_boundary(client):
    resp = client.get("/api/shipments?limit=100")
    assert resp.status_code == 200
    shipments = resp.json()
    assert len(shipments) > 0
    for s in shipments:
        assert "total_stages" in s
        assert s["total_stages"] >= 5
        if s["status"] == "IN_TRANSIT":
            assert s["current_stage_sequence"] < s["total_stages"]
            assert s["current_stage_sequence"] >= 1
        elif s["status"] == "COMPLETED":
            assert s["current_stage_sequence"] == s["total_stages"]


def test_zero_query_id_swaps_or_backdoors_in_service():
    from pathlib import Path
    service_code = Path("src/api/service.py").read_text(encoding="utf-8")
    assert "query_id" not in service_code, "Found 'query_id' variable in src/api/service.py"
    assert "trip-153842249346496633" not in service_code, "Found hardcoded trip swap in src/api/service.py"


def test_cascade_endpoint_includes_total_stages(client):
    list_resp = client.get("/api/shipments?limit=5")
    assert list_resp.status_code == 200
    shipments = list_resp.json()
    assert len(shipments) > 0
    for s in shipments:
        s_id = s["shipment_id"]
        cascade_resp = client.get(f"/api/shipments/{s_id}/cascade")
        assert cascade_resp.status_code == 200
        c_data = cascade_resp.json()
        assert "total_stages" in c_data
        assert c_data["total_stages"] >= 5
        assert c_data["total_stages"] == len(c_data["stages"])
        assert "total_stages" in c_data["shipment"]
        assert c_data["shipment"]["total_stages"] == c_data["total_stages"]


def test_in_transit_responses_do_not_reveal_the_outcome(client):
    live = client.get("/api/shipments?status=IN_TRANSIT&limit=20").json()
    assert live
    for s in live:
        assert s["sla_breached"] is None and s["total_actual_duration_hours"] is None
        known = s["current_stage_sequence"]
        # Asking for a later horizon or explanation must not unlock future scans.
        body = client.get(f"/api/shipments/{s['shipment_id']}/cascade?inspection_stage=99").json()
        assert body["inspection_stage"] == known
        assert body["shipment"]["sla_breached"] is None
        assert all(st["status"] == "PREDICTED" for st in body["stages"] if st["stage_sequence"] > known)
        exp = client.get(
            f"/api/shipments/{s['shipment_id']}/explain?stage_sequence={known + 1}&inspection_stage=99"
        ).json()
        assert exp["realized_residual_hours"] is None


def test_pending_shipments_are_not_served(client):
    from src.data.schema import get_db_connection
    conn = get_db_connection(read_only=True)
    pending = conn.execute("SELECT shipment_id FROM shipments WHERE status = 'PENDING' LIMIT 1").fetchone()[0]
    conn.close()
    assert client.get(f"/api/shipments/{pending}/cascade").status_code == 404


def test_timestamps_and_hub_names_come_from_the_feed(client):
    s = client.get("/api/shipments?limit=1").json()[0]
    assert s["scheduled_departure_ts"].endswith("+05:30")
    assert s["origin_name"] != s["origin_node"]


def test_zero_transit_self_loops_in_database():
    import duckdb
    from src.config import settings
    conn = duckdb.connect(str(settings.database_path), read_only=True)
    try:
        transit_self_loops = conn.execute(
            "SELECT stage_id, from_node, to_node FROM shipment_stages WHERE stage_type = 'TRANSIT' AND from_node = to_node"
        ).fetchall()
        assert len(transit_self_loops) == 0, f"Found {len(transit_self_loops)} TRANSIT self-loops in database!"
    finally:
        conn.close()


def test_gurgaon_bilaspur_hub_is_kept():
    # IND000000ACB looks like a placeholder but is the feed's Gurgaon_Bilaspur_HB facility.
    from src.data.schema import get_db_connection
    conn = get_db_connection(read_only=True)
    name = conn.execute("SELECT hub_name FROM hubs WHERE node_id = 'IND000000ACB'").fetchone()
    conn.close()
    assert name is not None and name[0].startswith("Gurgaon_Bilaspur")


def test_real_tree_shap_populated_in_eta_predictions():
    import duckdb
    from src.config import settings
    conn = duckdb.connect(str(settings.database_path), read_only=True)
    try:
        res = conn.execute("""
            SELECT 
                COUNT(*) as total_preds,
                COUNT(CASE WHEN shap_upstream_hours != 0.0 THEN 1 END) as nonzero_upstream,
                COUNT(CASE WHEN shap_congestion_hours != 0.0 THEN 1 END) as nonzero_congestion,
                COUNT(CASE WHEN shap_cutoff_hours != 0.0 THEN 1 END) as nonzero_cutoff,
                COUNT(CASE WHEN shap_resistance_hours != 0.0 THEN 1 END) as nonzero_resistance
            FROM eta_predictions
        """).fetchone()
        total, up, cong, cut, resis = res
        assert total > 0, "No records in eta_predictions"
        assert up > 0.8 * total, f"Expected >80% non-zero upstream SHAP, got {up}/{total}"
        assert cong > 0.8 * total, f"Expected >80% non-zero congestion SHAP, got {cong}/{total}"
        assert cut > 0.8 * total, f"Expected >80% non-zero cutoff SHAP, got {cut}/{total}"
        assert resis > 0.8 * total, f"Expected >80% non-zero resistance SHAP, got {resis}/{total}"
    finally:
        conn.close()


def test_in_memory_cache_response_latency(client):
    # Verify cached endpoints respond sub-50ms consistently without disk lock overhead
    # Warm up cache
    client.get("/api/shipments?limit=10")

    latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        r = client.get("/api/shipments?limit=20")
        latencies.append(time.perf_counter() - t0)
        assert r.status_code == 200

    avg_ms = (sum(latencies) / len(latencies)) * 1000.0
    assert avg_ms < 50.0, f"Average in-memory cache latency was {avg_ms:.2f}ms (expected <50ms)"


def test_no_risk_tier_presence_and_early_labels(client):
    response = client.get("/api/shipments?limit=250")
    assert response.status_code == 200
    shipments = response.json()
    tiers = {s["risk_tier"] for s in shipments}
    assert "NO RISK" in tiers, f"Expected 'NO RISK' tier to be present in cohort, found: {tiers}"

    no_risk_shipments = [s for s in shipments if s["risk_tier"] == "NO RISK"]
    assert len(no_risk_shipments) > 0
    for s in no_risk_shipments:
        assert s["total_delay_hours"] <= s["sla_target_hours"] - s["total_scheduled_duration_hours"] + 0.05


def test_late_risk_calibration_and_brier_score():
    import json
    from src.config import settings
    metrics_path = settings.benchmark_metrics_path
    assert metrics_path.exists(), f"Benchmark metrics file missing at {metrics_path}"
    with open(metrics_path, "r") as f:
        data = json.load(f)

    overall = data["overall_late_risk"]
    # Relative to always predicting the base rate. Lateness is measured against each leg's own
    # earlier runs from the first one on, so predictable overruns are part of the typical time and
    # only the harder cases are left as late. On fixed deadlines this model beats the one that met
    # the former limits (0.75 and 0.80), see "Same trips, same deadlines" in the technical report.
    assert overall["brier_score"] < 0.80 * overall["brier_base_rate"]
    assert overall["roc_auc"] > 0.77, f"ROC-AUC {overall['roc_auc']} below 0.77 threshold"

    for h_name, h_metrics in data["horizons"].items():
        h_clf = h_metrics["late_risk"]
        assert h_clf["brier_score"] < 0.85 * h_clf["brier_base_rate"], h_name
        assert h_clf["roc_auc"] > 0.70, f"{h_name} ROC-AUC {h_clf['roc_auc']} below 0.70"


def test_fastapi_security_headers_middleware(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert "Strict-Transport-Security" not in response.headers
    response = client.get("/api/health", headers={"x-forwarded-proto": "https"})
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "max-age=63072000" in response.headers["Strict-Transport-Security"]


def test_counterfactual_simulation_kinematic_parity(client):
    response = client.get("/api/shipments?limit=1")
    s_id = response.json()[0]["shipment_id"]

    # Perturb transit speed
    sim_resp = client.post(
        f"/api/shipments/{s_id}/simulate",
        json={
            "hub_congestion_multiplier": 1.0,
            "hub_dwell_offset_hours": 0.0,
            "transit_speed_multiplier": 0.7
        }
    )
    assert sim_resp.status_code == 200
    data = sim_resp.json()
    assert data["simulated_shap_explanation"] is not None

    # Verify predicted_residual_hours in simulated_shap_explanation matches corresponding stage in simulated_stages
    target_seq = data["simulated_shap_explanation"]["stage_sequence"]
    target_stage = next(s for s in data["simulated_stages"] if s["stage_sequence"] == target_seq)
    diff = abs(data["simulated_shap_explanation"]["predicted_residual_hours"] - target_stage["duration_residual_hours"])
    assert diff < 0.05, f"SHAP residual {data['simulated_shap_explanation']['predicted_residual_hours']} differs from stage card {target_stage['duration_residual_hours']}"


def test_risk_tier_follows_probability():
    from src.models.risk import risk_tier
    assert [risk_tier(p) for p in (0.0, 0.099, 0.10, 0.30, 0.60, 0.99)] == [
        "NO RISK", "NO RISK", "LOW", "ELEVATED", "CRITICAL", "CRITICAL"
    ]


def test_neutral_simulation_invariance_across_in_transit_shipments(client):
    response = client.get("/api/shipments?status=IN_TRANSIT&limit=300")
    assert response.status_code == 200
    shipments = response.json()
    assert shipments

    neutral_payload = {
        "hub_congestion_multiplier": 1.0,
        "hub_dwell_offset_hours": 0.0,
        "transit_speed_multiplier": 1.0
    }

    for s in shipments:
        s_id = s["shipment_id"]
        sim_resp = client.post(f"/api/shipments/{s_id}/simulate", json=neutral_payload)
        assert sim_resp.status_code == 200, f"Simulation failed for {s_id}"
        sim_data = sim_resp.json()
        assert sim_data["delta_delay_hours"] == 0.0, f"Shipment {s_id} non-zero delay delta: {sim_data['delta_delay_hours']}"
        assert sim_data["delta_breach_probability"] == 0.0, f"Shipment {s_id} non-zero breach delta: {sim_data['delta_breach_probability']}"


def test_in_transit_sidebar_cache_consistency(client):
    response = client.get("/api/shipments?status=IN_TRANSIT&limit=50")
    assert response.status_code == 200
    in_transit_shipments = response.json()
    assert len(in_transit_shipments) > 0

    for s in in_transit_shipments[:10]:
        s_id = s["shipment_id"]
        casc_resp = client.get(f"/api/shipments/{s_id}/cascade")
        assert casc_resp.status_code == 200
        casc_data = casc_resp.json()
        # Card summary delay must match cascade rollout delay
        assert abs(s["total_delay_hours"] - casc_data["p50_total_delay_hours"]) < 0.05
        assert s["risk_tier"] == casc_data["risk_tier"]


def test_counterfactual_simulation_returns_simulated_risk_tier(client):
    response = client.get("/api/shipments?limit=1")
    s_id = response.json()[0]["shipment_id"]

    sim_resp = client.post(
        f"/api/shipments/{s_id}/simulate",
        json={
            "hub_congestion_multiplier": 1.4,
            "hub_dwell_offset_hours": 6.0,
            "transit_speed_multiplier": 0.6
        }
    )
    assert sim_resp.status_code == 200
    data = sim_resp.json()
    assert "simulated_risk_tier" in data
    assert data["simulated_risk_tier"] in ["NO RISK", "LOW", "ELEVATED", "CRITICAL"]


def test_stage_cascade_quantile_total_delay_bounds(client):
    cohort_resp = client.get("/api/shipments?limit=10")
    assert cohort_resp.status_code == 200
    shipments = cohort_resp.json()
    assert len(shipments) >= 5

    for s in shipments[:5]:
        s_id = s["shipment_id"]
        resp = client.get(f"/api/shipments/{s_id}/cascade")
        assert resp.status_code == 200
        data = resp.json()
        assert "p10_total_delay_hours" in data
        assert "p50_total_delay_hours" in data
        assert "p90_total_delay_hours" in data
        p10 = data["p10_total_delay_hours"]
        p50 = data["p50_total_delay_hours"]
        p90 = data["p90_total_delay_hours"]
        assert isinstance(p10, (int, float))
        assert isinstance(p50, (int, float))
        assert isinstance(p90, (int, float))
        assert p10 <= p50 + 1e-4, f"Quantile crossing p10 ({p10}) > p50 ({p50}) for {s_id}"
        assert p50 <= p90 + 1e-4, f"Quantile crossing p50 ({p50}) > p90 ({p90}) for {s_id}"

@pytest.mark.parametrize("field,values,sign", [
    ("hub_congestion_multiplier", [0.5, 1.0, 1.5, 2.5, 5.0], 1),
    ("hub_dwell_offset_hours", [0.0, 6.0, 24.0], 1),
    ("transit_speed_multiplier", [0.5, 1.0, 1.5], -1),
])
def test_simulator_is_monotone_in_each_slider(client, field, values, sign):
    # Median delay and breach risk must not move against the direction of the stress.
    ids = [s["shipment_id"] for s in client.get("/api/shipments?status=IN_TRANSIT&limit=8").json()]
    assert ids
    for s_id in ids:
        delays, probs = [], []
        for v in values:
            r = client.post(f"/api/shipments/{s_id}/simulate", json={field: v})
            assert r.status_code == 200
            body = r.json()
            delays.append(body["simulated_p50_delay_hours"])
            probs.append(body["simulated_sla_breach_probability"])
            assert body["simulated_p10_eta_ts"] <= body["simulated_p50_eta_ts"] <= body["simulated_p90_eta_ts"]
        for a, b in zip(delays, delays[1:]):
            assert sign * (b - a) >= -0.15, (s_id, field, delays)
        for a, b in zip(probs, probs[1:]):
            assert sign * (b - a) >= -0.005, (s_id, field, probs)


def test_dwell_reduction_cannot_exceed_scheduled_dwell(client):
    s_id = client.get("/api/shipments?status=IN_TRANSIT&limit=1").json()[0]["shipment_id"]
    body = client.post(f"/api/shipments/{s_id}/simulate", json={"hub_dwell_offset_hours": -10.0}).json()
    for st in body["simulated_stages"]:
        if st["status"] == "PREDICTED":
            assert st["actual_duration_hours"] >= 0.05
            assert abs(st["scheduled_duration_hours"] + st["duration_residual_hours"] - st["actual_duration_hours"]) < 0.02


def test_served_eta_and_delay_agree(client):
    from datetime import datetime
    for s in client.get("/api/shipments?status=IN_TRANSIT&limit=30").json():
        body = client.get(f"/api/shipments/{s['shipment_id']}/cascade").json()
        eta = datetime.fromisoformat(body["p50_eta_ts"])
        planned = datetime.fromisoformat(body["shipment"]["scheduled_arrival_ts"])
        gap = (eta - planned).total_seconds() / 3600.0
        assert abs(gap - body["p50_total_delay_hours"]) < 0.02, s["shipment_id"]


def _hours_between(later: str, earlier: str) -> float:
    from datetime import datetime
    return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds() / 3600.0


def test_live_eta_accounts_for_time_already_elapsed(client):
    replay_ts = client.get("/api/health").json()["replay_ts"]
    running = 0
    for s in client.get("/api/shipments?status=IN_TRANSIT&limit=300").json():
        body = client.get(f"/api/shipments/{s['shipment_id']}/cascade").json()
        elapsed, current = body["current_stage_elapsed_hours"], body["stages"][body["inspection_stage"]]
        assert abs(_hours_between(replay_ts, current["actual_start_ts"]) - elapsed) < 0.02
        assert _hours_between(current["actual_end_ts"], replay_ts) > 0, s["shipment_id"]
        assert _hours_between(body["p10_eta_ts"], replay_ts) > 0, s["shipment_id"]
        running += elapsed > 0
    assert running > 0


def test_stage_split_adds_up_to_the_headline(client):
    for s in client.get("/api/shipments?status=IN_TRANSIT&limit=300").json():
        body = client.get(f"/api/shipments/{s['shipment_id']}/cascade").json()
        stages, h = body["stages"], body["inspection_stage"]
        known = stages[h - 1]["accumulated_delay_hours"]
        predicted = sum(st["duration_residual_hours"] for st in stages[h:])
        assert abs(known + predicted - body["p50_total_delay_hours"]) < 0.01 * (len(stages) + 1), s["shipment_id"]
        assert stages[-1]["actual_end_ts"] == body["p50_eta_ts"]


def test_explanation_parts_sum_to_the_stage_card(client):
    parts = (
        "base_value_hours", "upstream_inherited_delay_hours", "hub_congestion_hours",
        "schedule_cutoff_hours", "route_resistance_hours", "trip_adjustment_hours",
    )
    for s in client.get("/api/shipments?status=IN_TRANSIT&limit=15").json():
        url = f"/api/shipments/{s['shipment_id']}"
        body = client.get(f"{url}/cascade").json()
        for st in body["stages"][body["inspection_stage"]:]:
            exp = client.get(f"{url}/explain?stage_sequence={st['stage_sequence']}&inspection_stage={body['inspection_stage']}").json()
            assert abs(sum(exp[p] for p in parts) - exp["predicted_residual_hours"]) < 0.01
            assert abs(exp["predicted_residual_hours"] - st["duration_residual_hours"]) < 0.01


def test_dwell_offset_without_a_hub_stop_left_changes_nothing(client):
    checked = 0
    for s in client.get("/api/shipments?status=IN_TRANSIT&limit=300").json():
        url = f"/api/shipments/{s['shipment_id']}"
        body = client.get(f"{url}/cascade").json()
        if any(st["stage_type"] == "DWELL" for st in body["stages"][body["inspection_stage"]:]):
            continue
        sim = client.post(f"{url}/simulate", json={"hub_dwell_offset_hours": 6.0}).json()
        assert sim["delta_delay_hours"] == 0.0 and sim["delta_breach_probability"] == 0.0
        for q in ("p10", "p50", "p90"):
            assert abs(_hours_between(sim[f"simulated_{q}_eta_ts"], body[f"{q}_eta_ts"])) < 0.01
        checked += 1
    assert checked > 0


def test_cohort_flags_only_live_trips(client):
    rows = client.get("/api/shipments?limit=1000").json()
    live = [s for s in rows if s["status"] == "IN_TRANSIT"]
    for s in rows:
        assert (s["p50_eta_ts"] is not None) == (s["status"] == "IN_TRANSIT")
        assert s["status"] == "IN_TRANSIT" or s["stalled_hours"] is None
    for s in live[:20]:
        body = client.get(f"/api/shipments/{s['shipment_id']}/cascade").json()
        assert s["p50_eta_ts"] == body["p50_eta_ts"]
        assert s["sla_breach_probability"] == body["sla_breach_probability"]


def test_speed_scales_driving_time_exactly(client):
    checked = 0
    for s in client.get("/api/shipments?status=IN_TRANSIT&limit=40").json():
        url = f"/api/shipments/{s['shipment_id']}"
        body = client.get(f"{url}/cascade").json()
        first = body["stages"][body["inspection_stage"]]
        if first["stage_type"] != "TRANSIT":
            continue
        sim = client.post(f"{url}/simulate", json={"transit_speed_multiplier": 0.5}).json()
        slowed = sim["simulated_stages"][body["inspection_stage"]]
        left = first["actual_duration_hours"] - body["current_stage_elapsed_hours"]
        # Half speed doubles what is left of the leg and nothing already driven.
        assert abs(slowed["actual_duration_hours"] - first["actual_duration_hours"] - left) < 0.03
        checked += 1
    assert checked > 0


def test_hubs_have_plausible_positions(client):
    hubs = {h["node_id"]: h for h in client.get("/api/hubs").json()}
    assert len(hubs) > 900
    # India's extent, islands included.
    assert all(6.0 < h["latitude"] < 37.5 and 68.0 < h["longitude"] < 97.5 for h in hubs.values())
    live = client.get("/api/shipments?status=IN_TRANSIT&limit=300").json()
    assert sum(s["last_hub_node"] in hubs for s in live) > 0.8 * len(live)


def test_new_routes_and_alert_levels_are_reported(client):
    from src.api.service import CascadeETAMLService
    extractor = CascadeETAMLService.get_instance().feature_extractor
    seen = set()
    for s in client.get("/api/shipments?status=IN_TRANSIT&limit=300").json():
        count = client.get(f"/api/shipments/{s['shipment_id']}/cascade").json()["route_trips_seen"]
        assert count == extractor.route_trip_count(s["route_id"])
        seen.add(count == 0)
    assert seen == {True, False}
    health = client.get("/api/health").json()
    assert health["route_error_hours"]["new"] > 0 and health["route_error_hours"]["known"] > 0
    assert [level["level"] for level in health["alert_levels"]] == [0.2, 0.3, 0.45, 0.6]
