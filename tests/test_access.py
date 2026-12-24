"""
Tests for the request guard: key check, rate limits, metrics and health.
Authored and engineered by Manish Kumar Desireddi.
"""

import pytest
from fastapi.testclient import TestClient

from src.api.access import ApiGuardMiddleware, TokenBuckets
from src.api.main import app
from src.api.service import CascadeETAMLService

KEY = "local-test-key"
LIST_URL = "/api/shipments?limit=1"


def guarded(**options) -> TestClient:
    settings = {"api_key": None, "per_minute": 0, "simulate_per_minute": 0, **options}
    return TestClient(ApiGuardMiddleware(app, **settings))


@pytest.fixture(scope="module", autouse=True)
def loaded_service():
    return CascadeETAMLService.get_instance()


def test_bucket_allows_burst_then_refills():
    buckets = TokenBuckets(per_minute=60, burst=3)
    assert [buckets.wait_for("a", 0.0) for _ in range(3)] == [0.0, 0.0, 0.0]
    assert buckets.wait_for("a", 0.0) == pytest.approx(1.0)
    assert buckets.wait_for("b", 0.0) == 0.0
    assert buckets.wait_for("a", 1.01) == 0.0


def test_bucket_table_stays_bounded():
    buckets = TokenBuckets(per_minute=60, max_keys=50)
    for i in range(500):
        buckets.wait_for(str(i), 0.0)
    assert len(buckets._buckets) == 50


def test_key_is_required_only_when_configured():
    assert guarded().get(LIST_URL).status_code == 200
    client = guarded(api_key=KEY)
    refused = client.get(LIST_URL)
    assert refused.status_code == 401 and refused.json()["request_id"] == refused.headers["x-request-id"]
    assert client.get(LIST_URL, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get(LIST_URL, headers={"X-API-Key": KEY}).status_code == 200
    assert client.get("/metrics").status_code == 401
    # Uptime checks keep working without the key.
    assert client.get("/api/health").status_code == 200


def test_rate_limit_answers_429_with_retry_after():
    client = guarded(per_minute=20)  # burst of 5
    codes = [client.get(LIST_URL).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[-1] == 429
    refused = client.get(LIST_URL)
    assert int(refused.headers["retry-after"]) >= 1
    assert "Try again" in refused.json()["detail"]
    assert client.get("/health").status_code == 200


def test_simulations_have_a_tighter_limit():
    client = guarded(per_minute=400, simulate_per_minute=8)  # simulate burst of 2
    trip = client.get(LIST_URL).json()[0]["shipment_id"]
    url = f"/api/shipments/{trip}/simulate"
    assert [client.post(url, json={}).status_code for _ in range(3)] == [200, 200, 429]
    assert client.get(LIST_URL).status_code == 200


def test_client_address_is_trusted_only_with_the_key():
    def visitor(ip, key=KEY):
        return {"X-API-Key": key, "X-Client-IP": ip}

    keyed = guarded(api_key=KEY, per_minute=4)  # burst of 1
    assert keyed.get(LIST_URL, headers=visitor("10.0.0.1")).status_code == 200
    assert keyed.get(LIST_URL, headers=visitor("10.0.0.2")).status_code == 200
    assert keyed.get(LIST_URL, headers=visitor("10.0.0.1")).status_code == 429

    open_api = guarded(per_minute=4)
    assert open_api.get(LIST_URL, headers=visitor("10.0.0.1")).status_code == 200
    assert open_api.get(LIST_URL, headers=visitor("10.0.0.2")).status_code == 429


def test_metrics_label_by_route_template():
    client = guarded()
    trip = client.get(LIST_URL).json()[0]["shipment_id"]
    client.get(f"/api/shipments/{trip}/cascade")
    client.get("/api/no-such-route")
    body = client.get("/metrics").text
    assert 'route="/api/shipments/{shipment_id}/cascade",status="200"' in body
    assert 'route="unmatched",status="404"' in body
    assert trip not in body


def test_health_reports_degraded_when_forecasting_fails(loaded_service, monkeypatch):
    client = guarded()
    assert client.get("/api/health").json()["status"] == "ONLINE"
    monkeypatch.setattr(loaded_service, "arrival_model", None)
    broken = client.get("/api/health")
    assert broken.status_code == 503 and broken.json()["status"] == "DEGRADED"


def test_unhandled_errors_are_json_with_a_request_id(loaded_service, monkeypatch):
    client = guarded()
    trip = client.get(LIST_URL).json()[0]["shipment_id"]
    monkeypatch.setattr(loaded_service, "arrival_model", None)
    failed = client.get(f"/api/shipments/{trip}/cascade")
    assert failed.status_code == 500
    # `app` already carries its own guard, so the header lists the inner id first.
    assert failed.headers["x-request-id"].startswith(failed.json()["request_id"])
    assert "Traceback" not in failed.text


def test_first_release_field_names_still_work():
    client = guarded()
    trip = client.get("/api/shipments?status=IN_TRANSIT&limit=1").json()[0]["shipment_id"]
    url = f"/api/shipments/{trip}/simulate"
    old = client.post(url, json={"customs_dwell_offset_hours": 3.0, "downstream_port_congestion_multiplier": 1.5})
    new = client.post(url, json={"hub_dwell_offset_hours": 3.0, "hub_congestion_multiplier": 1.5})
    assert old.json() == new.json()
    assert new.json()["delta_delay_hours"] > 0
