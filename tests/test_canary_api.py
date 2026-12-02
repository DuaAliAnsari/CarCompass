"""Canary release through the real FastAPI app, with a stub candidate model."""
import pytest
from fastapi.testclient import TestClient

from src.app import create_app

CAR = {"make": "Toyota", "model": "Corolla", "year": 2016, "mileage": 75000}
TOKEN = {"X-Admin-Token": "s3cret"}


def stub_candidate(payload, defaults):
    return {
        "estimated_price_pkr": 1_234_567, "range_low_pkr": 1_000_000,
        "range_high_pkr": 1_500_000, "assumed_fields": [], "known_model": True,
        "model_version": "stub@1", "selected_model": "wsp_experiment",
    }


def broken_candidate(payload, defaults):
    raise RuntimeError("candidate blew up")


def make_client(model_dir, monkeypatch, candidate=stub_candidate, weight="100", **env):
    monkeypatch.setenv("CANARY_WEIGHT", weight)
    monkeypatch.setenv("CANARY_MAX_DIVERGENCE", "1000")  # stub price is unrelated to stable
    monkeypatch.setenv("CANARY_ADMIN_TOKEN", "s3cret")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return TestClient(create_app(str(model_dir), candidate=candidate))


def status(client):
    return client.get("/canary/status").json()


def test_without_a_candidate_the_canary_is_disabled(model_dir):
    client = TestClient(create_app(str(model_dir)))
    assert status(client)["state"] == "disabled"
    res = client.post("/predict", json=CAR)
    assert res.status_code == 200
    assert res.json()["variant"] == "stable"
    assert res.headers["x-canary-variant"] == "stable"


def test_full_weight_sends_predict_to_the_candidate(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="100")
    res = client.post("/predict", json=CAR)
    body = res.json()
    assert body["variant"] == "candidate" and body["selected_model"] == "wsp_experiment"
    assert body["estimated_price_pkr"] == 1_234_567
    assert res.headers["x-canary-variant"] == "candidate" and res.headers["x-request-id"]
    snap = status(client)
    assert snap["candidate_stats"]["requests"] == 1 and snap["stable"]["requests"] == 0
    assert snap["shadow_checks"] == 1  # stable also priced it, to measure the gap


def test_zero_weight_keeps_everything_on_stable(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="0")
    assert {client.post("/predict", json=CAR).json()["variant"] for _ in range(5)} == {"stable"}
    assert status(client)["candidate_stats"]["requests"] == 0


def test_force_header_picks_the_variant(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="0")
    forced = client.post("/predict", json=CAR, headers={"X-Canary-Force": "candidate"})
    assert forced.json()["variant"] == "candidate"
    client = make_client(model_dir, monkeypatch, weight="100")
    forced = client.post("/predict", json=CAR, headers={"X-Canary-Force": "stable"})
    assert forced.json()["variant"] == "stable"


def test_a_client_id_sticks_to_one_variant(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="50")
    for cid in ("alice", "bob", "carol", "dave"):
        seen = {client.post("/predict", json=CAR, headers={"X-Client-Id": cid}).json()["variant"]
                for _ in range(4)}
        assert len(seen) == 1


def test_split_is_close_to_the_weight(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="30")
    for _ in range(300):
        client.post("/predict", json=CAR)
    share = status(client)["observed_candidate_share_pct"]
    assert 20 <= share <= 40


def test_candidate_failure_falls_back_to_stable(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, candidate=broken_candidate, weight="100")
    res = client.post("/predict", json=CAR)
    body = res.json()
    assert res.status_code == 200 and body["variant"] == "stable"
    assert body["canary_fallback"] is True and body["estimated_price_pkr"] > 0
    snap = status(client)
    assert snap["candidate_stats"]["errors"] == 1 and snap["fallbacks"] == 1


def test_repeated_failures_roll_the_canary_back_automatically(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, candidate=broken_candidate, weight="100",
                         CANARY_MIN_REQUESTS="3")
    for _ in range(4):
        assert client.post("/predict", json=CAR).status_code == 200
    snap = status(client)
    assert snap["state"] == "rolled_back" and "error rate" in snap["reason"]
    after = client.post("/predict", json=CAR).json()
    assert after["variant"] == "stable" and "canary_fallback" not in after
    # the third failure tripped the guardrail; nothing reached the candidate afterwards
    assert status(client)["candidate_stats"]["requests"] == 3


def test_explain_works_for_the_candidate(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="100")
    body = client.post("/explain", json=CAR).json()
    assert body["variant"] == "candidate" and len(body["top_factors"]) >= 1
    assert "Canary candidate" in body["note"]


def test_admin_endpoints_need_the_token(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch)
    assert client.post("/canary/rollback").status_code == 401
    assert client.post("/canary/rollback", headers={"X-Admin-Token": "wrong"}).status_code == 401
    monkeypatch.delenv("CANARY_ADMIN_TOKEN")
    assert client.post("/canary/rollback", headers=TOKEN).status_code == 403  # admin is off


def test_promote_rollback_and_weight(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="10")
    assert client.post("/canary/promote", headers=TOKEN).json()["state"] == "promoted"
    assert client.post("/predict", json=CAR).json()["variant"] == "candidate"
    assert client.post("/canary/rollback", headers=TOKEN).json()["state"] == "rolled_back"
    assert client.post("/predict", json=CAR).json()["variant"] == "stable"
    snap = client.post("/canary/weight", headers=TOKEN, json={"weight": 100}).json()
    assert snap["state"] == "canary" and snap["weight_pct"] == 100.0
    assert client.post("/canary/weight", headers=TOKEN, json={"weight": 150}).status_code == 422
    assert client.post("/canary/reset", headers=TOKEN).json()["candidate_stats"]["requests"] == 0


def test_admin_actions_conflict_without_a_candidate(model_dir, monkeypatch):
    monkeypatch.setenv("CANARY_ADMIN_TOKEN", "s3cret")
    client = TestClient(create_app(str(model_dir)))
    assert client.post("/canary/promote", headers=TOKEN).status_code == 409


def test_feedback_scores_the_variant_that_answered(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="100")
    first = client.post("/predict", json=CAR).json()
    done = client.post("/canary/feedback", json={
        "request_id": first["request_id"], "actual_price_pkr": 1_334_567})
    assert done.status_code == 200 and done.json()["abs_error_pkr"] == 100_000
    assert status(client)["candidate_stats"]["mae_pkr"] == 100_000
    again = client.post("/canary/feedback", json={
        "request_id": first["request_id"], "actual_price_pkr": 1_334_567})
    assert again.status_code == 404
    bad = client.post("/canary/feedback", json={"request_id": "x", "actual_price_pkr": 0})
    assert bad.status_code == 422


def test_stats_and_health_report_the_canary(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch, weight="100")
    client.post("/predict", json=CAR)
    stats = client.get("/stats", headers={"Accept": "application/json"}).json()
    assert stats["canary"]["candidate_stats"]["requests"] == 1
    assert client.get("/health").json()["canary"] == {
        "state": "canary", "weight_pct": 100.0, "candidate": "stub_candidate"}


def test_status_polling_is_not_counted_as_traffic(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch)
    headers = {"Accept": "application/json"}
    before = client.get("/stats", headers=headers).json()["request_count"]
    for _ in range(3):
        client.get("/canary/status")
    assert client.get("/stats", headers=headers).json()["request_count"] == before


def test_canary_page_is_served(model_dir, monkeypatch):
    client = make_client(model_dir, monkeypatch)
    res = client.get("/canary")
    assert res.status_code == 200 and "text/html" in res.headers["content-type"]
    assert "Canary" in res.text


@pytest.mark.parametrize("path", ["/canary/promote", "/canary/rollback", "/canary/reset"])
def test_admin_posts_reject_anonymous_callers(model_dir, monkeypatch, path):
    client = make_client(model_dir, monkeypatch)
    assert client.post(path).status_code == 401
