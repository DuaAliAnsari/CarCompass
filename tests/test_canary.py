"""Canary controller: routing, guardrails, feedback. No web server or model needed."""
import pytest

from src.canary import (
    CANARY, CANDIDATE, DISABLED, PROMOTED, ROLLED_BACK, STABLE,
    CanaryController, Guardrails, bucket,
)


def make(weight=10.0, **rails):
    return CanaryController(available=True, weight=weight, candidate_name="wsp",
                            guardrails=Guardrails(**rails))


def share(ctl, n=4000):
    return sum(ctl.route(f"client-{i}") == CANDIDATE for i in range(n)) / n


def test_bucket_is_stable_and_in_range():
    assert bucket("alice") == bucket("alice")
    assert all(0.0 <= bucket(f"k{i}") < 100.0 for i in range(500))


def test_same_client_always_gets_same_variant():
    ctl = make(30)
    first = [ctl.route(f"user-{i}") for i in range(200)]
    assert first == [ctl.route(f"user-{i}") for i in range(200)]


def test_traffic_share_follows_the_weight():
    assert abs(share(make(10)) - 0.10) < 0.02
    assert abs(share(make(50)) - 0.50) < 0.03
    assert share(make(0)) == 0.0
    assert share(make(100)) == 1.0


def test_raising_the_weight_only_adds_clients_to_the_candidate():
    low, high = make(10), make(40)
    for i in range(1000):
        if low.route(f"c{i}") == CANDIDATE:
            assert high.route(f"c{i}") == CANDIDATE


def test_forced_variant_overrides_the_split():
    ctl = make(0)
    assert ctl.route("x", forced=CANDIDATE) == CANDIDATE
    assert ctl.route("x", forced=STABLE) == STABLE
    assert ctl.route("x", forced="nonsense") == STABLE


def test_no_candidate_means_disabled_and_stable_only():
    ctl = CanaryController(available=False)
    assert ctl.state == DISABLED
    assert ctl.route("x", forced=CANDIDATE) == STABLE
    for action in (ctl.promote, ctl.rollback, lambda: ctl.set_weight(5)):
        with pytest.raises(RuntimeError):
            action()


def test_env_switch_disables_the_canary(monkeypatch):
    monkeypatch.setenv("CANARY_ENABLED", "0")
    assert CanaryController.from_env(available=True).state == DISABLED
    monkeypatch.setenv("CANARY_ENABLED", "1")
    monkeypatch.setenv("CANARY_WEIGHT", "25")
    ctl = CanaryController.from_env(available=True)
    assert ctl.state == CANARY and ctl.weight == 25.0


def test_bad_env_weight_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("CANARY_WEIGHT", "lots")
    assert CanaryController.from_env(available=True).weight == 10.0
    monkeypatch.setenv("CANARY_WEIGHT", "250")
    assert CanaryController.from_env(available=True).weight == 100.0


def test_promote_sends_everything_to_the_candidate():
    ctl = make(10)
    ctl.promote()
    assert ctl.state == PROMOTED and share(ctl, 200) == 1.0
    assert ctl.snapshot()["weight_pct"] == 100.0


def test_rollback_sends_everything_to_stable():
    ctl = make(50)
    ctl.rollback("manual test")
    assert ctl.state == ROLLED_BACK and share(ctl, 200) == 0.0
    assert ctl.snapshot()["reason"] == "manual test"
    assert ctl.snapshot()["weight_pct"] == 0.0


def test_set_weight_validates_and_restarts_a_finished_canary():
    ctl = make(10)
    ctl.rollback()
    ctl.set_weight(20)
    assert ctl.state == CANARY and ctl.weight == 20.0
    for bad in (-1, 101, "abc", None):
        with pytest.raises(ValueError):
            ctl.set_weight(bad)


def test_error_rate_guardrail_rolls_back_automatically():
    ctl = make(10, min_requests=10, max_error_rate=0.2)
    for _ in range(8):
        ctl.record(CANDIDATE, 0.01)
    for _ in range(1):
        ctl.record(CANDIDATE, 0.01, error=True)
    assert ctl.state == CANARY  # only 9 requests so far: not judged yet
    ctl.record(CANDIDATE, 0.01, error=True)  # 10 requests, 20% -> not above the limit
    assert ctl.state == CANARY
    ctl.record(CANDIDATE, 0.01, error=True)  # 11 requests, 3 errors = 27%
    assert ctl.state == ROLLED_BACK
    assert "error rate" in ctl.snapshot()["reason"]
    assert ctl.snapshot()["events"][-1]["event"] == "auto_rollback"


def test_latency_guardrail_compares_with_stable():
    ctl = make(10, min_requests=5, max_latency_factor=2.0, latency_slack_ms=0.0)
    for _ in range(5):
        ctl.record(STABLE, 0.010)
    for _ in range(5):
        ctl.record(CANDIDATE, 0.015)  # 1.5x stable: allowed
    assert ctl.state == CANARY
    for _ in range(30):
        ctl.record(CANDIDATE, 0.100)  # drags the average past 2x
    assert ctl.state == ROLLED_BACK
    assert "latency" in ctl.snapshot()["reason"]


def test_divergence_guardrail_catches_a_model_that_disagrees():
    ctl = make(10, min_requests=5, max_divergence=0.25)
    for _ in range(5):
        ctl.record_divergence(0.02)
    assert ctl.state == CANARY
    for _ in range(10):
        ctl.record_divergence(-0.9)  # sign does not matter
    assert ctl.state == ROLLED_BACK
    assert "differs" in ctl.snapshot()["reason"]


def test_guardrails_do_not_fire_after_a_promote():
    ctl = make(10, min_requests=2, max_error_rate=0.1)
    ctl.promote()
    for _ in range(5):
        ctl.record(CANDIDATE, 0.01, error=True)
    assert ctl.state == PROMOTED  # the operator's decision stands


def test_feedback_scores_each_variant_separately():
    ctl = make()
    ctl.remember("r1", STABLE, 1_000_000)
    ctl.remember("r2", CANDIDATE, 900_000)
    ctl.record(STABLE, 0.01)
    ctl.record(CANDIDATE, 0.01)
    assert ctl.feedback("r1", 1_100_000)["abs_error_pkr"] == 100_000
    assert ctl.feedback("r2", 1_000_000)["variant"] == CANDIDATE
    snap = ctl.snapshot()
    assert snap["stable"]["mae_pkr"] == 100_000 and snap["candidate_stats"]["mae_pkr"] == 100_000
    assert snap["stable"]["mape_pct"] == 9.09 and snap["candidate_stats"]["mape_pct"] == 10.0


def test_feedback_is_single_use_and_validated():
    ctl = make()
    ctl.remember("r1", STABLE, 500_000)
    with pytest.raises(ValueError):
        ctl.feedback("r1", 0)
    ctl.feedback("r1", 500_000)
    with pytest.raises(KeyError):
        ctl.feedback("r1", 500_000)
    with pytest.raises(KeyError):
        ctl.feedback("never-seen", 500_000)


def test_pending_predictions_are_bounded():
    ctl = make()
    for i in range(2500):
        ctl.remember(f"r{i}", STABLE, 1.0)
    with pytest.raises(KeyError):
        ctl.feedback("r0", 1.0)  # oldest entries were dropped
    assert ctl.feedback("r2499", 1.0)["variant"] == STABLE


def test_snapshot_reports_observed_share_and_resets():
    ctl = make()
    for _ in range(9):
        ctl.record(STABLE, 0.01)
    ctl.record(CANDIDATE, 0.02)
    ctl.record_fallback()
    snap = ctl.snapshot()
    assert snap["observed_candidate_share_pct"] == 10.0 and snap["fallbacks"] == 1
    assert snap["stable"]["requests"] == 9 and snap["candidate_stats"]["requests"] == 1
    ctl.reset_stats()
    snap = ctl.snapshot()
    assert snap["stable"]["requests"] == 0 and snap["observed_candidate_share_pct"] == 0.0
    assert snap["state"] == CANARY  # reset clears counters, not the release state
