"""Canary release controller: send a small share of traffic to a candidate model.

The service keeps two predictors side by side:

* ``stable``    - the production router (LightGBM default + 2010+ specialist)
* ``candidate`` - the model being tried out (the WSP blend, see src/wsp_serve.py)

A request is assigned to a variant by hashing a key (the ``X-Client-Id`` header, or a
random id) into a bucket from 0 to 99.99. Buckets below the canary weight go to the
candidate, so the same client always lands on the same variant and a weight of 10
means roughly 10% of clients. The controller records latency, errors, optional
ground-truth feedback and the disagreement between the two models for each variant,
and it rolls the canary back by itself when a guardrail is broken.

Lifecycle (``state``):

    canary ──promote──► promoted        candidate answers 100% of routed requests
       │  ▲
       │  └──set_weight── (from promoted or rolled_back, starts a new canary)
       └──rollback / guardrail──► rolled_back     stable answers 100%

``disabled`` means no candidate is loaded (or CANARY_ENABLED=0): stable answers all.

This module has no web or model imports on purpose. src/app.py wires it to FastAPI.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass

STABLE = "stable"
CANDIDATE = "candidate"
VARIANTS = (STABLE, CANDIDATE)

CANARY = "canary"
PROMOTED = "promoted"
ROLLED_BACK = "rolled_back"
DISABLED = "disabled"

DEFAULT_WEIGHT = 10.0
LATENCY_WINDOW = 500  # recent latencies kept per variant for the p95
FEEDBACK_MEMORY = 2000  # recent request ids that can still receive feedback
EVENT_MEMORY = 50


@dataclass(frozen=True)
class Guardrails:
    """Limits that roll the canary back automatically.

    Nothing is judged before ``min_requests`` candidate requests have been seen, so a
    single early failure cannot cancel the release.
    """

    min_requests: int = 20
    max_error_rate: float = 0.05  # candidate errors / candidate requests
    max_latency_factor: float = 3.0  # candidate avg may be this many times stable avg ...
    latency_slack_ms: float = 100.0  # ... plus this many ms
    max_divergence: float = 0.35  # mean |candidate - stable| / stable on shadow checks


class VariantStats:
    """Counters for one variant. Always used under the controller's lock."""

    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.total_latency = 0.0
        self.latencies: deque = deque(maxlen=LATENCY_WINDOW)
        self.feedback_n = 0
        self.abs_error_sum = 0.0
        self.abs_pct_sum = 0.0

    def avg_latency_ms(self) -> float:
        return 1000 * self.total_latency / self.requests if self.requests else 0.0

    def p95_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        return 1000 * ordered[int(0.95 * (len(ordered) - 1))]

    def snapshot(self) -> dict:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "error_rate": round(self.errors / self.requests, 4) if self.requests else 0.0,
            "avg_latency_ms": round(self.avg_latency_ms(), 2),
            "p95_latency_ms": round(self.p95_latency_ms(), 2),
            "feedback_n": self.feedback_n,
            "mae_pkr": round(self.abs_error_sum / self.feedback_n) if self.feedback_n else None,
            "mape_pct": (round(100 * self.abs_pct_sum / self.feedback_n, 2)
                         if self.feedback_n else None),
        }


def bucket(key: str) -> float:
    """Map a key to a stable number in [0, 100) with two decimals."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10000 / 100.0


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


class CanaryController:
    def __init__(self, available: bool, weight: float = DEFAULT_WEIGHT,
                 candidate_name: str = "candidate", enabled: bool = True,
                 guardrails: Guardrails | None = None, clock=time.time) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        self.available = bool(available)
        self.candidate_name = candidate_name
        self.guardrails = guardrails or Guardrails()
        self.weight = self._check_weight(weight)
        self.state = CANARY if (self.available and enabled) else DISABLED
        self.reason = ("no candidate model is loaded" if not self.available
                       else "CANARY_ENABLED is off" if not enabled else "canary started")
        self.stats = {v: VariantStats() for v in VARIANTS}
        self.fallbacks = 0
        self.divergence_n = 0
        self.divergence_sum = 0.0
        self.started_at = self._clock()
        self.events: deque = deque(maxlen=EVENT_MEMORY)
        self._pending: OrderedDict = OrderedDict()  # request_id -> (variant, predicted)
        self._log("start", f"state={self.state} weight={self.weight}")

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_env(cls, available: bool, candidate_name: str = "candidate") -> CanaryController:
        """CANARY_ENABLED (default on), CANARY_WEIGHT (default 10) and the guardrail
        variables CANARY_MIN_REQUESTS, CANARY_MAX_ERROR_RATE, CANARY_MAX_LATENCY_FACTOR,
        CANARY_LATENCY_SLACK_MS, CANARY_MAX_DIVERGENCE."""
        flag = os.getenv("CANARY_ENABLED", "1").strip().lower()
        enabled = flag not in ("0", "false", "off", "no")
        base = Guardrails()
        rails = Guardrails(
            min_requests=int(_env_float("CANARY_MIN_REQUESTS", base.min_requests)),
            max_error_rate=_env_float("CANARY_MAX_ERROR_RATE", base.max_error_rate),
            max_latency_factor=_env_float("CANARY_MAX_LATENCY_FACTOR", base.max_latency_factor),
            latency_slack_ms=_env_float("CANARY_LATENCY_SLACK_MS", base.latency_slack_ms),
            max_divergence=_env_float("CANARY_MAX_DIVERGENCE", base.max_divergence),
        )
        weight = _env_float("CANARY_WEIGHT", DEFAULT_WEIGHT)
        weight = min(max(weight, 0.0), 100.0)
        return cls(available, weight, candidate_name, enabled, rails)

    @staticmethod
    def _check_weight(weight) -> float:
        try:
            value = float(weight)
        except (TypeError, ValueError):
            raise ValueError("weight must be a number between 0 and 100") from None
        if not 0.0 <= value <= 100.0:
            raise ValueError("weight must be a number between 0 and 100")
        return value

    def _log(self, event: str, detail: str) -> None:
        self.events.append({"time": round(self._clock(), 1), "event": event, "detail": detail})

    # ---------------------------------------------------------------- routing
    def route(self, key: str, forced: str | None = None) -> str:
        """Pick the variant for one request. ``forced`` is for demos and debugging."""
        with self._lock:
            if not self.available or self.state == DISABLED:
                return STABLE
            if forced in VARIANTS:
                return forced
            if self.state == PROMOTED:
                return CANDIDATE
            if self.state == CANARY and bucket(key) < self.weight:
                return CANDIDATE
            return STABLE

    # ---------------------------------------------------------------- metrics
    def record(self, variant: str, latency_s: float, error: bool = False) -> None:
        with self._lock:
            stats = self.stats[variant]
            stats.requests += 1
            stats.total_latency += latency_s
            stats.latencies.append(latency_s)
            if error:
                stats.errors += 1
            if variant == CANDIDATE:
                self._evaluate()

    def record_fallback(self) -> None:
        """The candidate failed and stable answered the user instead."""
        with self._lock:
            self.fallbacks += 1

    def record_divergence(self, relative_gap: float) -> None:
        """|candidate - stable| / stable for one request that both models priced."""
        with self._lock:
            self.divergence_n += 1
            self.divergence_sum += abs(relative_gap)
            self._evaluate()

    def remember(self, request_id: str, variant: str, predicted_price: float) -> None:
        """Keep a recent prediction so feedback with the true price can score it."""
        with self._lock:
            self._pending[request_id] = (variant, float(predicted_price))
            while len(self._pending) > FEEDBACK_MEMORY:
                self._pending.popitem(last=False)

    def feedback(self, request_id: str, actual_price: float) -> dict:
        """Score a remembered prediction against the real price. One use per id.

        Raises KeyError for an unknown or already used id, ValueError for a bad price.
        """
        if not actual_price or actual_price <= 0:
            raise ValueError("actual price must be positive")
        with self._lock:
            variant, predicted = self._pending.pop(request_id)
            abs_err = abs(predicted - actual_price)
            stats = self.stats[variant]
            stats.feedback_n += 1
            stats.abs_error_sum += abs_err
            stats.abs_pct_sum += abs_err / actual_price
            return {"variant": variant, "predicted_price_pkr": round(predicted),
                    "actual_price_pkr": round(actual_price), "abs_error_pkr": round(abs_err)}

    # ------------------------------------------------------------- guardrails
    def _evaluate(self) -> None:
        """Roll back when a guardrail is broken. Caller holds the lock."""
        if self.state != CANARY:
            return
        rails = self.guardrails
        cand, stable = self.stats[CANDIDATE], self.stats[STABLE]
        if cand.requests >= rails.min_requests:
            rate = cand.errors / cand.requests
            if rate > rails.max_error_rate:
                return self._rollback(
                    f"guardrail: candidate error rate {rate:.1%} > {rails.max_error_rate:.1%}")
            if stable.requests >= rails.min_requests:
                limit = stable.avg_latency_ms() * rails.max_latency_factor + rails.latency_slack_ms
                if cand.avg_latency_ms() > limit:
                    return self._rollback(
                        f"guardrail: candidate latency {cand.avg_latency_ms():.0f} ms "
                        f"> limit {limit:.0f} ms")
        if self.divergence_n >= rails.min_requests:
            gap = self.divergence_sum / self.divergence_n
            if gap > rails.max_divergence:
                return self._rollback(
                    f"guardrail: candidate differs from stable by {gap:.1%} "
                    f"> {rails.max_divergence:.1%}")

    def _rollback(self, reason: str, automatic: bool = True) -> None:
        self.state = ROLLED_BACK
        self.reason = reason
        self._log("auto_rollback" if automatic else "rollback", reason)

    # ----------------------------------------------------------- operator API
    def set_weight(self, weight) -> None:
        """Set the candidate share. Starts a new canary if the last one ended."""
        with self._lock:
            value = self._check_weight(weight)
            if not self.available or self.state == DISABLED:
                raise RuntimeError("no candidate model is loaded")
            self.weight = value
            self.state = CANARY
            self.reason = f"canary weight set to {value:g}%"
            self._log("weight", self.reason)

    def promote(self) -> None:
        with self._lock:
            if not self.available or self.state == DISABLED:
                raise RuntimeError("no candidate model is loaded")
            self.state = PROMOTED
            self.reason = "promoted by operator: candidate answers all routed requests"
            self._log("promote", self.reason)

    def rollback(self, reason: str = "rolled back by operator") -> None:
        with self._lock:
            if not self.available or self.state == DISABLED:
                raise RuntimeError("no candidate model is loaded")
            self._rollback(reason, automatic=False)

    def reset_stats(self) -> None:
        """Forget the counters (not the state or weight). Use between demo runs."""
        with self._lock:
            self.stats = {v: VariantStats() for v in VARIANTS}
            self.fallbacks = 0
            self.divergence_n = 0
            self.divergence_sum = 0.0
            self._pending.clear()
            self._log("reset", "counters cleared")

    # ---------------------------------------------------------------- reports
    def effective_weight(self) -> float:
        if self.state == PROMOTED:
            return 100.0
        return self.weight if self.state == CANARY else 0.0

    def summary(self) -> dict:
        """Small block for /health."""
        with self._lock:
            return {"state": self.state, "weight_pct": self.effective_weight(),
                    "candidate": self.candidate_name}

    def snapshot(self) -> dict:
        """Everything for GET /canary/status and the /stats dashboard."""
        with self._lock:
            cand, stable = self.stats[CANDIDATE], self.stats[STABLE]
            total = cand.requests + stable.requests
            gap = self.divergence_sum / self.divergence_n if self.divergence_n else None
            return {
                "state": self.state,
                "reason": self.reason,
                "candidate": self.candidate_name,
                "candidate_available": self.available,
                "weight_pct": self.effective_weight(),
                "configured_weight_pct": self.weight,
                "observed_candidate_share_pct": round(100 * cand.requests / total, 2)
                if total else 0.0,
                "stable": stable.snapshot(),
                "candidate_stats": cand.snapshot(),
                "fallbacks": self.fallbacks,
                "shadow_checks": self.divergence_n,
                "mean_divergence_pct": round(100 * gap, 2) if gap is not None else None,
                "guardrails": asdict(self.guardrails),
                "uptime_s": round(self._clock() - self.started_at),
                "events": list(self.events)[-10:],
            }
