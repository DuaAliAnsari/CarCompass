"""Send demo traffic to a CarCompass service and show how the canary split behaved.

Usage:
    python scripts/canary_traffic.py                              # 100 calls to localhost:8000
    python scripts/canary_traffic.py https://carcompass-51ei.onrender.com --n 200
    python scripts/canary_traffic.py http://localhost:8080 --n 300   # nginx image canary

Every call uses a new X-Client-Id, so the split follows the configured weight. Prints
how many calls each variant answered (from the X-Canary-Variant header, or X-Served-By
when an nginx front door is in use), then the service's /canary/status numbers.
Standard library only. Exits 1 if any call fails.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
import uuid
from collections import Counter

CARS = [
    {"make": "Toyota", "model": "Corolla", "year": 2016, "mileage": 75000},
    {"make": "Suzuki", "model": "Mehran", "year": 2005, "mileage": 150000},
    {"make": "Honda", "model": "Civic", "year": 2018, "mileage": 40000},
    {"make": "Toyota", "model": "Land Cruiser", "year": 2012, "mileage": 90000},
    {"make": "Suzuki", "model": "Alto", "year": 2020, "mileage": 25000},
]


def post(base: str, path: str, body: dict, headers: dict):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return dict(resp.headers), json.loads(resp.read().decode())


def get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=60) as resp:
        return json.loads(resp.read().decode())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("url", nargs="?", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=100, help="number of /predict calls")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    served, failures = Counter(), 0
    for i in range(args.n):
        car = random.choice(CARS) | {"mileage": random.randint(10_000, 200_000)}
        try:
            headers, body = post(base, "/predict", car, {"X-Client-Id": uuid.uuid4().hex})
        except (urllib.error.URLError, ValueError) as exc:
            failures += 1
            print(f"call {i + 1} failed: {exc}")
            continue
        lower = {k.lower(): v for k, v in headers.items()}
        served[lower.get("x-served-by") or lower.get("x-canary-variant")
               or body.get("variant", "unknown")] += 1

    ok = args.n - failures
    print(f"\n{ok}/{args.n} calls succeeded against {base}")
    for name, count in sorted(served.items()):
        print(f"  {name:<12} {count:>5}  ({100 * count / max(ok, 1):.1f}%)")

    try:
        snap = get(base, "/canary/status")
    except (urllib.error.URLError, ValueError):
        print("\n/canary/status not available on this target (nginx front door?)")
        return 1 if failures else 0
    print(f"\ncanary state: {snap['state']} ({snap['reason']})")
    print(f"weight: {snap['weight_pct']}%   observed candidate share: "
          f"{snap['observed_candidate_share_pct']}%")
    for label, key in (("stable", "stable"), ("candidate", "candidate_stats")):
        v = snap[key]
        print(f"  {label:<10} requests={v['requests']:<5} errors={v['errors']:<3} "
              f"avg={v['avg_latency_ms']} ms  p95={v['p95_latency_ms']} ms")
    if snap["mean_divergence_pct"] is not None:
        print(f"  mean gap candidate vs stable: {snap['mean_divergence_pct']}% "
              f"over {snap['shadow_checks']} shadow checks")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
