"""FastAPI service: /health, /metrics, /models, /options, /predict, /explain, /canary.

Each request is answered by the price model the router picks for the car's year
(see src/model_router.py and models/manifest.json). A small share of routed requests
goes to a candidate model instead (canary release, see src/canary.py and /canary).
The site in src/static/ is served at /, /guide, /experiments, /wsp, /milestones,
/system, /pipeline, /demo and /canary.
API docs are at /docs. /stats aliases /metrics (JSON for API clients; HTML dashboard in browsers).

Run:  uvicorn src.app:app --reload
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.canary import CANDIDATE, STABLE, CanaryController
from src.model_router import ModelRouter
from src.model_utils import CATEGORICAL, max_year, predict_price
from src.wsp_serve import WspExperiment

STATIC_DIR = Path(__file__).parent / "static"

logger = logging.getLogger("carcompass")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))  # message is already JSON
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

APP_VERSION = os.getenv("APP_VERSION", "dev")  # set to the image tag when deploying
DEFAULT_MODEL_DIR = os.getenv("MODEL_DIR", "models")


class PredictRequest(BaseModel):
    make: str = Field(min_length=1, examples=["Toyota"])
    model: str = Field(min_length=1, examples=["Corolla"])
    year: int = Field(ge=1980, le=max_year(), examples=[2016])
    mileage: int = Field(ge=0, le=1_000_000, examples=[75000])
    engine_cc: Optional[int] = Field(default=None, ge=50, le=8000)
    transmission: Optional[str] = None
    fuel: Optional[str] = None
    city: Optional[str] = None
    assembly: Optional[str] = Field(default=None, examples=["Local"],
                                    description="Local or Imported")
    predictor: Literal["routed", "wsp"] = Field(
        default="routed",
        description="routed = production LightGBM router; wsp = WSP beat experiment",
    )


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64,
                            description="request_id returned by /predict or /explain")
    actual_price_pkr: float = Field(gt=0, le=10_000_000_000,
                                    description="the price the car really sold or was listed for")


class WeightRequest(BaseModel):
    weight: float = Field(ge=0, le=100, description="share of routed traffic for the candidate, %")


def default_version(router) -> str | None:
    if router is None:
        return None
    return router.models[router.default_name].meta["version"]


def known_values(router) -> dict:
    """Categories the default model's one-hot encoder learned, plus models per make."""
    art = router.models[router.default_name]
    encoder = (art.pipeline.named_steps["pre"].named_transformers_["cat"]
               .named_steps["onehot"])
    columns = art.pipeline.named_steps["pre"].transformers_[1][2]
    values = {
        col: sorted(str(v) for v in cats if str(v) != "unknown")
        for col, cats in zip(columns, encoder.categories_)
        if col in CATEGORICAL
    }
    by_make: dict = {}
    for key in art.meta["defaults"]["by_model"]:
        make, model = key.split("|", 1)
        by_make.setdefault(make, []).append(model)
    values["models_by_make"] = {m: sorted(v) for m, v in sorted(by_make.items())}
    return values


def create_app(model_dir: str | None = None, candidate=None) -> FastAPI:
    """``candidate`` is an optional callable(payload, defaults) -> result for the canary.
    By default the candidate is the WSP blend loaded from the model directory."""
    app = FastAPI(title="CarCompass", version=APP_VERSION,
                  description="Used-car price estimation for Pakistan.")
    app.state.stats = {"requests": 0, "errors": 0, "total_latency": 0.0}
    app.state.router = None
    app.state.wsp = None
    model_root = model_dir or DEFAULT_MODEL_DIR
    try:
        app.state.router = ModelRouter.load(model_root)
    except FileNotFoundError:
        pass  # the service still starts; /predict answers 503 until a model exists
    app.state.wsp = WspExperiment.load(model_root)
    app.state.candidate = candidate or (app.state.wsp.predict if app.state.wsp else None)
    app.state.canary = CanaryController.from_env(
        available=app.state.candidate is not None and app.state.router is not None,
        candidate_name="wsp_experiment" if candidate is None
        else getattr(candidate, "__name__", "candidate"),
    )

    @app.middleware("http")
    async def track_requests(request: Request, call_next):
        stats = request.app.state.stats
        start = time.perf_counter()
        status = 500
        path = request.url.path
        # Keep /metrics and /stats identical snapshots; health is for probes.
        count_traffic = path not in ("/metrics", "/stats", "/health", "/canary/status")
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            if count_traffic:
                stats["errors"] += 1
            raise
        finally:
            elapsed = time.perf_counter() - start
            if count_traffic:
                stats["requests"] += 1
                stats["total_latency"] += elapsed
            router = request.app.state.router
            logger.info(json.dumps({
                "event": "request",
                "method": request.method,
                "path": path,
                "status": status,
                "latency_ms": round(1000 * elapsed, 2),
                "app_version": APP_VERSION,
                "model_version": default_version(router),
                "variant": getattr(request.state, "variant", None),
            }))
        if count_traffic and response.status_code >= 500:
            stats["errors"] += 1
        return response

    def get_router() -> ModelRouter:
        if app.state.router is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Run `make train`.")
        return app.state.router

    def stable_estimate(payload: dict, year: int):
        name, art = get_router().choose(year)
        result = predict_price(art, payload)
        result["selected_model"] = name
        return result, art

    def candidate_estimate(payload: dict):
        router = get_router()
        defaults = router.models[router.default_name].meta["defaults"]
        return app.state.candidate(payload, defaults)

    def estimate(req: PredictRequest, request: Request, response: Response):
        payload = req.model_dump()
        predictor = payload.pop("predictor", "routed")
        if predictor == "wsp":  # explicit lab request: bypasses the canary split
            wsp = app.state.wsp
            if wsp is None:
                raise HTTPException(
                    status_code=503,
                    detail="WSP experiment model not loaded. Run `make train-wsp`.",
                )
            defaults = get_router().models[get_router().default_name].meta["defaults"]
            result = wsp.predict(payload, defaults)
            return result, None

        router = get_router()  # 503 when no model is loaded
        canary = app.state.canary
        client_key = request.headers.get("x-client-id") or uuid.uuid4().hex
        forced = (request.headers.get("x-canary-force") or "").strip().lower() or None
        variant = canary.route(client_key, forced)
        fell_back = False
        result = art = None

        if variant == CANDIDATE:
            started = time.perf_counter()
            try:
                result = candidate_estimate(payload)
            except Exception:
                # The user still gets an answer: stable takes over and the failure counts
                # against the candidate (and can trigger the automatic rollback).
                canary.record(CANDIDATE, time.perf_counter() - started, error=True)
                canary.record_fallback()
                fell_back, variant = True, STABLE
            else:
                canary.record(CANDIDATE, time.perf_counter() - started)
                art = router.models[router.default_name]  # for /explain's factor list
                try:  # shadow check: how far is the candidate from what stable would say
                    shadow, _ = stable_estimate(payload, req.year)
                    base = max(shadow["estimated_price_pkr"], 1)
                    canary.record_divergence(
                        (result["estimated_price_pkr"] - shadow["estimated_price_pkr"]) / base)
                except Exception:
                    pass

        if variant == STABLE:
            started = time.perf_counter()
            try:
                result, art = stable_estimate(payload, req.year)
            except Exception:
                canary.record(STABLE, time.perf_counter() - started, error=True)
                raise
            canary.record(STABLE, time.perf_counter() - started)

        request_id = uuid.uuid4().hex[:16]
        canary.remember(request_id, variant, result["estimated_price_pkr"])
        result["variant"] = variant
        result["request_id"] = request_id
        if fell_back:
            result["canary_fallback"] = True
        request.state.variant = variant
        response.headers["X-Canary-Variant"] = variant
        response.headers["X-Request-Id"] = request_id
        return result, art

    @app.api_route("/health", methods=["GET", "HEAD"])
    def health():
        router = app.state.router
        wsp = app.state.wsp
        return {
            "status": "ok",
            "model_loaded": router is not None,
            "model_version": default_version(router),
            "models_served": sorted(router.models) if router else [],
            "wsp_loaded": wsp is not None,
            "wsp": wsp.describe() if wsp else None,
            "canary": app.state.canary.summary(),
            "app_version": APP_VERSION,
        }

    def page(name: str) -> FileResponse:
        return FileResponse(STATIC_DIR / name)

    def prefers_html(request: Request) -> bool:
        accept = request.headers.get("accept", "")
        html_i = accept.find("text/html")
        if html_i < 0:
            return False
        json_i = accept.find("application/json")
        return json_i < 0 or html_i < json_i

    def metrics_payload():
        stats = app.state.stats
        count = stats["requests"]
        return {
            "request_count": count,
            "error_count": stats["errors"],
            "avg_latency_ms": round(1000 * stats["total_latency"] / count, 2) if count else 0.0,
            "app_version": APP_VERSION,
            "model_version": default_version(app.state.router),
            "canary": app.state.canary.snapshot(),
        }

    @app.get("/metrics")
    @app.get("/stats")
    def metrics(request: Request):
        """Counters for monitoring. Browsers get a dashboard; API clients get JSON."""
        if prefers_html(request):
            return page("monitor.html")
        return metrics_payload()

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def home():
        return page("index.html")

    # ---- canary API (register before the /canary HTML page) -------------------------
    def require_admin(x_admin_token: Optional[str] = Header(default=None)):
        """Changing the release needs the CANARY_ADMIN_TOKEN secret (header X-Admin-Token)."""
        token = os.getenv("CANARY_ADMIN_TOKEN", "")
        if not token:
            raise HTTPException(status_code=403,
                                detail="Canary admin is off: set CANARY_ADMIN_TOKEN on the host.")
        if not x_admin_token or not secrets.compare_digest(x_admin_token, token):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token.")

    def canary_change(action, *args):
        try:
            action(*args)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return app.state.canary.snapshot()

    @app.get("/canary/status")
    def canary_status():
        """State, traffic split and per-variant request, error, latency and accuracy numbers."""
        return app.state.canary.snapshot()

    @app.post("/canary/feedback")
    def canary_feedback(body: FeedbackRequest):
        """Report the real price for an earlier prediction so each variant's error is scored."""
        try:
            return app.state.canary.feedback(body.request_id, body.actual_price_pkr)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail="Unknown or already used request_id (the last 2000 predictions are kept).")

    @app.post("/canary/weight", dependencies=[Depends(require_admin)])
    def canary_weight(body: WeightRequest):
        return canary_change(app.state.canary.set_weight, body.weight)

    @app.post("/canary/promote", dependencies=[Depends(require_admin)])
    def canary_promote():
        return canary_change(app.state.canary.promote)

    @app.post("/canary/rollback", dependencies=[Depends(require_admin)])
    def canary_rollback():
        return canary_change(app.state.canary.rollback)

    @app.post("/canary/reset", dependencies=[Depends(require_admin)])
    def canary_reset():
        return canary_change(app.state.canary.reset_stats)

    @app.get("/guide", include_in_schema=False)
    def guide_page():
        return page("guide.html")

    @app.get("/guide/milestones", include_in_schema=False)
    def guide_milestones():
        return page("milestones.html")

    @app.get("/guide/pipeline", include_in_schema=False)
    def guide_pipeline():
        return page("pipeline.html")

    @app.get("/guide/wsp", include_in_schema=False)
    def guide_wsp():
        return page("wsp.html")

    @app.get("/guide/checks", include_in_schema=False)
    def guide_checks():
        return page("demo.html")

    @app.get("/guide/monitor", include_in_schema=False)
    def guide_monitor():
        return page("monitor.html")

    @app.get("/experiments", include_in_schema=False)
    def experiments_page():
        return page("experiments.html")

    @app.get("/wsp", include_in_schema=False)
    def wsp_page():
        return page("wsp.html")

    @app.get("/milestones", include_in_schema=False)
    def milestones_page():
        return page("milestones.html")

    @app.get("/system", include_in_schema=False)
    def system_page():
        return page("system.html")

    @app.get("/pipeline", include_in_schema=False)
    def pipeline_page():
        return page("pipeline.html")

    @app.get("/demo", include_in_schema=False)
    def demo_page():
        return page("demo.html")

    @app.get("/canary", include_in_schema=False)
    def canary_page():
        return page("canary.html")

    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.get("/models")
    def models():
        body = get_router().describe()
        body["wsp_experiment"] = app.state.wsp.describe() if app.state.wsp else None
        return body

    @app.get("/options")
    def options():
        """Values the default model was trained on, for form dropdowns."""
        return known_values(get_router())

    @app.post("/predict")
    def predict(req: PredictRequest, request: Request, response: Response):
        return estimate(req, request, response)[0]

    @app.post("/explain")
    def explain(req: PredictRequest, request: Request, response: Response):
        result, art = estimate(req, request, response)
        if art is None:
            exp = result.get("experiment") or {}
            result["top_factors"] = []
            result["note"] = (
                "WSP experiment predictor "
                f"({exp.get('program', 'wsp')}: {exp.get('note', 'blend')}). "
                "Factors are not attributed the same way as the LightGBM champion."
            )
            return result
        result["top_factors"] = art.meta["importances"][:5]
        if result.get("variant") == CANDIDATE:
            result["note"] = (
                "Canary candidate: factors are the LightGBM part's overall feature "
                "importance, not per-car. The candidate also blends a neural network."
            )
        else:
            result["note"] = "Factors are the model's overall feature importance, not per-car."
        return result

    return app


app = create_app()
