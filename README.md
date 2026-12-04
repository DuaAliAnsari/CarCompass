# CarCompass: Used-Car Price Estimation for Pakistan

CarCompass takes a car's make, model, year and mileage and returns an estimated
price in PKR with a range and the top factors behind it, served through a FastAPI
service that is tracked in MLflow, containerised with Docker, tested in CI and deployed to the cloud.

> Estimates reflect historical asking prices. They are a guide, not a valuation.

## Architecture

```
 Dataset A (CSV) ─┐     src/prepare_multi.py           src/train_families.py              src/app.py
                  ├──►  map, validate, dedup A∪B  ──►  5 families × 12 runs (MLflow)  ──►  FastAPI + router
 Dataset B (JSON)─┘     one fit/val/cal/test split     champion per family (val MAE)       /predict /explain
                        data/processed_multi/          models/manifest.json + *.joblib     /models /health /metrics
                                                                    │
                                                          Docker image ──► Render / Railway
```

The router sends each request to the model that won on validation rows for that car's
year: the 2010+ specialist for cars from 2010 on, the global A+B model for the rest.

## Quick start

Requires Python 3.11. The complete M1 training workflow uses both real datasets and
requires a Kaggle API token (or the two raw files downloaded manually).

```bash
git clone https://github.com/DuaAliAnsari/CarCompass.git && cd CarCompass
make setup
python scripts/download_data.py   # downloads Dataset A and Dataset B into data/raw/
make train-multi                  # prepares the shared data and trains all five families
make run                          # API at http://localhost:8000 (docs at /docs)
```

Try it:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"make":"Toyota","model":"Corolla","year":2016,"mileage":75000}'
```

View the experiments in MLflow with `make mlflow-ui`, then open
http://localhost:5000. The multi-family training run is computationally intensive
(approximately 1–2 hours on the project setup); the large random forests also require
substantial memory. If training is interrupted, resume with
`python -m src.train_families --resume`.

### Quick pipeline check with the included sample

`make train` prepares the small **synthetic** CSV in `data/sample/` and runs the original
single-dataset training script. This is useful for checking the basic preparation and
training workflow, but it is **not** the full M1 experiment and its results must not be
reported as results on the real A+B data.

### Dataset A-only benchmark

The original single-source experiment can still be reproduced separately:

```bash
python scripts/download_data.py   # or place Dataset A at data/raw/pakistan_used_cars.csv
make train-real                   # prepares Dataset A and trains the single-source runs
make mlflow-ui
```

This is retained as a Dataset A benchmark for comparison with the complete A+B system;
it is not a separate milestone or the full project pipeline.

## Dataset and task

- **Task:** regression—estimate a used car's asking price in PKR, with models trained
  on log-price and predictions converted back to PKR.
- **Data used by the complete M1 system:** Dataset A and Dataset B, cleaned, mapped to
  a common schema, and deduplicated across sources before model training.
- **Evaluation:** MAE in PKR is the primary metric. MdAPE and coverage of the calibrated
  10th–90th percentile prediction range are also reported.
- **M1 split:** one group-aware split shared by all model families: fit 64%, validation
  8%, calibration 8%, and held-out test 20% (seed 42). Validation selects champions
  and routing; the test partition is reserved for final evaluation.
- **Included sample:** `data/sample/sample_listings.csv` is synthetic and is provided
  for a lightweight pipeline check and tests. It is not used for the reported real-data
  A+B results.
- **Raw data:** both real datasets are downloaded and are not committed to this repo.
  Dataset A's mapping is in `configs/schema.yaml`; Dataset B's mapping is in
  `configs/schema_b.yaml`.

## Complete M1 modelling pipeline: five price families

A *family* says
which rows a model is trained on (`configs/model_families.yaml`); every family runs all
12 experiments in `configs/train.yaml`.

| Family | Trained on | Role |
|---|---|---|
| `price_global_ab` | Dataset A + Dataset B (B rows weighted 0.3) | default candidate |
| `price_dataset_a` | Dataset A only | default candidate / benchmark |
| `price_dataset_b` | Dataset B only | default candidate / benchmark |
| `price_new_cars_2010plus` | A + B, cars from 2010 on | specialist |
| `price_old_cars_pre2010` | A + B, cars before 2010 | specialist |

### Shared dataset (`src/prepare_multi.py`)

1. Both files are mapped to one schema (`configs/schema.yaml`, `configs/schema_b.yaml`)
   and cleaned with the rules below. Dataset B's `RegisteredIn` has the same meaning as
   Dataset A's `Province`.
2. Duplicates are removed inside each source and then **across sources**: 8,558 B
   listings match an A listing on make, model, year, mileage and city, so only the A
   copy is kept (see the known limitation below).
3. One group-aware split (seed 42) for all families: **fit** 64% (training),
   **val** 8% (choosing champions and routing), **cal** 8% (price range),
   **test** 20% (final scores only). A listing group is always on one side.
4. Dataset B was scraped in August 2021, so its prices are scaled to Dataset A's level
   (factor 1.42, measured on fit rows only).

Result: 97,786 listings (A 58,553, B 39,233). Details: `reports/data_quality_multi.md`.

**Known limitation: the cross-source match is loose.** The key (make, model, year,
mileage, city) also matches different cars. Among the 8,558 matches only 78.5% have
the same transmission and 71.1% the same engine size, and 62% have a round mileage
such as 100,000 km. With a stricter key (same transmission, fuel, assembly and engine
within 50 cc) 5,489 rows still match. So some removed B rows were probably distinct
cars. The error is on the safe side: no test car can leak into training, so the test
scores below stay valid; the cost is less Dataset B training data. Planned for
Milestone 2: keep the B rows, give matching A and B rows the same `listing_group` (so
they stay on one side of the split), drop only strict-key duplicates, and compare MAE.

### How champions and routing are chosen

- **Champion of a family:** lowest **validation** MAE among models of at most 100 MB
  (`max_model_mb`). Test rows are never used to choose. The large random forests
  (`rf_300_depth20`, 350-760 MB each) are trained and logged but cannot be served on a
  small hosting plan; LightGBM is within 3% of them at about 12 MB.
- **Default model:** the candidate with the lowest validation MAE on all validation
  rows (A and B).
- **Specialist:** switched on only if it beats the default by at least 1% on the
  validation rows of its own years (`configs/routing.yaml`).
- Every champion is registered in the MLflow Model Registry
  (`carcompass-price-global-ab`, ...) with alias `champion`; the served models also get
  alias `production`.

### Results

All runs of `price_global_ab` (validation MAE in PKR, 7,865 validation rows):

| Run | Val MAE | Val MdAPE | Model size |
|---|---|---|---|
| baseline_median | 2,304,820 | 48.7% | — |
| baseline_mean | 2,300,997 | 48.2% | — |
| baseline_q40 | 2,316,177 | 49.8% | — |
| ridge_alpha_01 | 1,145,734 | 22.0% | — |
| ridge_alpha_1 | 1,145,734 | 22.0% | — |
| ridge_alpha_10 | 1,145,733 | 22.0% | — |
| rf_100_depth12 | 399,073 | 7.4% | — |
| rf_200_depth16 | 340,613 | 6.4% | — |
| rf_300_depth20 | 324,644 | 6.2% | 763 MB (over the limit) |
| lgbm_300 | 381,185 | 7.1% | — |
| lgbm_600_lr03 | 352,052 | 6.5% | — |
| **lgbm_900_lr02 (champion)** | **333,743** | **6.3%** | **12.6 MB** |

Family champions, each scored on its own test rows:

| Family | Champion | Val MAE | Test MAE | Test MdAPE | Range coverage |
|---|---|---|---|---|---|
| `price_global_ab` | `lgbm_900_lr02` | 333,743 | 370,313 | 6.5% | 80% |
| `price_dataset_a` | `lgbm_900_lr02` | 347,817 | 387,479 | 6.1% | 80% |
| `price_dataset_b` | `lgbm_900_lr02` | 292,036 | 319,170 | 5.8% | 80% |
| `price_new_cars_2010plus` | `lgbm_900_lr02` | 376,902 | 413,633 | 5.1% | 80% |
| `price_old_cars_pre2010` | `lgbm_600_lr03` | 240,116 | 263,931 | 9.9% | 80% |

**Fair comparison: every model on the same 19,525 test rows** (MAE in PKR):

| Model | All test | A rows | B rows | Pre-2010 | 2010+ |
|---|---|---|---|---|---|
| `price_global_ab` | 370,313 | 389,722 | 342,167 | 257,490 | 428,281 |
| `price_dataset_a` | 413,223 | 387,479 | 450,554 | 271,935 | 485,816 |
| `price_dataset_b` | 636,365 | 855,102 | 319,170 | 274,047 | 822,524 |
| `price_new_cars_2010plus` | | | | | 413,633 |
| `price_old_cars_pre2010` | | | | 263,931 | |
| **served system** (global + 2010+ specialist) | **360,636** | **376,881** | **337,079** | 257,490 | 413,633 |

What this shows:

- **Adding Dataset B helps.** On all test rows the A+B model (370,313) beats the A-only
  model (413,223) by about 10%, and it is almost as good as the A-only model on A's own
  rows (389,722 vs 387,479). The B-only model does not carry over to A's listings
  (855,102 on A rows).
- **Routing (validation rows):** `price_global_ab` is the default (val MAE 333,743 vs
  379,527 for A only and 560,441 for B only). The **2010+ specialist is switched on**
  (+1.4% better than the default on 2010+ validation cars). The **pre-2010 specialist
  is not** (1.2% worse than the default on pre-2010 cars), so older cars go to the
  global model. On the Dataset A-only benchmark neither era model helped; with the
  additional Dataset B rows the 2010+ specialist now does.
- The served system's test MAE is **360,636 PKR**, 2.6% better than the global model alone.
- **Assembly** (Local / Imported) is a new input from both datasets. It helps a little:
  val MAE 333,743 with it, 334,935 without.

Full report: `reports/model_comparison.md`. Served models: `models/manifest.json`.

## Data preparation scripts

The complete M1 A+B workflow is implemented in `src/prepare_multi.py`. It loads
Dataset B through `src/prepare_combined.py` and maps both sources using
`configs/schema.yaml` and `configs/schema_b.yaml`, validates and cleans the records,
removes duplicates within each source and across sources, and writes one shared dataset
for all five model families. Its group-aware fit/validation/calibration/test split is
shared across families so model comparisons are fair. Dataset B's older scraped prices
are adjusted to Dataset A's price level using a factor estimated from fit rows only.

`src/prepare_data.py` holds the shared cleaning rules that `prepare_multi.py` reuses:
price/mileage/year validation, duplicate removal, optional low-mileage and
low-frequency filtering, and the Pandera schema check. Run on its own, it is also the
Dataset A-only preparation path used by the single-source benchmark and the synthetic
sample workflow.

## Dataset A-only benchmark (earlier single-source experiment)

The following section documents the original single-source experiment implemented in
`src/train.py`. It is retained to show how the Dataset A baseline compares with the
complete M1 A+B system above. **It is not a separate M1 milestone, and this table is not
the headline result for the complete project.**

`configs/train.yaml` lists the baseline, Ridge, Random Forest, and LightGBM experiments.
Each run logs parameters, metrics, data hash, and Git commit to MLflow. The script
selects its champion using validation MAE. The table below contains historical held-out
test scores from an earlier run that selected the champion using test MAE; therefore,
these historical figures should be treated as a Dataset A benchmark, not mixed with the
A+B validation or test metrics above.

Results on the held-out Dataset A test set (11,701 listings, seed 42). Coverage is the
share of true prices inside the 10th–90th percentile range.

| Run | MAE (PKR) | MdAPE | Coverage |
|---|---|---|---|
| baseline_median | 2,369,529 | 47.6% | 80% |
| baseline_mean | 2,370,318 | 48.4% | 80% |
| baseline_q40 | 2,411,599 | 48.7% | 80% |
| ridge_alpha_01 | 1,285,310 | 22.4% | 79% |
| ridge_alpha_1 | 1,285,310 | 22.4% | 79% |
| ridge_alpha_10 | 1,285,309 | 22.4% | 79% |
| rf_100_depth12 | 443,875 | 7.8% | 79% |
| rf_200_depth16 | 377,850 | 6.6% | 80% |
| rf_300_depth20 | 363,198 | 6.3% | 80% |
| lgbm_300 | 402,657 | 7.0% | 80% |
| lgbm_600_lr03 | 358,351 | 6.4% | 80% |
| **lgbm_900_lr02 (champion)** | **352,511** | **6.2%** | **80%** |

**Best run on Dataset A and why:** `lgbm_900_lr02` has the lowest MAE (PKR 352,511)
and the lowest median percentage error (6.2%). Its MAE is about 85% below the median
baseline (2.37 million) and about 73% below the best Ridge model (1.29 million). Ridge
barely changes with alpha, so the linear form is the limit, not the tuning; the tree
models capture the non-linear effect of make, model, year and mileage. This is the
Dataset A-only result; the A+B system's scores are in the five-family tables above.

**Global vs era-specific models.** Separate models for pre-2010 and 2010-onward cars were
tested. Pre-2010 MAE was 267,579 (MdAPE 10.7%) and 2010+ MAE was 396,651 (MdAPE 4.9%).
Combined, the era models reach MAE 356,432, which is slightly worse than the global model
(352,511), so **we keep the single global model**. The era split is not worth the extra
complexity: it needs two models in memory and a routing step in the API, and it brings no
accuracy gain. Older cars are harder in percentage terms (10.7% vs 4.9%), but their
absolute errors are smaller because they are cheaper.

**Price range.** The 80% range comes from residual quantiles on a held-out calibration set.
It covers 80% of test prices. LightGBM quantile models were also checked and covered 78%,
so the residual method was kept.

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | price, range, assumed fields, model version, `selected_model` (optional `predictor`: `routed` or `wsp`) |
| `POST /explain` | same plus the model's top factors |
| `GET /models` | the models being served, their years, versions and test MAE (+ WSP experiment summary) |
| `GET /health` | liveness check, models served, `wsp_loaded` |
| `GET /stats` | request count, average latency, errors, canary block (alias of `/metrics`) |
| `GET /canary/status` | canary state, traffic split, per-variant latency / errors / accuracy |
| `POST /canary/feedback` | report the real price for a `request_id` so each variant's error is scored |
| `POST /canary/weight`, `/promote`, `/rollback`, `/reset` | change the release (header `X-Admin-Token`) |
| `GET /metrics` | same data as `/stats` |
| `GET /docs` | auto-generated API docs |

The estimate form can switch to the **WSP experiment** predictor (`predictor=wsp`): a blend that beat the global LightGBM champion on the held-out test set (~361k vs ~370k MAE). Production default remains the routed LightGBM system.

`/predict` and `/explain` return `variant` (`stable` or `candidate`) and a `request_id`, plus the
headers `X-Canary-Variant` and `X-Request-Id`. The canary page is `/canary`.

The same process serves the site: `/` estimate, `/experiments` the recorded comparison, `/system` the loaded models, `/pipeline` the system design, `/demo` the Milestone 1 checks. The design notes are in `design/SYSTEM_DESIGN.md` and `design/UI.md`.

Optional inputs (`engine_cc`, `transmission`, `fuel`, `city`, `assembly`) narrow the range. If they are
missing, typical values for that make/model are used, flagged in `assumed_fields`, and the range widens.

## Tests and lint

```bash
make test    # pytest: data preparation, A+B dedup and split, router, model loading, API
make lint    # ruff
```

## Project Focus

**Focus: canary deployment of a candidate model, backed by model comparison and
experimentation (MLflow).**

**Why it suits CarCompass.** Used-car pricing has no single obvious model: the data is
noisy, two sources are merged, and newer cars behave differently from old ones. Offline
scores come from a held-out split, but real listings drift, so a new model is cheap to
test on a small share of traffic before it replaces the stable one, and cheap to undo.

**What is built.**
- Five model families with twelve runs each, logged in MLflow; champions are chosen on
  validation MAE and the test set is used only for reporting (`reports/model_comparison.md`).
- A routed system in production: LightGBM default plus a 2010+ specialist. This is the
  **stable** variant.
- A weight-space programming (WSP) blend (0.8 · LightGBM + 0.2 · WSP neural net). This is
  the **candidate** variant (`reports/wsp_comparison.md`, pages `/experiments` and `/wsp`).
- **A canary release controller** (`src/canary.py`, wired into `src/app.py`):
  - *Traffic split.* `CANARY_WEIGHT` (default 10) percent of routed requests go to the
    candidate. The variant is chosen by hashing the `X-Client-Id` header (or a random id),
    so one client always sees the same model, and raising the weight only adds clients.
  - *Per-variant monitoring.* Requests, errors, average and p95 latency for each variant at
    `GET /canary/status`, also inside `/stats`, on the `/canary` dashboard and in the JSON
    request log (`variant` field).
  - *Shadow comparison.* For each request the candidate answers, the stable model also
    prices the car, and the relative gap is tracked (`mean_divergence_pct`).
  - *Accuracy feedback.* `POST /canary/feedback` with the real price of a `request_id` scores
    the variant that answered (MAE in PKR and MAPE), so the two models can be compared on
    real listings, not only on the offline split.
  - *Safe failure.* If the candidate raises, the user still gets the stable answer
    (`canary_fallback: true`) and the failure counts against the candidate.
  - *Automatic rollback.* After at least 20 candidate requests, the canary rolls back by
    itself if the candidate error rate exceeds 5%, its average latency exceeds
    3 x stable + 100 ms, or its mean price gap to stable exceeds 35%
    (`Guardrails` in `src/canary.py`, overridable with `CANARY_*` environment variables).
  - *Promote / roll back.* `POST /canary/promote` makes the candidate answer everyone,
    `POST /canary/rollback` sends everyone back to stable, `POST /canary/weight` starts a new
    canary at another share. All need `X-Admin-Token` equal to the host's `CANARY_ADMIN_TOKEN`
    secret; without that variable the endpoints answer 403.
- **Image-level canary** (`deploy/canary/`): two image tags (stable, candidate) behind an
  nginx gateway that splits 90/10, for showing a rollout and rollback of whole releases
  (`make canary-up`).

**What the canary decides, and what it does not.** On the offline test set the WSP blend
scored 361,474 PKR MAE against 370,313 for the global LightGBM champion
(`models/wsp_best.json`). That score belongs to the offline blend that used a LightGBM
soup. The served candidate is an approximation (the global champion blended with the WSP
neural net, `served_mode: champion_x_wsp_approx` in `/models`), so it has no test score of
its own. That is the reason to canary it: latency, errors, the gap to stable and, once real
prices are reported through `/canary/feedback`, its error on live traffic are measured
before anyone promotes it. Feedback needs real prices; with a handful of reports the MAE
numbers are noisy, so promote on evidence, not on the first few.

**How it is demonstrated.**
1. Open `/canary` (or `curl $URL/canary/status`): state `canary`, weight 10%.
2. `make canary-traffic URL=$URL N=200` (or the **Send 20 calls** button): about 10% of calls
   are answered by the candidate; compare the per-variant latency and errors.
3. Report a few real prices with `/canary/feedback` and compare each variant's MAE.
4. Break the candidate on purpose (for example set `CANARY_MAX_DIVERGENCE=0.001` and
   restart): the guardrail rolls back and `/canary/status` shows the reason.
5. Promote with `POST /canary/promote`, or roll back with `POST /canary/rollback`.
   Rolling back whole image tags is in `RUNBOOK.md`.

```bash
URL=https://carcompass-51ei.onrender.com
curl -s $URL/canary/status
curl -s -X POST $URL/predict -H "Content-Type: application/json" -H "X-Client-Id: demo-1" \
  -d '{"make":"Toyota","model":"Corolla","year":2016,"mileage":75000}'   # note variant + request_id
curl -s -X POST $URL/canary/feedback -H "Content-Type: application/json" \
  -d '{"request_id":"<id from above>","actual_price_pkr":4200000}'
curl -s -X POST $URL/canary/rollback -H "X-Admin-Token: $CANARY_ADMIN_TOKEN"
```

Drift checks on incoming `year` and `mileage` remain a stretch goal.

## Docker

Single command (build and run the API on http://localhost:8000):

```bash
docker build -t carcompass . && docker run -p 8000:8000 carcompass
```

Then open `http://localhost:8000/docs` and call `/health`, `/predict` and `/stats`.
`docker ps` shows `(healthy)` in the STATUS column about 30 to 60 seconds after start.
`PORT` is optional locally (the image falls back to 8000); Render sets it itself.

The same thing through the Makefile:

```bash
make docker-build TAG=v2.0
make docker-run TAG=v2.0     # http://localhost:8000
make docker-smoke TAG=v2.0   # build, start, check /health + /predict + /explain, stop
```

The image installs `requirements-serve.txt`, copies `src/` and the served models from
`deploy/models/` (~25 MB, committed), exposes port **8000**, and runs a Docker
`HEALTHCHECK` against `/health`. After retraining, `make export-models` refreshes
`deploy/models/`. CI builds the image on every push (including `main`) and smokes it;
a `v*` tag also publishes `ghcr.io/duaaliansari/carcompass:<tag>`. Full redeploy and
rollback steps: **`RUNBOOK.md`**.

## Deployment

Target host: **Render**. The live service is built by Render from this repository's
`Dockerfile` on `main` (`render.yaml`, `RUNBOOK.md` §2 Option A), so it includes the
product site, `/stats` dashboard and WSP lab. A pinned image from GHCR
(`ghcr.io/duaaliansari/carcompass:<tag>`, built by CI on every `v*` tag) is the other
option and the way to roll back to a previous Docker image tag (`RUNBOOK.md` §2 Option B
and §5).

**Live endpoint:** https://carcompass-51ei.onrender.com

_Render free tier: the service sleeps when idle, so the first request can take about a
minute. Open `/health` once to wake it. Request counters in `/stats` start from zero after
every wake or redeploy._

Example cURL against the **deployed** service:

```bash
URL=https://carcompass-51ei.onrender.com

curl -s $URL/health
curl -s $URL/stats
curl -s -X POST $URL/predict -H "Content-Type: application/json" \
  -d '{"make":"Toyota","model":"Corolla","year":2016,"mileage":75000}'
curl -s -X POST $URL/explain -H "Content-Type: application/json" \
  -d '{"make":"Suzuki","model":"Mehran","year":2005,"mileage":150000}'
```

On Windows PowerShell use `curl.exe` instead of `curl`.

Local equivalents use `http://localhost:8000` (see Quick start). Monitoring for
grading: `GET /stats` (request count, average latency, errors) plus JSON request
logs and the `/demo` page. `/health` also reports `app_version` and the loaded model
version.

## Milestone 2 checklist

| Requirement | Status | Where documented / proven |
|---|---|---|
| Dockerfile: deps, model + source, port, `/health` healthcheck | **Done** | `Dockerfile`, `deploy/models/`, `make docker-smoke` |
| CI lint (ruff) | **Done** | `.github/workflows/ci.yml` → `lint` |
| CI tests (pytest, visible pass/fail) | **Done** | `.github/workflows/ci.yml` → `test` |
| CI Docker build on push to `main` | **Done** | `.github/workflows/ci.yml` → `build` (+ smoke); also runs on PRs |
| Live cloud / managed deploy | **Done** | Render, https://carcompass-51ei.onrender.com; steps in `RUNBOOK.md` |
| Monitoring: request count + avg latency | **Done** | `GET /stats`, JSON logs, `/demo` panel |
| RUNBOOK: redeploy + rollback to prior image tag | **Done** | `RUNBOOK.md` §§3–5 |
| README: deploy steps, live URL (or shutdown note), deployed cURL, Project Focus | **Done** | Deployment and Project Focus sections |
| CONTRIBUTION.md M2 table + reflections | **Done** | All members including Fatima (testing + presentation/video) |
| Tag `v2.0-milestone2` | **Done** | On origin; see `CONTRIBUTION.md` presentation checklist |
| Final: canary release (project focus) | **Done** | `src/canary.py`, `/canary`, `tests/test_canary*.py`, `deploy/canary/` |
| Final: tag `v3.0-final`, CI green on it, live canary on Render | **Open** | tag after merge (`RUNBOOK.md` §1 and §8); set `CANARY_ADMIN_TOKEN` on Render |


## Project status

- [x] **M1 data pipeline:** Dataset A and Dataset B ingestion, schema mapping,
      validation, within-source and cross-source deduplication, and group-aware splits
- [x] **M1 experiments:** five model families, 12 configurations per family,
      MLflow tracking, validation-based champion selection, and held-out test evaluation
- [x] **M1 serving:** FastAPI prediction/explanation endpoints and year-based model routing
- [x] **M1 quality and reproducibility:** automated tests, linting, CI workflow,
      data/Git metadata in experiment tracking, and structured request logging
- [x] **M2 Docker + CI:** Dockerfile copies `deploy/models/`, healthcheck on `/health`,
      CI lint / pytest / Docker smoke (model loaded + `/predict` + `/explain`)
- [x] **M2 monitoring:** `/stats` (alias of `/metrics`) + structured logs + `/demo`
- [x] **M2 runbook:** redeploy and rollback steps in `RUNBOOK.md`
- [x] **M2 live host:** deployed on Render, https://carcompass-51ei.onrender.com
- [x] **M2 CONTRIBUTION:** Fatima testing + presentation/video rows and M2 reflection filled
- [x] **M2 tag:** `v2.0-milestone2` on origin
- [x] **Final presentation / demo / viva:** treated complete — checklist in `CONTRIBUTION.md`
- [x] **Final focus:** canary release with guardrails, dashboard, feedback scoring and tests
- [ ] **Final tag:** merge, then tag `v3.0-final` and check CI is green on it


## Repository layout

```
src/            prepare_data.py, prepare_multi.py, train.py, train_families.py,
                train_wsp.py, model_router.py, model_utils.py, canary.py, app.py
tests/          pytest files
configs/        schema.yaml / schema_b.yaml (column mapping), train.yaml (experiments),
                model_families.yaml (families), routing.yaml (routing rules)
reports/        data quality reports, model_comparison.md, wsp_comparison.md
data/sample/    small synthetic sample only
deploy/models/  served models copied into the Docker image (committed)
deploy/canary/  two-image canary: docker-compose + nginx 90/10 split
scripts/        Docker smoke test, canary_traffic.py and helper scripts
design/         system design notes
render.yaml     Render blueprint (Docker, health check /health)
models/         trained artifacts (git-ignored)
.github/        CI workflow, PR template
```

## Credits

- Dataset A: _Pakistan Used Cars Dataset_, Kaggle (muhamedumarjamil), https://www.kaggle.com/datasets/muhamedumarjamil/pakistan-used-cars-dataset. Licence: CC BY-NC 4.0 (Attribution-NonCommercial 4.0 International).
- Dataset B: _Pakistan's Largest PakWheels Automobiles Listings_, Kaggle (asimzahid), https://www.kaggle.com/datasets/asimzahid/pakistans-largest-pakwheels-automobiles-listings. Licence: CC BY-NC-SA 4.0. Both licences are non-commercial, so this project is for coursework only. The raw data is not committed to this repository.
- Libraries: FastAPI, scikit-learn, MLflow, LightGBM, pandas (cite any template or code you reuse).
- AI assistance: see `AI_USAGE.md`.