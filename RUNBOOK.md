# Runbook

How to release, deploy, check, redeploy and roll back the CarCompass API.

## Why deploy showed “API up, no model loaded”

The FastAPI process starts even when `models/` is empty (`src/app.py` catches
`FileNotFoundError`). `/health` then returns `model_loaded: false`. The site
shows the red pills and Make/Model stay on “Loading…” because `/options` needs
a loaded encoder.

Fix: ship served artifacts in `deploy/models/` (committed), build the image with
`COPY deploy/models/ models/`, and redeploy. `make export-models` refreshes that
pack after retraining.

## What gets deployed

| Piece | Where | Made by |
|---|---|---|
| Served models (default + switched-on specialists, ~25 MB) | `deploy/models/` (committed) | `make export-models` |
| Docker image | `ghcr.io/duaaliansari/carcompass:<tag>` | CI `publish` job, on every `v*` git tag |
| Running service | hosting platform (Render, see below) | deploys one image tag |

Each image contains the code **and** the models, so an image tag fixes both. The image
reports its tag in `/health` and `/metrics` (`app_version`), so you can always see what
is running.

## 1. Release a new version

1. Retrain if the data or the code changed (needs `data/raw/`, see README):
   `make train-multi`. Check `reports/model_comparison.md`.
2. Copy the served models into `deploy/models/` and check they load:
   `make export-models` (it prices a test car; it fails if a model is broken).
3. If you retrained with new library versions, update the pins in
   `requirements-serve.txt` to the versions you trained with
   (`pip list | grep -iE "scikit-learn|lightgbm|numpy|pandas|scipy|joblib"`).
4. Optional local check (needs Docker Desktop running): `make docker-smoke TAG=dev`.
5. Commit on a branch, open a pull request, get one approval, merge to `main`.
   CI must be green: lint, tests, Docker build **and** the smoke test, which starts
   the image and checks that a model is loaded and `/predict` answers.
6. Tag the merge commit and push the tag:
   ```bash
   git switch main && git pull
   git tag -a v2.0-milestone2 -m "Milestone 2"
   git push origin v2.0-milestone2
   ```
   CI builds the image again and publishes `ghcr.io/duaaliansari/carcompass:v2.0-milestone2`
   and `:latest`. Check it under the repository's **Packages** on GitHub.

## 2. First deployment (Render) — preferred: build from Git

Deploy **`main`**. That tip has the product
site, `/guide`, `/stats` dashboard, WSP lab, and `deploy/models/` in the image.
Do **not** point Render at the old `v1.0-milestone1` GHCR image if you want the
current UI — that tag is Milestone 1 only.

### Option A — Dockerfile from GitHub (recommended)

1. Render → **New → Web Service** → connect **`DuaAliAnsari/CarCompass`**
   (or the fork `Sagarlekhraj-19/CarCompass` if that is what Render is linked to).
2. Settings:
   - **Branch:** `main`
   - **Language / Runtime:** **Docker**
   - **Dockerfile path:** `./Dockerfile` (repo root)
   - **Docker Command:** leave **empty** (use the image `CMD`; it binds
     `0.0.0.0` and `$PORT`)
   - **Health check path:** `/health`
   - **Instance:** Free (needs ~250–512 MB RAM)
3. Do **not** hardcode port `8000` in a custom start command. Render sets `PORT`
   (often `10000`); the Dockerfile uses `${PORT:-8000}`.
4. Deploy. First free-tier boot can take a few minutes (build + model load).
5. Run the checks in section 4 and paste the URL under **Live endpoint** + README.

Blueprint alternative: use the repo’s `render.yaml` (**New → Blueprint**).

### Option B — pre-built GHCR image (after you publish a `v*` tag)

1. Tag and push so CI `publish` runs (section 1), e.g. `v2.0-milestone2`.
2. Make the package public (repo → Packages → carcompass) or give Render a
   GitHub token with `read:packages`.
3. Render → **New → Web Service → Existing image**
   `ghcr.io/duaaliansari/carcompass:v2.0-milestone2` (pin a tag, not `latest`).
4. Health check `/health`. Leave start command empty unless you pass `$PORT`.

Railway: same as Option B (image URL) or build from the Dockerfile with `$PORT`.

## 3. Redeploy

- **Built from Git (Option A):** merge to `main`; Render rebuilds and deploys
  automatically if auto-deploy is on. Otherwise Render → **Manual Deploy → Deploy latest
  commit**.
- **From a GHCR image (Option B):** release the new tag (section 1), then in Render →
  Settings → Image URL change the tag (for example `...:v2.0-milestone2`) and click
  **Save, rebuild and deploy**.
- **Same version again** (e.g. after a crash): Render → **Manual Deploy → Deploy latest
  reference**.
- **Label shown by `/health`:** set the environment variable `APP_VERSION` in Render →
  Environment (for example `v2.0-milestone2`). With Option B the tag is already baked into
  the image.

Then run the checks in section 4.

## 4. Check a deployment

```bash
URL=https://carcompass-51ei.onrender.com

curl -s $URL/health
# {"status":"ok","model_loaded":true,"model_version":"price_global_ab@...",
#  "models_served":["price_global_ab","price_new_cars_2010plus"],"app_version":"v2.0-milestone2"}

curl -s -X POST $URL/predict -H "Content-Type: application/json" \
  -d '{"make":"Toyota","model":"Corolla","year":2016,"mileage":75000}'

curl -s -X POST $URL/explain -H "Content-Type: application/json" \
  -d '{"make":"Suzuki","model":"Mehran","year":2005,"mileage":150000}'

curl -s $URL/models     # which models are served and for which years
curl -s $URL/stats      # request count, average latency, errors (alias: /metrics)
```

Healthy means: `model_loaded` is `true`, `app_version` is the tag you deployed,
`/predict` returns a price inside its range, and `/health` shows `canary.state`. While a
canary runs, a share of `/predict` calls is answered by the candidate (`variant:
"candidate"`, `selected_model: "wsp_experiment"`). To check the stable router
deterministically add the header `-H "X-Canary-Force: stable"`: `selected_model` is then
`price_new_cars_2010plus` for cars from 2010 and `price_global_ab` for older cars.
The test page at `$URL/` has a **Run all checks** button that does all of this.

## 5. Roll back

If a deployment breaks (health check failing, errors in `/stats`, wrong prices):

1. Find the last good tag: `git tag --sort=-creatordate` or the repository's Packages
   page (every release tag is kept there).
2. Render → Settings → Image URL: set the previous release tag that was really
   published, e.g. `ghcr.io/duaaliansari/carcompass:v2.0-milestone2` when a later tag
   breaks, and deploy. (If the service is built from Git, switch it to Option B first, or
   use **Rollback** on an earlier deploy in the Events tab. Rolling back to a Docker image
   tag needs the image to exist in GHCR.)
3. Check `GET /health`: `app_version` must show the old tag. Run the rest of section 4.
4. Fix the problem on a branch and release a new tag; never move or delete a tag
   that was deployed.

A rollback needs an older image that exists. After the first release, publish a second
tag once (for example `v2.0.1-milestone2` from a small change) so there is a tag to roll
back to, and check that both appear under the repository's Packages on GitHub.

To roll back only the **models** while keeping new code: revert the commit that changed
`deploy/models/` (`git revert <commit>`), merge, and release a new tag.

## 6. Monitoring

- `GET /stats` (alias `/metrics`): request count, error count, average latency, app and model version.
- Every request is logged as one JSON line (method, path, status, latency in ms, app and
  model version). On Render: Logs tab.
- `GET /health` is polled by Docker's `HEALTHCHECK` and by the platform's health check.

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `/health` says `model_loaded: false`, `/predict` gives 503 | `deploy/models/` was empty when the image was built | `make export-models`, commit, release a new tag |
| Image builds but the API crashes on start with an unpickling error | library versions in the image differ from training | set the pins in `requirements-serve.txt` to the training versions |
| Platform restarts the service, out of memory | too many or too big models served | keep champions under `max_model_mb` (`configs/model_families.yaml`) |
| Render cannot pull the image | GHCR package is private | make it public or add registry credentials (section 2B), or use Option A (Git + Dockerfile) |
| Deploy fails: no open ports / port scan timeout | app not bound to `0.0.0.0:$PORT` | leave Docker Command empty; do not force `--port 8000` on Render |
| Health check fails while logs look fine | path wrong or still loading models | set health check to `/health`; wait for free-tier cold start |
| Old UI / no `/guide` or `/stats` page | old image (for example `v1.0-milestone1`) or an old branch | deploy `main` (Option A) or a tag built from current `main` (Option B) |
| A request gets `422` | invalid input (e.g. year 1850, missing mileage) | expected; see `/docs` for the input rules |

## 8. Canary release

The service answers most requests with the **stable** router and a small share with the
**candidate** (WSP blend). Full description: README, *Project Focus*. Dashboard: `$URL/canary`.

**One-time setup on Render:** Environment → add `CANARY_ADMIN_TOKEN` (any long random
string; never commit it). `CANARY_ENABLED` (default `1`) and `CANARY_WEIGHT` (default `10`)
are in `render.yaml`. Changing an environment variable restarts the service, which also
resets the counters and the release state to the configured weight.

```bash
URL=https://carcompass-51ei.onrender.com
TOKEN=...   # the CANARY_ADMIN_TOKEN value
curl -s $URL/canary/status                                            # state, split, per-variant stats
make canary-traffic URL=$URL N=200                                    # send traffic, print the split
curl -s -X POST $URL/canary/weight   -H "X-Admin-Token: $TOKEN" -H "Content-Type: application/json" -d '{"weight": 25}'
curl -s -X POST $URL/canary/promote  -H "X-Admin-Token: $TOKEN"       # candidate answers everyone
curl -s -X POST $URL/canary/rollback -H "X-Admin-Token: $TOKEN"       # stable answers everyone
curl -s -X POST $URL/canary/reset    -H "X-Admin-Token: $TOKEN"       # clear counters between runs
```

**Deciding to promote.** Look at `/canary/status` after enough traffic (at least a few
hundred candidate requests for latency and errors; accuracy needs real prices reported with
`POST /canary/feedback`). Promote only if the candidate's error rate is not higher, its
latency is acceptable (it also runs the LightGBM champion, so it is slower by design),
`mean_divergence_pct` is small and, when feedback exists, its MAE is lower than stable's.

**Automatic rollback.** After 20 candidate requests the controller rolls back by itself
when a guardrail is broken (error rate > 5%, latency > 3 x stable + 100 ms, price gap to
stable > 35%). `state` becomes `rolled_back` and `reason` says which guardrail fired; the
release log on `/canary` shows it. A candidate that raises never reaches the user: stable
answers (`canary_fallback: true`).

**After a rollback.** Fix the candidate on a branch, release a new tag, then start a new
canary with `POST /canary/weight`. A rolled-back or promoted state lives only in the running
process, so a restart returns to `canary` at `CANARY_WEIGHT`: to make a rollback permanent,
set `CANARY_ENABLED=0` (or `CANARY_WEIGHT=0`) in Render and redeploy.

**Image-level canary (two tags behind nginx).** For rolling out a whole new image:

```bash
docker build --build-arg APP_VERSION=v2.0-milestone2 -t carcompass:stable .
git switch <candidate-branch> && docker build --build-arg APP_VERSION=v3.0-final -t carcompass:candidate .
make canary-up                                  # http://localhost:8080, 90% stable / 10% candidate
python scripts/canary_traffic.py http://localhost:8080 --n 200
make canary-down
```

The split is in `deploy/canary/nginx.conf` (`split_clients`); the `X-Served-By` response header
shows which image answered. Roll back by setting the candidate share to `0%` and restarting the
gateway. Both containers run with `CANARY_ENABLED=0` so only the image tag decides the model.

| Symptom | Likely cause | Fix |
|---|---|---|
| `/canary/status` says `disabled`, reason "no candidate model is loaded" | `wsp_best.joblib` missing from the image | `make export-models`, commit, release a new tag |
| `disabled`, reason "CANARY_ENABLED is off" | environment variable set to 0 | set it to `1` and redeploy |
| Admin call returns 403 | `CANARY_ADMIN_TOKEN` not set on the host | set it in Render, redeploy |
| Admin call returns 401 | wrong or missing `X-Admin-Token` header | send the exact token |
| `rolled_back` right after a restart of traffic | a guardrail fired; read `reason` | fix the cause, then `POST /canary/weight` |
| Observed share far from the weight | too few requests, or all calls share one `X-Client-Id` | send more calls with different ids |

## Live endpoint

**Status:** live at https://carcompass-51ei.onrender.com

Render free tier: the service sleeps when idle. Wake it with `curl -s $URL/health` (the
first call can take about a minute) before using or recording it. Counters in `/stats`
reset to zero after every wake or redeploy. `/health` must show `model_loaded: true`.

The same URL is in `README.md` under **Deployment**. If the service is stopped after
grading to save cost, replace the URL with:
_Live service shut down after grading to save cost._

### Milestone 2 requirement map (this file)

| Course ask | Covered here |
|---|---|
| Redeploy | §3 |
| Roll back to a previous Docker image tag | §5 |
| Monitoring (count + latency) | §6 (`/stats` + logs) |
| Live URL / shutdown note | this section |
| Health / predict / explain / metrics checks | §4 |