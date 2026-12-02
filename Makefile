PY := .venv/bin/python
IMAGE := carcompass
TAG := dev
RAW_A := data/raw/pakistan_used_cars.csv
RAW_B := data/raw/usedCars.json

.PHONY: setup prepare train prepare-real train-real prepare-multi train-multi train-wsp export-models run test lint format mlflow-ui docker-build docker-run docker-smoke canary-traffic canary-up canary-down all

setup:
	python3.11 -m venv .venv || python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-dev.txt

prepare:
	$(PY) -m src.prepare_data --input data/sample/sample_listings.csv

train: prepare
	$(PY) -m src.train

# Real Dataset A (put the CSV at data/raw/pakistan_used_cars.csv first).
prepare-real:
	$(PY) -m src.prepare_data --input data/raw/pakistan_used_cars.csv \
		--min-model-count 5 --min-city-count 20 --check-low-mileage \
		--log-mlflow --tracking-uri sqlite:///mlflow.db

# Trains on the real data and registers the champion as @production in MLflow.
train-real: prepare-real
	MLFLOW_TRACKING_URI=sqlite:///mlflow.db $(PY) -m src.train

# Five model families on one shared A+B dataset (put both raw files in data/raw/).
# Writes models/manifest.json, which the API uses to route requests.
prepare-multi:
	$(PY) -m src.prepare_multi --input-a $(RAW_A) --input-b $(RAW_B)

train-multi: prepare-multi
	$(PY) -m src.train_families

# Weight-space programming / beat attempt vs LightGBM champion.
# Writes reports/wsp_comparison.md and models/wsp_best.joblib.
train-wsp:
	$(PY) -m src.train_wsp_beat

# Copy the served models into deploy/models/ (committed; used by the Docker image).
export-models:
	$(PY) scripts/export_models.py

run:
	$(PY) -m uvicorn src.app:app --reload --port 8000

test:
	$(PY) -m pytest -v

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff check . --fix

mlflow-ui:
	$(PY) -m mlflow ui --port 5000

docker-build:
	docker build --build-arg APP_VERSION=$(TAG) -t $(IMAGE):$(TAG) .

docker-run:
	docker run --rm -e PORT=8000 -p 8000:8000 $(IMAGE):$(TAG)

# Build, start, check /health and /predict, stop. Same check as the CI build job.
docker-smoke: docker-build
	sh scripts/docker_smoke_test.sh $(IMAGE):$(TAG)

# Canary release demo. canary-traffic: send calls and print the split + per-variant stats
# (URL=https://... for the deployed service). canary-up/down: two image tags behind nginx
# on http://localhost:8080 (build carcompass:stable and carcompass:candidate first).
URL := http://localhost:8000
N := 100
canary-traffic:
	$(PY) scripts/canary_traffic.py $(URL) --n $(N)

canary-up:
	docker compose -f deploy/canary/docker-compose.yml up -d

canary-down:
	docker compose -f deploy/canary/docker-compose.yml down

all: setup train test
