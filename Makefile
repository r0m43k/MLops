PY := .venv/bin/python
CORE_DC ?= docker compose
CORE_SERVICES ?=
SERVING_SERVICES ?=
BOOTSTRAP_TEMPLATE ?= .env.example
BOOTSTRAP_PROFILE_ARGS ?=
MAKE_SUBFILE ?=
APP_SERVICES ?= gateway ui webhook prometheus alertmanager grafana
# Server profiles pre-build images once and start with --no-build.
UP_FLAGS ?= --build
# Interpreter for .venv; setup.sh passes a uv-managed Python 3.12 on newer Ubuntu releases.
VENV_PYTHON ?= python3
DC := docker compose --project-directory . -f compose.yaml -f infra/apps.compose.yaml -f infra/monitoring/compose.yaml
DS := docker compose --env-file .env -p mlops-amazon-serving -f infra/serving.compose.yaml
VERSION ?= green
GREEN ?= 0.1
QUALITY_SEED ?= 42
LOAD_REQUESTS ?= 200
LOAD_CONCURRENCY ?= 4
.PHONY: test-env bootstrap fetch server-up agent ingest pipeline serving-init serving-register serving-up app-up report test verify status release canary rollback load quality alert-demo reproduce stop start snapshot all

bootstrap:
	python3 scripts/bootstrap.py --template $(BOOTSTRAP_TEMPLATE) $(BOOTSTRAP_PROFILE_ARGS)
	test -d .venv || $(VENV_PYTHON) -m venv .venv
	$(PY) -m pip install --timeout 120 --progress-bar off -r requirements.txt -r requirements-serving.txt

test-env:
	test -d .venv-services || $(VENV_PYTHON) -m venv .venv-services
	.venv-services/bin/python -m pip install --timeout 120 --progress-bar off -r requirements-test.txt

fetch:
	$(PY) scripts/fetch_data.py

server-up:
	$(CORE_DC) up -d $(CORE_SERVICES)
	$(PY) scripts/ops.py wait-server

agent:
	$(PY) scripts/agent.py

ingest:
	$(PY) scripts/ingest.py

pipeline:
	$(PY) scripts/pipeline.py

serving-init:
	$(PY) scripts/deploy_serving.py init --project 'MLOps Amazon'

serving-register:
	$(PY) scripts/deploy_serving.py register --version blue
	$(PY) scripts/deploy_serving.py register --version green
	$(PY) scripts/deploy_serving.py release --strategy blue-green --green-weight 0

serving-up:
	$(DS) up -d $(UP_FLAGS) $(SERVING_SERVICES)

app-up:
	$(DC) up -d $(UP_FLAGS) $(APP_SERVICES)
	$(PY) scripts/ops.py wait-app

report:
	$(PY) scripts/report.py

test: test-env
	$(PY) -m pytest tests/test_data.py tests/test_bootstrap.py tests/test_ops_readiness.py -q
	.venv-services/bin/python -m pytest tests/test_gateway.py -q

verify:
	$(PY) scripts/verify_serving_parity.py
	$(DC) exec -T ui python services/check_ui.py
	$(PY) scripts/verify_project.py

status:
	$(PY) scripts/ops.py status

snapshot:
	$(PY) scripts/snapshot_results.py

release:
	$(PY) scripts/deploy_serving.py release --strategy blue-green --green-weight $(if $(filter green,$(VERSION)),1,0)
	$(PY) scripts/deploy_serving.py verify --expected $(VERSION) --requests 10

canary:
	$(PY) scripts/deploy_serving.py release --strategy canary --green-weight $(GREEN)
	$(PY) scripts/deploy_serving.py verify --requests 100 --green-weight $(GREEN)

rollback:
	$(MAKE) $(MAKE_SUBFILE) release VERSION=blue

load:
	$(PY) scripts/demo_service.py load --requests $(LOAD_REQUESTS) --concurrency $(LOAD_CONCURRENCY)
	$(PY) scripts/demo_service.py monitoring

quality:
	$(PY) scripts/ops.py quality-file --seed $(QUALITY_SEED)
	$(PY) scripts/demo_service.py quality data/demo/labeled.jsonl --limit 200
	$(PY) scripts/demo_service.py monitoring

alert-demo:
	$(PY) scripts/demo_service.py alert --seconds 45

reproduce:
	$(PY) scripts/reproduce.py $(if $(MODEL_ID),--model-id $(MODEL_ID),)

stop:
	$(PY) scripts/ops.py agent-stop
	$(DS) down
	$(DC) down

start: server-up agent serving-up app-up

all: bootstrap fetch server-up agent ingest pipeline serving-init serving-register serving-up app-up report test verify
