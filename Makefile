# Document Intelligence Pipeline — developer commands
.PHONY: build run test benchmark down logs clean help

COMPOSE := docker compose
IMAGE   := doc-intelligence-api
PYTHON  ?= python3

help:
	@echo "Document Intelligence Pipeline"
	@echo ""
	@echo "  make build     - Build Docker image"
	@echo "  make run       - Start API + MLflow (docker compose up)"
	@echo "  make test      - Run pytest (local)"
	@echo "  make benchmark - Benchmark 3 sample PDFs + log to MLflow"
	@echo "  make down      - Stop all services"
	@echo "  make logs      - Tail API logs"
	@echo "  make clean     - Remove containers and build cache"

build:
	$(COMPOSE) build api

run:
	$(COMPOSE) up --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f api

test:
	PYTHONPATH=. $(PYTHON) -m pytest tests/ -v --tb=short -m "not slow"

test-all:
	PYTHONPATH=. $(PYTHON) -m pytest tests/ -v --tb=short

benchmark:
	$(COMPOSE) up -d mlflow
	$(COMPOSE) --profile benchmark run --rm benchmark

benchmark-local:
	PYTHONPATH=. $(PYTHON) -m experiments.benchmark

samples:
	./scripts/download_samples.sh

clean:
	$(COMPOSE) down -v --remove-orphans
	docker builder prune -f
