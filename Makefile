COMPOSE = docker compose -f docker-compose.yml

ifeq ($(GPU),1)
COMPOSE += -f docker-compose.gpu.yml
endif

.PHONY: install run chat test test-ollama ingest lint format typecheck security check docker-build docker-prepare docker-models docker-up docker-down docker-ps docker-logs docker-chat

install:
	poetry install

run:
	poetry run python -m app.main

chat:
	poetry run python main.py

test:
	poetry run pytest -v

test-ollama:
	poetry run python test_ollama.py

ingest:
	poetry run python ingest.py

lint:
	poetry run ruff check .

format:
	poetry run ruff format .

typecheck:
	poetry run mypy app main.py test_ollama.py ingest.py tests

security:
	poetry run bandit -r app main.py test_ollama.py ingest.py

check:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy app main.py test_ollama.py ingest.py tests
	poetry run bandit -r app main.py test_ollama.py ingest.py
	poetry run pytest

.env:
ifeq ($(OS),Windows_NT)
	cmd.exe /C copy .env.example .env
else
	cp .env.example .env
endif

docker-build: .env
	$(COMPOSE) build api

docker-prepare: .env
ifeq ($(OS),Windows_NT)
	cmd.exe /C "if not exist models mkdir models"
	cmd.exe /C "if not exist data\chroma mkdir data\chroma"
else
	mkdir -p models data/chroma
endif
	docker image inspect ollama/ollama:latest --format "{{.Id}}" || $(COMPOSE) pull ollama
	docker image inspect localbrain:local --format "{{.Id}}" || $(COMPOSE) build api

docker-models: docker-prepare
	$(COMPOSE) up -d --wait --no-build --pull never ollama
	$(COMPOSE) run --rm --no-deps --pull never bootstrap python -m app.bootstrap --download-only

docker-up: docker-models
	$(COMPOSE) stop api
	$(COMPOSE) up -d --no-build --pull never

docker-down:
	$(COMPOSE) down

docker-ps:
	$(COMPOSE) ps -a

docker-logs:
	$(COMPOSE) logs -f bootstrap api

docker-chat:
	$(COMPOSE) exec api python main.py