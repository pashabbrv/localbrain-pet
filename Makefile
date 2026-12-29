.PHONY: install run chat test test-ollama ingest lint format typecheck security check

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