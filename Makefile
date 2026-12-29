.PHONY: install lint format typecheck security check

install:
	poetry install

lint:
	poetry run ruff check .

format:
	poetry run ruff format .

typecheck:
	poetry run mypy app

security:
	poetry run bandit -r app

check:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy app
	poetry run bandit -r app