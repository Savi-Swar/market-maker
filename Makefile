.PHONY: check lint test types fmt

check: lint types test
	uv run python scripts/check_frozen.py

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:
	uv run pytest

fmt:
	uv run ruff format .
	uv run ruff check --fix .
