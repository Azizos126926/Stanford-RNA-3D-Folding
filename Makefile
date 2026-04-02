.PHONY: test lint format

test:
	pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests
