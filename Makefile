.PHONY: install test lint check demo benchmark

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

lint:
	python -m ruff check .

check: lint test

demo:
	mc-engine demo

benchmark:
	python examples/benchmark.py

