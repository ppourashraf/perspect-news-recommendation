# Shortcuts for common tasks. `make` or `make help` lists them.
# Run them inside the virtual environment in which the package is installed.

PYTHON ?= python

.DEFAULT_GOAL := help
.PHONY: help install sample diagnostics sample-data test test-fast lint format clean

help:  ## List the available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install:  ## Install the package together with the test and lint tools
	$(PYTHON) -m pip install -e ".[dev]"

sample:  ## Run the quick start on the made-up sample (about two minutes)
	bash scripts/run_sample.sh

diagnostics:  ## Run the local and non-local diagnostics on the made-up sample
	$(PYTHON) -m perspect.diagnostics \
	  --dataset csv --csv-path sample_data/sample_clicks.csv \
	  --n-train-days 10 --n-test-days 3 \
	  --out-dir outputs/sample_diagnostics

sample-data:  ## Regenerate sample_data/sample_clicks.csv
	$(PYTHON) scripts/make_sample_data.py

test:  ## Run all tests
	$(PYTHON) -m pytest

test-fast:  ## Run the unit tests only, without the end-to-end runs
	$(PYTHON) -m pytest -m "not slow"

lint:  ## Lint the code and check its formatting
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:  ## Apply the formatter and the safe lint fixes
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

clean:  ## Remove caches and build leftovers. Never touches data or results.
	rm -rf .pytest_cache .ruff_cache build dist
	find . -name __pycache__ -type d -not -path "./.venv/*" -prune -exec rm -rf {} +
