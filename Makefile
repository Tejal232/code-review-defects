PY ?= python

.PHONY: install lint typecheck test cov docker-build docker-test up eval clean

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	ruff check src tests

typecheck:
	mypy src

test:
	$(PY) -m pytest -q

# Coverage lives here only, never in pytest addopts.
cov:
	$(PY) -m pytest -q --cov=crdefects --cov-report=term-missing

docker-build:
	docker compose build api

docker-test:
	docker compose run --rm --build api $(PY) -m pytest -q

up:
	docker compose up api

eval:
	$(PY) -m crdefects.cli eval --gold data/holdout_gold.json --pred data/predictions.json --report data/report.json

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov build dist src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
