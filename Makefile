IMAGE  ?= yubi-bond-engine:2.0.0
PY     ?= python3
VENV   ?= .venv
VPY     = $(VENV)/bin/python
# Run as the calling user so files written to the bind mounts are yours.
DOCKER_RUN = docker run --rm --user $$(id -u):$$(id -g)

.PHONY: run build test bench serve local-install local-run local-test local-bench lint clean

## One command: build the pinned image and price the sample book end-to-end.
## Results land in ./out (results.json, results.csv, rejections.csv).
run: build
	mkdir -p out
	$(DOCKER_RUN) -v "$(CURDIR)/out:/app/out" $(IMAGE) run

build:
	docker build -t $(IMAGE) .

## Full automated suite inside the container (unit, invariants, QuantLib parity, stress).
test: build
	docker run --rm $(IMAGE) verify

## Benchmark; report lands in ./reports/benchmark.json
bench: build
	mkdir -p reports
	$(DOCKER_RUN) -v "$(CURDIR)/reports:/app/reports" $(IMAGE) bench

serve: build
	docker run --rm -p 8000:8000 $(IMAGE) serve --host 0.0.0.0 --port 8000

## Without Docker (Python 3.12):
local-install:
	$(PY) -m venv $(VENV)
	$(VPY) -m pip install --require-hashes --only-binary=:all: -r requirements.lock

local-run:
	PYTHONPATH=src $(VPY) -m bond_engine run

local-test:
	PYTHONPATH=src $(VPY) -m pytest tests -q

local-bench:
	PYTHONPATH=src $(VPY) -m bond_engine bench

lint:
	uvx ruff@0.14.0 check src tests scripts

clean:
	rm -rf out .pytest_cache .hypothesis
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
