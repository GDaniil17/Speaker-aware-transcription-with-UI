.PHONY: install build run test lint bundle
PY = $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
install:
	@command -v uv >/dev/null || { echo "Install uv first (macOS: brew install uv)"; exit 1; }
	uv sync --frozen --no-dev --inexact --python 3.12
build:
	$(PY) build.py
run: install build
	.venv/bin/python server.py $(if $(WARM),--warm $(WARM))
test: build
	uv run --frozen --python 3.12 pytest -q
lint:
	uv run --frozen --python 3.12 ruff check .
	uv run --frozen --python 3.12 ruff format --check .
bundle: build
	$(PY) bundle.py
