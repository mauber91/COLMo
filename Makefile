.PHONY: sync check test lint type build phase1 qasper-pilot phase2-smoke phase2-lfm-smoke phase2-qasper phase2-qasper-resume

sync:
	uv sync --frozen --extra dev --python 3.12

check: lint type test

test:
	uv run pytest -q

lint:
	uv run ruff check colmo tests scripts

type:
	uv run mypy

build:
	uv build

phase1:
	uv run colmo phase1-demo

phase2-smoke:
	uv run colmo phase2-run

phase2-lfm-smoke:
	uv run colmo phase2-run \
		--config configs/experiments/phase2-lfm-smoke.yaml \
		--output-dir experiments/phase2-lfm-smoke \
		--report reports/phase2_lfm_smoke.md

qasper-pilot:
	uv run python scripts/download_qasper.py
	uv run python scripts/build_qasper_pilot.py

phase2-qasper:
	uv run colmo phase2-run \
		--config configs/experiments/phase2-qasper-qwen-diagnostic.yaml \
		--output-dir experiments/phase2-qasper-qwen-diagnostic-v1 \
		--report reports/phase2_qasper_qwen_diagnostic_v1.md

phase2-qasper-resume:
	uv run colmo phase2-run \
		--config configs/experiments/phase2-qasper-qwen-diagnostic.yaml \
		--output-dir experiments/phase2-qasper-qwen-diagnostic-v1 \
		--report reports/phase2_qasper_qwen_diagnostic_v1.md \
		--resume
