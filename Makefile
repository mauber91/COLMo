.PHONY: sync check test lint type build serve serve-demo phase1 v0-pilot v0-pilot-dry-run qasper-pilot phase2-smoke phase2-lfm-smoke phase2-qasper phase2-qasper-resume deepswe-prepare deepswe-lfm-smoke deepswe-lfm-named-tool-smoke deepswe-lfm-cloud-plan-paired deepswe-lfm-cloud-staged

sync:
	uv sync --frozen --extra dev --python 3.12

check: lint type test

serve:
	uv run colmo serve

serve-demo:
	uv run colmo serve --demo

test:
	uv run pytest -q

lint:
	uv run ruff check colmo benchmarks tests scripts

type:
	uv run mypy

build:
	uv build

phase1:
	uv run colmo phase1-demo

v0-pilot:
	uv run colmo v0-pilot \
		--config configs/experiments/v0-domain-b-pilot.yaml \
		--output-dir experiments/v0-domain-b-pilot \
		--report reports/v0_domain_b_pilot.md

v0-pilot-dry-run:
	uv run colmo v0-pilot \
		--config configs/experiments/v0-domain-b-pilot.yaml \
		--output-dir experiments/v0-domain-b-pilot-dry-run \
		--report reports/v0_domain_b_pilot_dry_run.md \
		--dry-run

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

deepswe-prepare:
	uv run --python 3.12 python scripts/prepare_deepswe.py

deepswe-lfm-smoke: deepswe-prepare
	PYTHONPATH=$(CURDIR) uvx --python 3.12 --from datacurve-pier==0.3.0 pier run \
		--config configs/deepswe/lfm-smoke.yaml

deepswe-lfm-named-tool-smoke: deepswe-prepare
	PYTHONPATH=$(CURDIR) uvx --python 3.12 --from datacurve-pier==0.3.0 pier run \
		--config configs/deepswe/lfm-smoke-named-tool.yaml

deepswe-lfm-cloud-plan-paired: deepswe-prepare
	PYTHONPATH=$(CURDIR) uvx --python 3.12 --from datacurve-pier==0.3.0 pier run \
		--config configs/deepswe/lfm-geo-paired.yaml

deepswe-lfm-cloud-staged: deepswe-prepare
	PYTHONPATH=$(CURDIR) uvx --python 3.12 --from datacurve-pier==0.3.0 pier run \
		--config configs/deepswe/lfm-geo-staged.yaml
