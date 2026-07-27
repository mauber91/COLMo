.PHONY: sync test lint phase1 phase2-smoke

sync:
	uv sync --extra dev

test:
	uv run pytest -q

lint:
	uv run ruff check colmo tests scripts

phase1:
	uv run colmo phase1-demo

phase2-smoke:
	uv run colmo phase2-smoke
