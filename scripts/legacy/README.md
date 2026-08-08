# Legacy experiment path

`run_v0_pilot.py` preserves the original seven-system pilot while those
systems migrate to the typed Phase 2 task, trace, failure, and manifest
contracts. It is not the source of any current result in `reports/`.

New experiments should use the `colmo` CLI. Data acquisition and split
construction remain in the parent `scripts/` directory because they are
deterministic preprocessing steps rather than experiment runners.
