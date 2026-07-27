#!/usr/bin/env python3
"""Run the Phase 2 deterministic-cloud plus real-GX10 smoke study."""

from colmo.phase2 import run_phase2_smoke

if __name__ == "__main__":
    artifact = run_phase2_smoke()
    print(f"Wrote {len(artifact['per_task'])} paired rows")
