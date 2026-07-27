#!/usr/bin/env python3
"""Compatibility wrapper for the Phase 1 deterministic experiment."""

from colmo.phase1 import run_phase1_demo

if __name__ == "__main__":
    artifact = run_phase1_demo()
    print(f"Wrote {len(artifact['per_task'])} paired rows")
