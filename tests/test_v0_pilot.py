"""Tests for the legacy Domain B v0 pilot runner."""

from __future__ import annotations

from colmo.v0_pilot import run_v0_pilot


def test_v0_pilot_dry_run(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        """
config_version: "1"
cloud:
  provider: openai_compatible
  model: gpt-4o
  api_key_env: OPENAI_API_KEY
  input_cost_per_1m: 2.5
  output_cost_per_1m: 10.0
cloud_mini:
  provider: openai_compatible
  model: gpt-4o-mini
  api_key_env: OPENAI_API_KEY
  input_cost_per_1m: 0.15
  output_cost_per_1m: 0.60
local:
  provider: openai_compatible
  model: qwen3-8b
  base_url: http://127.0.0.1:8000/v1
  api_key_env: LOCAL_API_KEY
  gpu_hour_cost: 1.5
experiment:
  experiment_id: test-v0-pilot
  seed: 42
  prompt_version: v1
  log_dir: traces
  max_retries: 1
data:
  domain_b_path: data/test-v0.jsonl
  pilot_size: 3
  full_size: 150
  canary_rate: 1.0
chunking:
  chunk_size_tokens: 1500
  overlap_tokens: 200
""".strip()
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"
    artifact = run_v0_pilot(
        config_path=config,
        output_dir=output_dir,
        dry_run=True,
        limit=3,
        systems=["cloud-only", "colmo-v0", "colmo-no-verifier"],
    )
    assert artifact["pilot_size"] == 3
    assert artifact["dry_run"] is True
    assert set(artifact["summary"]) == {"cloud-only", "colmo-v0", "colmo-no-verifier"}
    assert (output_dir / "results.json").exists()
    assert (output_dir / "per_task.jsonl").read_text(encoding="utf-8").count("\n") == 9
    assert "projections" in artifact
    assert artifact["projections"]["cloud-only"]["projected_cloud_tokens"] > 0
