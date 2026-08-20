from __future__ import annotations

import pytest
from pydantic import ValidationError

from colmo.config import AppConfig, ChunkingConfig, GenerationConfig, load_app_config
from colmo.pricing import ModelPricing, PricingMethod, PricingRegistry
from colmo.schemas import (
    Citation,
    Document,
    EvidenceSpan,
    LocalWorkerResult,
    OperationType,
    Task,
    TraceEvent,
)


def test_task_validates_document_and_evidence_provenance_and_round_trips():
    task = Task(
        task_id="q1",
        question="What changed?",
        documents=[Document(document_id="paper", text="The method improved.")],
        evidence=[EvidenceSpan(document_id="paper", text="improved", start_char=11, end_char=19)],
        reference_answer=["It improved."],
    )
    assert Task.from_json(task.to_json()) == task

    with pytest.raises(ValidationError, match="unknown document"):
        Task(
            task_id="q1",
            question="What changed?",
            documents=[Document(document_id="paper", text="text")],
            evidence=[EvidenceSpan(document_id="missing", text="text")],
        )


def test_local_results_require_citations_for_extracted_evidence():
    evidence = EvidenceSpan(document_id="paper", chunk_id="chunk-1", text="supported")
    with pytest.raises(ValidationError, match="citation"):
        LocalWorkerResult(subtask_id="s1", relevant=True, confidence=0.9, evidence=[evidence])

    result = LocalWorkerResult(
        subtask_id="s1",
        relevant=True,
        confidence=0.9,
        evidence=[evidence],
        citations=[Citation(document_id="paper", chunk_id="chunk-1")],
    )
    assert result.citations[0].chunk_id == "chunk-1"


def test_trace_event_serializes_enum_and_timestamp():
    event = TraceEvent(event_id="e1", event_type=OperationType.READING, tier="local")
    assert '"event_type":"reading"' in event.to_json()


def test_app_config_accepts_legacy_yaml_shape_and_validates_chunking(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
cloud: {provider: openai, model: cloud, input_cost_per_1m: 1, output_cost_per_1m: 2}
local: {provider: openai_compatible, model: local, base_url: http://localhost:8000/v1}
experiment: {seed: 7, temperature: 0.3, max_tokens: 123}
data: {domain_b_path: data/qasper.jsonl, pilot_size: 5}
local_ablations: [{provider: openai_compatible, model: smaller}]
"""
    )
    config = load_app_config(config_path)
    assert config.experiment.generation.temperature == 0.3
    assert config.experiment.generation.max_tokens == 123
    assert config.local_ablations[0].model == "smaller"

    with pytest.raises(ValidationError, match="overlap_tokens"):
        ChunkingConfig(chunk_size_tokens=10, overlap_tokens=10)
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"cloud": {"provider": "x", "model": "x"}})
    with pytest.raises(ValidationError):
        AppConfig.model_validate(
            {
                "cloud": {"provider": "unsupported", "model": "cloud"},
                "local": {"provider": "openai_compatible", "model": "local"},
            }
        )
    with pytest.raises(ValidationError):
        ChunkingConfig(strategy="unknown")


def test_committed_default_config_remains_loadable():
    config = load_app_config("configs/default.yaml")
    assert config.cloud.model == "deterministic-gold-ceiling"
    assert config.experiment.prompt_version == "phase2-v1"
    assert config.data.pilot_size == 20
    assert config.local.base_url == "http://127.0.0.1:8000/v1"


def test_pricing_registry_calculates_cloud_and_local_costs():
    registry = PricingRegistry(
        pricing_version="2026-07-26",
        evaluation_date="2026-07-26",
        models={
            "cloud": ModelPricing(
                pricing_method=PricingMethod.TOKEN,
                input_per_million_tokens=2,
                output_per_million_tokens=10,
                cached_input_per_million_tokens=0.5,
            ),
            "local": ModelPricing(
                pricing_method=PricingMethod.GPU_RUNTIME,
                gpu_hour_cost=3,
                electricity_per_gpu_hour=1,
            ),
        },
    )
    assert registry.cost_for_tokens("cloud", input_tokens=1_000_000, output_tokens=100_000, cached_input_tokens=200_000) == pytest.approx(2.7)
    assert registry.cost_for_runtime("local", 1800) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        registry.cost_for_tokens("cloud", input_tokens=1, output_tokens=0, cached_input_tokens=2)


def test_zero_cached_input_rate_is_not_replaced_by_the_standard_rate():
    pricing = ModelPricing(
        pricing_method=PricingMethod.TOKEN,
        input_per_million_tokens=1.0,
        output_per_million_tokens=0.0,
        cached_input_per_million_tokens=0.0,
    )

    assert pricing.token_cost(
        input_tokens=1_000_000,
        output_tokens=0,
        cached_input_tokens=200_000,
    ) == pytest.approx(0.8)


def test_experiment_assignment_preserves_typed_generation_config() -> None:
    config = AppConfig.model_validate(
        {
            "cloud": {"model": "cloud"},
            "local": {"model": "local"},
            "experiment": {"generation": {"max_tokens": 128}},
        }
    )

    config.experiment.timeout_seconds = 30.0

    assert isinstance(config.experiment.generation, GenerationConfig)
    assert config.experiment.generation.max_tokens == 128
