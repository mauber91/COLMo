"""Basic tests for COLMo harness."""

from colmo.data.canary import (
    CANARY_PREFIX,
    chunk_document,
    detect_leakage,
    inject_canaries,
    prepare_mvp_dataset,
    DocExample,
)
from colmo.metrics import exact_match, token_f1, canary_leakage_rate
from colmo.harness.cache import ResponseCache
from colmo.harness.adapters.base import LLMResponse
from colmo.harness.prompts import PromptLoader


def test_chunk_document():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_document(text, chunk_size=100, overlap=20)
    assert len(chunks) >= 2
    assert all("id" in c and "text" in c for c in chunks)


def test_canary_injection_and_detection():
    ex = DocExample(id="t1", question="q", document="doc text", gold_answer="a")
    rng_inject = __import__("random").Random(0)
    injected = inject_canaries(ex, rate=1.0, rng=rng_inject)
    assert len(injected.canaries) == 1
    assert injected.canaries[0].startswith(CANARY_PREFIX)
    assert detect_leakage(injected.document, injected.canaries) == injected.canaries
    assert detect_leakage("clean text", injected.canaries) == []


def test_metrics():
    assert token_f1("BERT large baseline", "BERT large baseline") == 1.0
    assert exact_match("Hello World", "hello world!") == 1.0
    assert canary_leakage_rate(["C1"], ["C1", "C2"]) == 0.5


def test_response_cache(tmp_path):
    cache = ResponseCache(tmp_path / "test.sqlite")
    resp = LLMResponse(content="hello", input_tokens=5, output_tokens=3, model="test")
    cache.put("test", "prompt", 0.0, resp)
    cached = cache.get("test", "prompt", 0.0)
    assert cached is not None
    assert cached.content == "hello"


def test_prompt_loader():
    prompts = PromptLoader(version="v1", base_dir=".")
    text = prompts.load("decompose")
    assert "{question}" in text


def test_prepare_mvp_dataset(tmp_path):
    path = tmp_path / "data.jsonl"
    examples = prepare_mvp_dataset(path, pilot_size=5, seed=42)
    assert len(examples) == 5
    assert path.exists()
