"""Basic tests for COLMo harness."""

from colmo.data.canary import (
    CANARY_PREFIX,
    DocExample,
    chunk_document,
    detect_leakage,
    inject_canaries,
    prepare_mvp_dataset,
)
from colmo.harness.accounting import AccountingLogger
from colmo.harness.adapters.base import LLMResponse, Message
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.cache import ResponseCache
from colmo.harness.prompts import PromptLoader
from colmo.metrics import canary_leakage_rate, exact_match, token_f1
from colmo.systems.base import BaseSystem


class _TestSystem(BaseSystem):
    name = "test-system"

    def run(self, example):
        raise NotImplementedError


def test_chunk_document():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_document(text, chunk_size=100, overlap=20)
    assert len(chunks) >= 2
    assert all("id" in c and "text" in c for c in chunks)
    with __import__("pytest").raises(ValueError, match="smaller than chunk_size"):
        chunk_document(text, chunk_size=100, overlap=100)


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
    prompts = PromptLoader(version="v1")
    text = prompts.load("decompose")
    assert "{question}" in text
    assert len(prompts.bundle_sha256(["decompose", "delegate"])) == 64


def test_prepare_mvp_dataset(tmp_path):
    path = tmp_path / "data.jsonl"
    examples = prepare_mvp_dataset(path, pilot_size=5, seed=42)
    assert len(examples) == 5
    assert path.exists()


def test_cloud_exposure_is_derived_from_exact_outbound_payload(tmp_path):
    adapter = CloudAdapter(model="test-model", dry_run=True, max_tokens=17)
    system = _TestSystem(adapter, adapter, None, AccountingLogger(tmp_path))
    messages = [Message("user", 'private line\nwith "quotes" and CANARY_PRESENT')]

    response = system._cloud_call(
        "verify",
        messages,
        example_id="ex-1",
        source_texts=['private line\nwith "quotes"', "not transmitted"],
        canaries=["CANARY_PRESENT", "CANARY_ABSENT"],
        # A bad caller-supplied value must not override measured payload bytes.
        boundary_bytes=1,
    )

    payload = adapter.build_payload(messages, temperature=0.0)
    serialized = adapter.serialize_payload(payload)
    call = __import__("json").loads((tmp_path / "calls.jsonl").read_text().strip())
    assert call["boundary_bytes"] == len(serialized)
    assert call["source_bytes"] == len(b'private line\nwith "quotes"')
    assert call["canaries_sent"] == ["CANARY_PRESENT"]
    assert len(call["payload_sha256"]) == 64
    assert system._cloud_input_tokens == response.input_tokens
    assert system._exposure_by_stage["verify"]["calls"] == 1


def test_cloud_cost_accounts_for_cached_input_tokens():
    adapter = CloudAdapter(
        model="priced",
        dry_run=True,
        input_cost_per_1m=2.0,
        cached_input_cost_per_1m=0.5,
        output_cost_per_1m=10.0,
    )
    response = LLMResponse(
        content="answer",
        input_tokens=100,
        cached_input_tokens=40,
        output_tokens=20,
    )
    assert adapter.estimate_cost(response) == __import__("pytest").approx(0.00034)


def test_adapter_supports_provider_specific_extra_body():
    adapter = CloudAdapter(
        model="local",
        dry_run=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    payload = adapter.build_payload([Message("user", "hello")])
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_local_adapter_uses_valid_placeholder_token_when_key_is_unset(monkeypatch):
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)

    adapter = LocalAdapter(model="local-model", base_url="http://local.test/v1")

    assert adapter.api_key == "EMPTY"


def test_local_adapter_preserves_configured_api_key(monkeypatch):
    monkeypatch.setenv("LOCAL_API_KEY", "secret")

    adapter = LocalAdapter(model="local-model", base_url="http://local.test/v1")

    assert adapter.api_key == "secret"
