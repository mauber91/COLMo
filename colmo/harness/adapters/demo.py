"""Interactive offline demo adapters for zero-setup COLMo orchestration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Any

import tiktoken

from colmo.harness.adapters.base import GenerationConfig, LLMResponse, Message, ModelResponse

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "were",
        "which",
        "when",
        "where",
        "how",
        "why",
        "are",
        "was",
        "will",
        "can",
        "did",
        "does",
        "into",
        "about",
        "have",
        "has",
        "had",
        "not",
        "but",
        "all",
        "any",
        "our",
        "their",
        "they",
        "them",
        "there",
        "than",
        "then",
        "also",
        "should",
        "would",
        "could",
    }
)


def _count_tokens(text: str) -> int:
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # noqa: BLE001
        return max(1, len(text.split()))


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9_%$./-]{3,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) >= 12]


def _extract_best_evidence(
    query: str,
    chunks: list[tuple[str, str, str]],
    *,
    max_items: int = 2,
) -> list[tuple[str, str, str, float]]:
    """Score sentences in parsed (chunk_id, doc_id, text) tuples by keyword overlap."""
    q_words = _keywords(query)
    scored: list[tuple[float, str, str, str]] = []
    for chunk_id, doc_id, chunk_text in chunks:
        for sentence in _split_sentences(chunk_text):
            s_words = _keywords(sentence)
            if not s_words:
                continue
            overlap = len(q_words & s_words)
            # Small bonus for sentences containing numbers/metrics/dates
            has_metric = bool(re.search(r"\d+(?:\.\d+)?%|\$\d|\d+\s*(?:ms|s|min|hours|x|GB|MB)", sentence))
            score = overlap / max(1, len(q_words) ** 0.5) + (0.25 if has_metric else 0.0)
            scored.append((score, chunk_id, doc_id, sentence))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored and chunks:
        c_id, d_id, c_text = chunks[0]
        snippet = c_text.strip()[:220]
        return [(c_id, d_id, snippet, 0.5)]

    picked: list[tuple[str, str, str, float]] = []
    seen_sentences: set[str] = set()
    for score, chunk_id, doc_id, sentence in scored:
        if sentence in seen_sentences:
            continue
        seen_sentences.add(sentence)
        picked.append((chunk_id, doc_id, sentence, score))
        if len(picked) >= max_items:
            break
    return picked


def _parse_chunks(prompt: str) -> list[tuple[str, str, str]]:
    """Extract (chunk_id, document_id, text) blocks from COLMo extraction prompts."""
    pattern = re.compile(
        r"\[CHUNK\s+([^\s\]]+)\s+DOCUMENT\s+([^\s\]]+)\]\n(.*?)(?=\n\n\[CHUNK\s+|\Z)",
        flags=re.DOTALL,
    )
    matches = [(m.group(1), m.group(2), m.group(3).strip()) for m in pattern.finditer(prompt)]
    if matches:
        return matches

    doc_pattern = re.compile(
        r"\[DOCUMENT\s+([^\s\]]+)\]\n(.*?)(?=\n\n\[DOCUMENT\s+|\Z)",
        flags=re.DOTALL,
    )
    return [
        (f"{m.group(1)}:root:chunk-0000", m.group(1), m.group(2).strip())
        for m in doc_pattern.finditer(prompt)
    ]


def _extract_field(prompt: str, prefix: str) -> str:
    match = re.search(rf"^{re.escape(prefix)}\s*(.+)$", prompt, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


class DemoSupervisorAdapter:
    """Zero-setup demo SOTA cloud supervisor implementing ModelClient.

    Simulates realistic cloud planning, semantic verification, targeted
    escalation, and grounded synthesis on arbitrary user documents.
    """

    def __init__(
        self,
        model: str = "demo/claude-sonnet-4",
        *,
        provider: str = "demo",
        input_cost_per_1m: float = 3.0,
        output_cost_per_1m: float = 15.0,
        simulated_latency_ms: float = 140.0,
    ) -> None:
        self.model = model
        self.provider = provider
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.simulated_latency_ms = simulated_latency_ms
        self.role = "cloud"

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
        del config
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(min(self.simulated_latency_ms, 250.0) / 1000.0)

        prompt = "\n".join(m.content for m in messages)
        serialized = json.dumps(
            {"model": self.model, "messages": [{"role": m.role, "content": m.content} for m in messages]},
            sort_keys=True,
        ).encode("utf-8")

        if "Documents:" in prompt and "subtasks" in prompt:
            content = self._handle_plan(prompt)
        elif "Bounded excerpts:" in prompt and "Local finding:" in prompt:
            content = self._handle_verify(prompt)
        elif "handling a targeted escalation" in prompt:
            content = self._handle_escalate(prompt)
        elif "Verified findings:" in prompt or "Local findings:" in prompt:
            content = self._handle_synthesize(prompt)
        else:
            content = self._handle_direct_cloud(prompt)

        in_tokens = _count_tokens(prompt)
        out_tokens = _count_tokens(content)
        return LLMResponse(
            content=content,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cached_input_tokens=0,
            latency_ms=self.simulated_latency_ms,
            model=self.model,
            requested_model=self.model,
            served_model=self.model,
            provider=self.provider,
            request_bytes=len(serialized),
            request_sha256=hashlib.sha256(serialized).hexdigest(),
            cost_estimate_complete=True,
        )

    def estimate_cost(self, response: LLMResponse) -> float:
        return (
            response.input_tokens * self.input_cost_per_1m / 1_000_000
            + response.output_tokens * self.output_cost_per_1m / 1_000_000
        )

    def _handle_plan(self, prompt: str) -> str:
        question = _extract_field(prompt, "Question:")
        docs_raw = _extract_field(prompt, "Documents:")
        docs: list[dict[str, Any]] = []
        try:
            parsed = json.loads(docs_raw)
            if isinstance(parsed, list):
                docs = [d for d in parsed if isinstance(d, dict)]
        except json.JSONDecodeError:
            docs = []

        if not docs:
            return json.dumps(
                {"subtasks": [{"subtask_id": "s1", "instruction": question, "document_ids": []}]}
            )

        subtasks: list[dict[str, Any]] = []
        for idx, doc in enumerate(docs[:4], start=1):
            doc_id = str(doc.get("document_id", f"doc-{idx}"))
            title = str(doc.get("title") or doc_id)
            subtasks.append(
                {
                    "subtask_id": f"s{idx}",
                    "instruction": (
                        f"Extract specific facts, metrics, and exact citations from '{title}' "
                        f"relevant to: {question}"
                    ),
                    "document_ids": [doc_id],
                }
            )
        return json.dumps({"subtasks": subtasks}, ensure_ascii=False)

    def _handle_verify(self, prompt: str) -> str:
        finding_raw = _extract_field(prompt, "Local finding:")
        try:
            finding = json.loads(finding_raw)
        except json.JSONDecodeError:
            finding = {}
        confidence = float(finding.get("confidence", 0.0))
        citations = finding.get("citations", [])
        if confidence < 0.6 or not citations:
            return json.dumps(
                {
                    "accepted": False,
                    "support_score": round(max(0.25, confidence), 2),
                    "completeness_score": 0.45,
                    "contradiction_detected": False,
                    "reason": "Local extraction had low confidence or incomplete grounding; escalating chunk to cloud supervisor.",
                    "action": "escalate_chunk",
                }
            )
        return json.dumps(
            {
                "accepted": True,
                "support_score": round(min(0.98, max(0.82, confidence)), 2),
                "completeness_score": 0.9,
                "contradiction_detected": False,
                "reason": "Finding is accurately entailed by the bounded cited excerpt.",
                "action": "accept",
            }
        )

    def _handle_escalate(self, prompt: str) -> str:
        question = _extract_field(prompt, "Question:")
        instruction = _extract_field(prompt, "Instruction:")
        chunks = _parse_chunks(prompt)
        picked = _extract_best_evidence(f"{question} {instruction}", chunks, max_items=2)
        if not picked:
            return json.dumps({"answer": "No relevant evidence found in escalated chunks.", "confidence": 0.4, "citations": []})
        answer = " ".join(item[2] for item in picked)
        citations = [
            {"document_id": doc_id, "chunk_id": chunk_id, "evidence_text": sentence}
            for chunk_id, doc_id, sentence, _ in picked
        ]
        return json.dumps({"answer": answer, "confidence": 0.95, "citations": citations}, ensure_ascii=False)

    def _handle_synthesize(self, prompt: str) -> str:
        raw = _extract_field(prompt, "Verified findings:") or _extract_field(prompt, "Local findings:")
        try:
            findings = json.loads(raw)
        except json.JSONDecodeError:
            findings = []

        parts: list[str] = []
        citations: list[dict[str, str]] = []
        seen_locators: set[tuple[str, str]] = set()
        for item in findings:
            if not isinstance(item, dict):
                continue
            ans = str(item.get("answer", "")).strip()
            if ans:
                source_tag = " [cloud-escalated]" if item.get("escalated") else ""
                parts.append(f"- {ans}{source_tag}")
            for cit in item.get("citations", []):
                if not isinstance(cit, dict):
                    continue
                doc_id = str(cit.get("document_id", ""))
                chunk_id = str(cit.get("chunk_id", ""))
                if doc_id and chunk_id and (doc_id, chunk_id) not in seen_locators:
                    seen_locators.add((doc_id, chunk_id))
                    citations.append({"document_id": doc_id, "chunk_id": chunk_id})

        final_answer = (
            "Based on verified evidence across the source documents:\n\n" + "\n".join(parts)
            if parts
            else "No verified evidence was found in the provided documents."
        )
        return json.dumps({"answer": final_answer, "citations": citations}, ensure_ascii=False)

    def _handle_direct_cloud(self, prompt: str) -> str:
        question = _extract_field(prompt, "Question:")
        chunks = _parse_chunks(prompt)
        picked = _extract_best_evidence(question, chunks, max_items=3)
        if not picked:
            return json.dumps({"answer": "Insufficient evidence in the supplied documents.", "citations": []})
        answer = " ".join(item[2] for item in picked)
        citations = [
            {"document_id": doc_id, "evidence_text": sentence}
            for _, doc_id, sentence, _ in picked
        ]
        return json.dumps({"answer": answer, "citations": citations}, ensure_ascii=False)


class DemoLocalWorkerAdapter:
    """Zero-setup demo local small-model worker implementing ModelClient.

    Optionally simulates realistic small-model uncertainty on a subtask so users
    can immediately observe COLMo's verification, local retry, and targeted
    cloud escalation pipeline.
    """

    def __init__(
        self,
        model: str = "demo/qwen3-4b-local",
        *,
        provider: str = "demo",
        gpu_hour_cost: float = 0.50,
        simulated_latency_ms: float = 110.0,
        simulate_imperfection: bool = True,
    ) -> None:
        self.model = model
        self.provider = provider
        self.gpu_hour_cost = gpu_hour_cost
        self.simulated_latency_ms = simulated_latency_ms
        self.simulate_imperfection = simulate_imperfection
        self.role = "local"
        self._call_counter = 0

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
        del config
        self._call_counter += 1
        call_num = self._call_counter
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(min(self.simulated_latency_ms, 220.0) / 1000.0)

        prompt = "\n".join(m.content for m in messages)
        serialized = json.dumps(
            {"model": self.model, "messages": [{"role": m.role, "content": m.content} for m in messages]},
            sort_keys=True,
        ).encode("utf-8")

        question = _extract_field(prompt, "Question:")
        instruction = _extract_field(prompt, "Instruction:")
        chunks = _parse_chunks(prompt)
        is_retry = "Your previous extraction had a verification issue:" in prompt
        is_baseline = "Every citation MUST include" not in prompt and "Every citation must include" not in prompt

        picked = _extract_best_evidence(f"{question} {instruction}", chunks, max_items=2)

        if is_baseline:
            # Local-only baseline mode
            if not picked:
                content = json.dumps({"answer": "Could not locate exact evidence locally.", "citations": []})
            else:
                # Small local model produces slightly terser extraction
                content = json.dumps(
                    {
                        "answer": picked[0][2],
                        "citations": [{"document_id": picked[0][1], "evidence_text": picked[0][2]}],
                    },
                    ensure_ascii=False,
                )
        elif (
            self.simulate_imperfection
            and not is_retry
            and call_num % 3 == 2
            and picked
        ):
            # Simulate a realistic small-model hesitation / low-confidence extraction
            # so adaptive verify/retry/escalate visibly demonstrates value in demo mode.
            chunk_id, doc_id, sentence, _ = picked[0]
            content = json.dumps(
                {
                    "answer": f"Possibly related to: {sentence[:95]}...",
                    "confidence": 0.44,
                    "citations": [
                        {
                            "document_id": doc_id,
                            "chunk_id": chunk_id,
                            "evidence_text": sentence,
                        }
                    ],
                },
                ensure_ascii=False,
            )
        else:
            if not picked:
                content = json.dumps({"answer": "No relevant facts found in these chunks.", "confidence": 0.25, "citations": []})
            else:
                answer = " ".join(item[2] for item in picked)
                confidence = 0.78 if is_retry else 0.88
                citations = [
                    {"document_id": doc_id, "chunk_id": chunk_id, "evidence_text": sentence}
                    for chunk_id, doc_id, sentence, _ in picked
                ]
                content = json.dumps(
                    {"answer": answer, "confidence": confidence, "citations": citations},
                    ensure_ascii=False,
                )

        in_tokens = _count_tokens(prompt)
        out_tokens = _count_tokens(content)
        return LLMResponse(
            content=content,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cached_input_tokens=0,
            latency_ms=self.simulated_latency_ms,
            model=self.model,
            requested_model=self.model,
            served_model=self.model,
            provider=self.provider,
            request_bytes=len(serialized),
            request_sha256=hashlib.sha256(serialized).hexdigest(),
            cost_estimate_complete=True,
        )

    def estimate_cost(self, response: LLMResponse) -> float:
        return response.latency_ms / 3_600_000 * self.gpu_hour_cost
