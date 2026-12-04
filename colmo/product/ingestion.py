"""Document ingestion (files, directories, raw text, PDFs) and sample workspaces."""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path
from typing import Any

from colmo.schemas import Document
from colmo.systems.adaptive_colmo import count_text_tokens

TEXT_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".csv",
        ".tsv",
        ".html",
        ".xml",
        ".sql",
        ".sh",
        ".go",
        ".rs",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".log",
        ".tex",
        ".env",
    }
)

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)


def _slug_id(name: str, existing: set[str]) -> str:
    base = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-") or "doc"
    candidate = base
    idx = 2
    while candidate in existing:
        candidate = f"{base}-{idx}"
        idx += 1
    existing.add(candidate)
    return candidate


def _read_pdf_bytes(raw: bytes, filename: str) -> str:
    try:
        pypdf: Any = importlib.import_module("pypdf")
    except ImportError as exc:
        raise ValueError(
            f"Cannot parse PDF {filename!r} because 'pypdf' is not installed. "
            "Install it with `uv pip install pypdf` or upload text/markdown files."
        ) from exc
    reader = pypdf.PdfReader(io.BytesIO(raw))
    pages = [str(page.extract_text() or "") for page in reader.pages]
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    if not text:
        raise ValueError(f"PDF {filename!r} contained no extractable text")
    return text


def load_document_from_bytes(
    filename: str,
    raw: bytes,
    *,
    existing_ids: set[str] | None = None,
) -> Document:
    """Convert uploaded file bytes into a normalized COLMo Document."""
    seen = existing_ids if existing_ids is not None else set()
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        text = _read_pdf_bytes(raw, filename)
    else:
        text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"File {filename!r} is empty")
    doc_id = _slug_id(Path(filename).stem, seen)
    return Document(
        document_id=doc_id,
        title=filename,
        text=text,
        metadata={"filename": filename, "tokens": count_text_tokens(text)},
    )


def load_documents_from_paths(
    paths: list[str | Path],
    *,
    max_files: int = 30,
) -> list[Document]:
    """Load documents from file paths and/or directories recursively."""
    docs: list[Document] = []
    seen_ids: set[str] = set()

    def add_file(file_path: Path) -> None:
        if len(docs) >= max_files:
            return
        suffix = file_path.suffix.lower()
        if suffix not in TEXT_EXTENSIONS and suffix != ".pdf":
            return
        raw = file_path.read_bytes()
        if not raw.strip():
            return
        doc = load_document_from_bytes(file_path.name, raw, existing_ids=seen_ids)
        doc.metadata["path"] = str(file_path)
        docs.append(doc)

    for raw_path in paths:
        p = Path(raw_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_file():
            add_file(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if len(docs) >= max_files:
                    break
                if any(part in IGNORED_DIRS for part in child.parts):
                    continue
                if child.is_file():
                    add_file(child)

    if not docs:
        raise ValueError("No readable text or PDF documents found in the provided paths")
    return docs


def documents_from_texts(texts: list[str]) -> list[Document]:
    """Build normalized Documents from raw text snippets."""
    docs: list[Document] = []
    for idx, text in enumerate(texts, start=1):
        cleaned = text.strip()
        if not cleaned:
            continue
        first_line = cleaned.splitlines()[0][:64].strip("# ").strip()
        docs.append(
            Document(
                document_id=f"doc-{idx}",
                title=first_line or f"Document {idx}",
                text=cleaned,
                metadata={"tokens": count_text_tokens(cleaned)},
            )
        )
    if not docs:
        raise ValueError("At least one non-empty document is required")
    return docs


def get_sample_workspaces() -> list[dict[str, Any]]:
    """Built-in realistic multi-document workspaces for immediate product exploration."""
    samples: list[dict[str, Any]] = [
        {
            "id": "incident-postmortem",
            "title": "SEV-1 Inference Gateway Latency Postmortem",
            "description": "3 engineering documents (incident timeline, metrics snapshot, follow-up RFC) — ideal for testing multi-doc decomposition, citation grounding, and targeted escalation.",
            "question": "What caused the p99 latency spike on October 14, how much revenue was impacted, and what are the top remediation actions with owners?",
            "documents": [
                {
                    "document_id": "inc-2041-timeline",
                    "title": "INC-2041 Incident Timeline & Gateway Telemetry",
                    "text": (
                        "Incident INC-2041 began on October 14 at 14:12 UTC when p99 API latency on the "
                        "us-east-1 inference gateway jumped from 180 ms to 4,820 ms across 38% of enterprise traffic. "
                        "Root cause investigation revealed that deployment v2.19.4 disabled HTTP/2 connection pooling "
                        "to the Redis feature cache due to a misconfigured environment variable REDIS_POOL_MAX=0. "
                        "Under peak load of 14,200 requests per second, every worker pod opened a fresh TLS handshake "
                        "per lookup, exhausting ephemeral ports on NAT gateways within 6 minutes. "
                        "Automated health probes initially remained green because the /healthz endpoint bypassed "
                        "Redis feature hydration and only checked local process liveness. On-call responders paged "
                        "at 14:16 UTC observed TCP SYN retransmission rates climbing from 0.02% to 19.4% across "
                        "Availability Zones us-east-1a, us-east-1b, and us-east-1c. Initial hypotheses focused on "
                        "upstream LLM provider throttling and Kubernetes CNI conntrack table exhaustion; however, "
                        "eBPF socket traces captured at 14:27 UTC isolated 96% of blocked threads to redis_client.connect(). "
                        "A diff of the ArgoCD Helm values between v2.19.3 and v2.19.4 immediately surfaced the "
                        "regression introduced during a routine connection-string refactor. "
                        "Traffic was mitigated at 14:49 UTC by rolling back to v2.19.3 and restoring REDIS_POOL_MAX=128. "
                        "Connection pools stabilized within 90 seconds of rollout completion, returning p50 latency "
                        "to 64 ms and p99 latency to 176 ms across all regional ingress load balancers. "
                        "Total duration of degraded service was 37 minutes."
                    ),
                },
                {
                    "document_id": "inc-2041-impact",
                    "title": "Customer & Financial Impact Report",
                    "text": (
                        "During the 37-minute degradation window of INC-2041, 1.42 million API calls exceeded the "
                        "2,000 ms SLA threshold and 94,300 requests timed out with HTTP 504 errors. "
                        "Enterprise batch ingestion pipelines automatically retried failed calls with exponential "
                        "backoff, amplifying ingress load by 1.6x between 14:25 UTC and 14:45 UTC before rate-limit "
                        "circuit breakers engaged on tier-2 tenants. Support queues logged 41 high-priority tickets "
                        "from 23 accounts, primarily affecting real-time document classification and customer-facing "
                        "copilot widgets in North America and Western Europe. "
                        "Sixteen enterprise customers triggered automated SLA credit clauses totaling $48,500 in "
                        "estimated billing credits, alongside $11,200 in wasted autoscaling GPU compute spun up by "
                        "misleading queue-depth alerts. Combined direct financial impact is estimated at $59,700. "
                        "Secondary engineering opportunity cost was tracked at 44 person-hours across SRE, platform, "
                        "and customer solutions teams for post-incident verification and tenant communications. "
                        "Zero customer data loss or cross-tenant leakage occurred during the incident, and all "
                        "asynchronous webhook deliveries drained cleanly from dead-letter queues by 15:22 UTC."
                    ),
                },
                {
                    "document_id": "inc-2041-remediation",
                    "title": "Postmortem Remediation & Action Items",
                    "text": (
                        "Engineering leadership reviewed INC-2041 in the October 16 blameless postmortem and "
                        "approved three P0 preventive controls alongside two observability upgrades. "
                        "Action Item 1 (Owner: Priya Nair, Due: Oct 21): Add a strict startup schema validator in "
                        "gateway-config that rejects REDIS_POOL_MAX values below 16 in production environments. "
                        "This check runs both in CI Helm dry-runs and as a Kubernetes initContainer admission gate. "
                        "Action Item 2 (Owner: Marcus Chen, Due: Oct 24): Introduce an automated canary rollback gate "
                        "that halts rollout if p99 latency exceeds 450 ms for more than 90 seconds. "
                        "The canary controller will compare 5% canary traffic against baseline pods using Prometheus "
                        "histogram quantiles before promoting past stage 1. "
                        "Action Item 3 (Owner: Elena Morales, Due: Oct 30): Decouple GPU worker autoscaling from "
                        "gateway HTTP timeout rate so upstream cache failures do not trigger runaway GPU scaling. "
                        "Additional follow-ups include extending /healthz to expose a /readyz Redis round-trip "
                        "probe and adding NAT gateway ephemeral port utilization dashboards with 70% warning alerts."
                    ),
                },
            ],
        },
        {
            "id": "finops-llm-migration",
            "title": "Q3 FinOps & Hybrid LLM Migration Brief",
            "description": "3 financial & infrastructure memos comparing frontier cloud API spend vs local GPU cluster amortization.",
            "question": "What was the monthly frontier API spend in Q3, what savings did hybrid local delegation achieve in the pilot, and what reliability risk remains?",
            "documents": [
                {
                    "document_id": "q3-cloud-spend",
                    "title": "Q3 Frontier API Cost Breakdown",
                    "text": (
                        "In Q3 2026, total cloud LLM API expenditure reached $184,000 per month across three "
                        "production workflows: contract review ($96,000/mo), support ticket triage ($52,000/mo), "
                        "and internal code search ($36,000/mo). Over 81% of billed spend came from input prompt "
                        "tokens rather than completion tokens because each workflow stuffed 18,000 to 45,000 tokens "
                        "of raw documents into frontier models on every turn."
                    ),
                },
                {
                    "document_id": "hybrid-pilot-results",
                    "title": "Hybrid Local Worker Pilot Results",
                    "text": (
                        "Running a 4-GPU local node (total amortized + power cost $2,950/month) running Qwen-2.5-14B "
                        "as extraction workers under a cloud Claude Sonnet supervisor reduced cloud input tokens by "
                        "87.4% on contract review and 91.2% on support triage. Blended monthly cost for the migrated "
                        "workflows dropped from $148,000/month to $26,400/month — a net savings of $121,600/month "
                        "(82.2% reduction) while retaining 98.4% of human-audited answer accuracy."
                    ),
                },
                {
                    "document_id": "migration-risks",
                    "title": "Reliability & Escalation Risk Assessment",
                    "text": (
                        "The primary operational risk identified during the pilot was silent citation hallucination "
                        "on ambiguous indemnification clauses when the local 14B worker produced fluent but ungrounded "
                        "paraphrases. Enabling deterministic verbatim quote checking plus targeted cloud escalation "
                        "for findings below 0.70 confidence cut ungrounded answers from 11.4% down to 0.8%, adding "
                        "only 6.2% to total cloud token volume."
                    ),
                },
            ],
        },
        {
            "id": "architecture-rfc",
            "title": "Multi-Region Event Pipeline Architecture RFC",
            "description": "2 technical RFC sections covering storage guarantees, replication lag SLAs, and migration phases.",
            "question": "What replication lag SLA is proposed, why was Kafka chosen over SQS, and what are the rollback criteria for Phase 2?",
            "documents": [
                {
                    "document_id": "rfc-042-transport",
                    "title": "RFC-042 Transport & SLA Guarantees",
                    "text": (
                        "RFC-042 proposes migrating audit event ingestion from regional Amazon SQS queues to a "
                        "multi-region Kafka MirrorMaker 2 fabric. The target cross-region replication lag SLA is "
                        "under 750 ms at p99 with zero acknowledged event loss (RPO = 0) under single-AZ failure. "
                        "Kafka was selected over SQS because consumers require deterministic 14-day replay by "
                        "partition offset and strict per-tenant ordering guarantees that SQS Standard queues cannot "
                        "provide without prohibitive FIFO throughput caps."
                    ),
                },
                {
                    "document_id": "rfc-042-rollout",
                    "title": "RFC-042 Phased Rollout & Rollback Plan",
                    "text": (
                        "Phase 1 runs dual-write shadowing for 10% of non-billing telemetry for 14 days. "
                        "Phase 2 shifts 100% of read consumers to Kafka while keeping SQS warm as a fallback sink. "
                        "Automatic rollback to SQS is triggered if any of three criteria occur during Phase 2: "
                        "(1) consumer lag exceeds 30 seconds for 3 consecutive minutes, (2) schema registry "
                        "deserialization error rate exceeds 0.05%, or (3) broker disk utilization crosses 80%."
                    ),
                },
            ],
        },
    ]

    # Attach token counts so UI renders them cleanly
    for sample in samples:
        total_tokens = 0
        for doc in sample["documents"]:
            tok = count_text_tokens(doc["text"])
            doc["tokens"] = tok
            total_tokens += tok
        sample["total_tokens"] = total_tokens
    return samples
