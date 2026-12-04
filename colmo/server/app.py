"""FastAPI application for COLMo Studio, REST API, SSE streaming, and OpenAI gateway."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from colmo.product.config import (
    HarnessConfig,
    demo_harness_config,
    load_harness_config,
    resolve_config_path,
    save_harness_config,
)
from colmo.product.harness import COLMoHarness, ExecutionMode
from colmo.product.ingestion import get_sample_workspaces, load_document_from_bytes
from colmo.product.providers import (
    check_cloud_credentials,
    get_provider_catalog,
    probe_local_runtimes,
)
from colmo.product.store import HarnessRunResult, RunStore, serialize_sse
from colmo.schemas import Document
from colmo.systems.adaptive_colmo import (
    AdaptivePolicy,
    OrchestrationEvent,
    count_text_tokens,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"


class DocumentInput(BaseModel):
    document_id: str | None = None
    title: str | None = None
    text: str = Field(min_length=1)


class ExecuteRequest(BaseModel):
    question: str = Field(min_length=1)
    documents: list[DocumentInput] = Field(min_length=1)
    mode: ExecutionMode | None = None
    policy: AdaptivePolicy | None = None
    persist: bool = True


def _default_compare_modes() -> list[ExecutionMode]:
    return ["adaptive", "local_only", "cloud_only"]


class CompareRequest(BaseModel):
    question: str = Field(min_length=1)
    documents: list[DocumentInput] = Field(min_length=1)
    modes: list[ExecutionMode] = Field(default_factory=_default_compare_modes)
    policy: AdaptivePolicy | None = None
    persist: bool = True


class OpenAIChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatCompletionRequest(BaseModel):
    model: str = "colmo/adaptive"
    messages: list[OpenAIChatMessage] = Field(min_length=1)
    temperature: float | None = None
    documents: list[DocumentInput] | None = None


class _ServerState:
    def __init__(
        self,
        config: HarnessConfig,
        *,
        config_path: Path | None,
        persist_config_on_update: bool,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self.persist_config_on_update = persist_config_on_update
        self.store = RunStore(config.db_path)

    def harness(self) -> COLMoHarness:
        return COLMoHarness(config=self.config, store=self.store)

    def update_config(self, new_config: HarnessConfig) -> HarnessConfig:
        self.config = new_config
        self.store = RunStore(new_config.db_path)
        if self.persist_config_on_update:
            save_harness_config(new_config, self.config_path)
        return self.config


def _normalize_doc_inputs(items: list[DocumentInput]) -> list[Document]:
    docs: list[Document] = []
    seen: set[str] = set()
    for idx, item in enumerate(items, start=1):
        base_id = (item.document_id or f"doc-{idx}").strip() or f"doc-{idx}"
        doc_id = base_id
        suffix = 2
        while doc_id in seen:
            doc_id = f"{base_id}-{suffix}"
            suffix += 1
        seen.add(doc_id)
        docs.append(
            Document(
                document_id=doc_id,
                title=item.title or doc_id,
                text=item.text,
                metadata={"tokens": count_text_tokens(item.text)},
            )
        )
    return docs


def _mode_from_openai_model(model: str) -> ExecutionMode:
    normalized = model.strip().lower()
    mapping: dict[str, ExecutionMode] = {
        "colmo/adaptive": "adaptive",
        "colmo-adaptive": "adaptive",
        "adaptive": "adaptive",
        "colmo/static": "static",
        "colmo-static": "static",
        "static": "static",
        "colmo/local": "local_only",
        "colmo/local_only": "local_only",
        "local": "local_only",
        "colmo/cloud": "cloud_only",
        "colmo/cloud_only": "cloud_only",
        "cloud": "cloud_only",
    }
    return mapping.get(normalized, "adaptive")


def _extract_task_from_openai_messages(
    req: OpenAIChatCompletionRequest,
) -> tuple[str, list[Document]]:
    if req.documents:
        user_msgs = [m.content.strip() for m in req.messages if m.role == "user" and m.content.strip()]
        question = user_msgs[-1] if user_msgs else req.messages[-1].content.strip()
        return question, _normalize_doc_inputs(req.documents)

    # Extract context messages as documents and the final user turn as the question.
    docs: list[Document] = []
    user_indices = [idx for idx, m in enumerate(req.messages) if m.role == "user"]
    question_idx = user_indices[-1] if user_indices else len(req.messages) - 1
    question = req.messages[question_idx].content.strip()

    for idx, msg in enumerate(req.messages):
        if idx == question_idx:
            continue
        text = msg.content.strip()
        if text:
            docs.append(
                Document(
                    document_id=f"msg-{idx + 1}-{msg.role}",
                    title=f"Context ({msg.role} #{idx + 1})",
                    text=text,
                    metadata={"tokens": count_text_tokens(text)},
                )
            )

    if not docs:
        # Single-message prompt: treat the body as document context and derive question
        lines = [line.strip() for line in question.splitlines() if line.strip()]
        if len(lines) >= 2:
            docs.append(
                Document(
                    document_id="context-1",
                    title="Prompt Context",
                    text=question,
                    metadata={"tokens": count_text_tokens(question)},
                )
            )
            question = lines[-1]
        else:
            docs.append(
                Document(
                    document_id="context-1",
                    title="Prompt Input",
                    text=question,
                    metadata={"tokens": count_text_tokens(question)},
                )
            )
    return question, docs


def create_app(
    *,
    config: HarnessConfig | None = None,
    config_path: str | Path | None = None,
    demo: bool = False,
    persist_config_on_update: bool = True,
) -> FastAPI:
    """Build the FastAPI app serving COLMo Studio, REST API, and OpenAI gateway."""
    resolved_path = resolve_config_path(config_path) if config_path is not None else None
    if config is not None:
        active_config = config
    elif demo:
        active_config = demo_harness_config()
    else:
        active_config = load_harness_config(config_path)

    state = _ServerState(
        active_config,
        config_path=resolved_path,
        persist_config_on_update=persist_config_on_update,
    )

    app = FastAPI(
        title="COLMo — Cloud-Orchestrated Local Model Harness",
        version="0.2.0",
        description="Orchestrate local small models with a SOTA cloud supervisor.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="COLMo Studio UI assets not found")
        return FileResponse(index_file)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.2.0",
            "cloud_provider": state.config.cloud.provider,
            "cloud_model": state.config.cloud.model,
            "local_provider": state.config.local.provider,
            "local_model": state.config.local.model,
            "default_mode": state.config.default_mode,
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return state.config.model_dump(mode="json")

    @app.put("/api/config")
    async def put_config(new_config: HarnessConfig) -> dict[str, Any]:
        updated = state.update_config(new_config)
        return updated.model_dump(mode="json")

    @app.get("/api/providers/catalog")
    async def providers_catalog() -> dict[str, Any]:
        return get_provider_catalog()

    @app.get("/api/providers/probe")
    async def providers_probe() -> dict[str, Any]:
        probes = await probe_local_runtimes(extra_base_url=state.config.local.base_url)
        return {
            "local_runtimes": [p.model_dump() for p in probes],
            "cloud_credentials": [c.model_dump() for c in check_cloud_credentials()],
        }

    @app.get("/api/samples")
    async def samples() -> dict[str, Any]:
        return {"samples": get_sample_workspaces()}

    @app.post("/api/upload")
    async def upload_files(files: Annotated[list[UploadFile], File(...)]) -> dict[str, Any]:
        parsed: list[dict[str, Any]] = []
        seen: set[str] = set()
        for upload in files:
            raw = await upload.read()
            filename = upload.filename or "document.txt"
            try:
                doc = load_document_from_bytes(filename, raw, existing_ids=seen)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            parsed.append(
                {
                    "document_id": doc.document_id,
                    "title": doc.title or doc.document_id,
                    "text": doc.text,
                    "tokens": int(doc.metadata.get("tokens", 0)),
                }
            )
        return {"documents": parsed}

    @app.post("/api/execute", response_model=HarnessRunResult)
    async def execute(request: ExecuteRequest) -> HarnessRunResult:
        docs = _normalize_doc_inputs(request.documents)
        return await state.harness().run(
            request.question,
            documents=docs,
            mode=request.mode,
            policy=request.policy,
            persist=request.persist,
        )

    @app.post("/api/execute/stream")
    async def execute_stream(request: ExecuteRequest) -> StreamingResponse:
        docs = _normalize_doc_inputs(request.documents)
        queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()

        async def on_event(ev: OrchestrationEvent) -> None:
            await queue.put(("stage", ev.model_dump(mode="json")))

        async def worker() -> None:
            try:
                result = await state.harness().run(
                    request.question,
                    documents=docs,
                    mode=request.mode,
                    policy=request.policy,
                    on_event=on_event,
                    persist=request.persist,
                )
                await queue.put(("result", result.model_dump(mode="json")))
            except Exception as exc:  # noqa: BLE001
                await queue.put(("error", {"error": f"{type(exc).__name__}: {exc}"}))
            finally:
                await queue.put(None)

        async def event_generator() -> AsyncIterator[str]:
            task = asyncio.create_task(worker())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    name, payload = item
                    yield serialize_sse(name, payload)
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/compare")
    async def compare(request: CompareRequest) -> dict[str, Any]:
        docs = _normalize_doc_inputs(request.documents)
        results = await state.harness().compare(
            request.question,
            documents=docs,
            modes=request.modes,
            policy=request.policy,
            persist=request.persist,
        )
        return {"results": [r.model_dump(mode="json") for r in results]}

    @app.get("/api/runs")
    async def list_runs(
        limit: int = Query(default=50, ge=1, le=200),
        mode: Literal["adaptive", "static", "local_only", "cloud_only"] | None = None,
    ) -> dict[str, Any]:
        runs = state.store.list_runs(limit=limit, mode=mode)
        return {"runs": [r.model_dump(mode="json") for r in runs]}

    @app.get("/api/runs/{run_id}", response_model=HarnessRunResult)
    async def get_run(run_id: str) -> HarnessRunResult:
        run = state.store.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return run

    @app.delete("/api/runs/{run_id}")
    async def delete_run(run_id: str) -> dict[str, Any]:
        deleted = state.store.delete(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return {"deleted": True, "run_id": run_id}

    @app.get("/api/analytics")
    async def analytics(
        gpu_hour_cost: float | None = Query(default=None, ge=0.0, le=50.0),
    ) -> dict[str, Any]:
        return state.store.get_analytics(gpu_hour_cost_override=gpu_hour_cost)

    # ------------------------------------------------------------------
    # OpenAI-compatible Hybrid Orchestration Gateway (/v1/models, /v1/chat/completions)
    # ------------------------------------------------------------------
    @app.get("/v1/models")
    async def openai_list_models() -> dict[str, Any]:
        now = int(time.time())
        model_ids = ["colmo/adaptive", "colmo/static", "colmo/local", "colmo/cloud"]
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "colmo",
                }
                for model_id in model_ids
            ],
        }

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(
        request: OpenAIChatCompletionRequest,
        response: Response,
    ) -> dict[str, Any]:
        mode = _mode_from_openai_model(request.model)
        question, docs = _extract_task_from_openai_messages(request)
        result = await state.harness().run(
            question,
            documents=docs,
            mode=mode,
            persist=True,
        )
        econ = result.economics
        response.headers["X-COLMo-Run-Id"] = result.run_id
        response.headers["X-COLMo-Mode"] = result.mode
        response.headers["X-COLMo-Savings-Pct"] = f"{econ.estimated_savings_pct:.1f}"
        response.headers["X-COLMo-Escalations"] = str(econ.escalations)

        content = result.answer or (f"Error: {result.error}" if result.error else "")
        prompt_tokens = econ.cloud_input_tokens + econ.local_input_tokens
        completion_tokens = econ.cloud_output_tokens + econ.local_output_tokens

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "colmo": {
                "run_id": result.run_id,
                "mode": result.mode,
                "cloud_model": result.cloud_model,
                "local_model": result.local_model,
                "citations": [c.model_dump(exclude_none=True) for c in result.citations],
                "economics": econ.model_dump(),
            },
        }

    return app
