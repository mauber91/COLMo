from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from colmo.cli import app as cli_app
from colmo.product.config import demo_harness_config, load_harness_config, save_harness_config
from colmo.product.harness import COLMoHarness
from colmo.product.ingestion import get_sample_workspaces, load_documents_from_paths
from colmo.product.store import RunStore
from colmo.server.app import create_app


def test_harness_sdk_all_modes_compare_and_sqlite_repricing(tmp_path: Path) -> None:
    doc_file = tmp_path / "memo.md"
    doc_file.write_text(
        "# Engineering Memo\n"
        "Migrating extraction to a local Qwen-7B worker reduced cloud input tokens by 88.5% "
        "and lowered monthly inference costs from $148,000 to $26,400 while retaining 98.4% accuracy.\n",
        encoding="utf-8",
    )
    docs = load_documents_from_paths([tmp_path])
    assert len(docs) == 1
    assert docs[0].title == "memo.md"

    db_path = tmp_path / "colmo.db"
    harness = COLMoHarness.demo(db_path=db_path)

    res_adaptive = harness.run_sync(
        "What percentage of cloud input tokens were saved and what was the new monthly cost?",
        files=[doc_file],
        mode="adaptive",
    )
    assert res_adaptive.status == "completed"
    assert res_adaptive.answer
    assert len(res_adaptive.citations) >= 1

    res_static = harness.run_sync(
        "What was the new monthly cost?",
        files=[doc_file],
        mode="static",
    )
    assert res_static.status == "completed"

    res_local = harness.run_sync(
        "What was the new monthly cost?",
        files=[doc_file],
        mode="local_only",
    )
    assert res_local.status == "completed"

    res_cloud = harness.run_sync(
        "What was the new monthly cost?",
        files=[doc_file],
        mode="cloud_only",
    )
    assert res_cloud.status == "completed"

    store = RunStore(db_path)
    listed = store.list_runs(limit=10)
    assert len(listed) == 4
    fetched = store.get(res_adaptive.run_id)
    assert fetched is not None
    assert fetched.run_id == res_adaptive.run_id

    a_free_gpu = store.get_analytics(gpu_hour_cost_override=0.0)
    a_expensive_gpu = store.get_analytics(gpu_hour_cost_override=4.0)
    assert a_free_gpu["total_runs"] == 4
    assert a_expensive_gpu["total_cost_usd"] >= a_free_gpu["total_cost_usd"]

    assert store.delete(res_static.run_id) is True
    assert store.get(res_static.run_id) is None


@pytest.mark.anyio
async def test_harness_compare_runs_side_by_side(tmp_path: Path) -> None:
    harness = COLMoHarness.demo(db_path=tmp_path / "compare.db")
    results = await harness.compare(
        "What caused the latency spike?",
        texts=[
            "Deployment v2.19.4 set REDIS_POOL_MAX=0 causing p99 latency to jump to 4,820 ms.",
            "Rolling back to v2.19.3 restored p99 latency to 180 ms within 37 minutes.",
        ],
        modes=("adaptive", "local_only", "cloud_only"),
    )
    assert [r.mode for r in results] == ["adaptive", "local_only", "cloud_only"]
    assert all(r.status == "completed" for r in results)


def test_fastapi_server_rest_sse_upload_and_openai_gateway(tmp_path: Path) -> None:
    cfg = demo_harness_config(db_path=tmp_path / "server.db")
    cfg_path = tmp_path / "config.yaml"
    save_harness_config(cfg, cfg_path)
    loaded = load_harness_config(cfg_path)
    assert loaded.cloud.provider == "demo"

    api = create_app(config=cfg, config_path=cfg_path, persist_config_on_update=True)
    client = TestClient(api)

    # UI & health
    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["cloud_provider"] == "demo"

    # Catalog & samples
    catalog = client.get("/api/providers/catalog").json()
    assert len(catalog["cloud_presets"]) >= 5
    samples = client.get("/api/samples").json()["samples"]
    assert len(samples) == len(get_sample_workspaces())

    # File upload
    up = client.post(
        "/api/upload",
        files=[("files", ("notes.txt", b"Latency dropped from 4820ms to 180ms after rollback.", "text/plain"))],
    )
    assert up.status_code == 200
    uploaded_docs = up.json()["documents"]
    assert uploaded_docs[0]["title"] == "notes.txt"

    # Execute REST
    sample0 = samples[0]
    exec_resp = client.post(
        "/api/execute",
        json={
            "question": sample0["question"],
            "documents": sample0["documents"],
            "mode": "adaptive",
        },
    )
    assert exec_resp.status_code == 200
    run_data = exec_resp.json()
    assert run_data["status"] == "completed"
    assert run_data["mode"] == "adaptive"

    # Execute SSE streaming
    with client.stream(
        "POST",
        "/api/execute/stream",
        json={
            "question": sample0["question"],
            "documents": sample0["documents"],
            "mode": "adaptive",
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())
    assert "event: stage" in body
    assert "event: result" in body

    # Compare endpoint
    cmp_resp = client.post(
        "/api/compare",
        json={
            "question": sample0["question"],
            "documents": sample0["documents"],
            "modes": ["adaptive", "local_only"],
        },
    )
    assert cmp_resp.status_code == 200
    assert len(cmp_resp.json()["results"]) == 2

    # Runs & Analytics
    runs_resp = client.get("/api/runs").json()
    assert len(runs_resp["runs"]) >= 4
    single = client.get(f"/api/runs/{run_data['run_id']}").json()
    assert single["run_id"] == run_data["run_id"]
    analytics = client.get("/api/analytics?gpu_hour_cost=1.25").json()
    assert analytics["total_runs"] >= 4
    assert analytics["gpu_hour_cost_applied"] == 1.25

    # OpenAI-compatible gateway (/v1/models & /v1/chat/completions)
    models_resp = client.get("/v1/models").json()
    model_ids = {m["id"] for m in models_resp["data"]}
    assert {"colmo/adaptive", "colmo/static", "colmo/local", "colmo/cloud"}.issubset(model_ids)

    chat_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "colmo/adaptive",
            "messages": [
                {
                    "role": "system",
                    "content": "Deployment v2.19.4 set REDIS_POOL_MAX=0 and caused a 37 minute outage.",
                },
                {"role": "user", "content": "What caused the 37 minute outage?"},
            ],
        },
    )
    assert chat_resp.status_code == 200
    assert "X-COLMo-Run-Id" in chat_resp.headers
    payload = chat_resp.json()
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["content"]
    assert payload["colmo"]["mode"] == "adaptive"


def test_cli_init_run_and_history(tmp_path: Path) -> None:
    runner = CliRunner()
    cfg_path = tmp_path / "colmo.yaml"

    init_res = runner.invoke(cli_app, ["init", "--demo", "--output", str(cfg_path)])
    assert init_res.exit_code == 0, init_res.output
    assert cfg_path.exists()

    # Point db_path into tmp_path so test doesn't touch user's home DB
    cfg = load_harness_config(cfg_path)
    cfg.db_path = str(tmp_path / "cli.db")
    save_harness_config(cfg, cfg_path)

    run_res = runner.invoke(
        cli_app,
        [
            "run",
            "--config",
            str(cfg_path),
            "--sample",
            "incident-postmortem",
            "--json",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    parsed = json.loads(run_res.output)
    assert parsed["status"] == "completed"
    assert parsed["mode"] == "adaptive"

    hist_res = runner.invoke(cli_app, ["history", "--config", str(cfg_path)])
    assert hist_res.exit_code == 0, hist_res.output
    assert parsed["run_id"] in hist_res.output
