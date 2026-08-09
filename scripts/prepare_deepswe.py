"""Pin DeepSWE and fail fast on local-model or container misconfiguration."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class ServedModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    max_model_len: int


class ModelList(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: list[ServedModel]


class BenchmarkPin(BaseModel):
    name: str
    task_count: int
    source_url: str
    source_revision: str
    pier_version: str


def _get_json(url: str) -> Any:
    request = urllib.request.Request(url, headers={"Authorization": "Bearer local"})
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.load(response)


def _run(*args: str, cwd: Path | None = None) -> str:
    completed = subprocess.run(
        args,
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return completed.stdout.strip()


def _prepare_checkout(pin: BenchmarkPin, destination: Path) -> str:
    if not (destination / ".git").is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
        _run("git", "clone", pin.source_url, str(destination))
    _run("git", "fetch", "--quiet", "origin", pin.source_revision, cwd=destination)
    _run("git", "checkout", "--quiet", "--detach", pin.source_revision, cwd=destination)
    revision = _run("git", "rev-parse", "HEAD", cwd=destination)
    if revision != pin.source_revision:
        raise RuntimeError(f"DeepSWE revision mismatch: {revision} != {pin.source_revision}")
    return revision


def _check_docker() -> str:
    executable = shutil.which("docker")
    if executable is None:
        raise RuntimeError("Docker is required by Pier but is not installed")
    return _run(executable, "version", "--format", "{{.Server.Version}}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-dir", type=Path, default=Path(".cache/deep-swe"))
    parser.add_argument("--endpoint", default="http://100.82.97.34:8001")
    parser.add_argument("--model", default="lfm2.5-2.6b")
    parser.add_argument("--expected-context", type=int, default=128_000)
    parser.add_argument("--skip-docker", action="store_true")
    args = parser.parse_args()

    pin = BenchmarkPin.model_validate_json(
        Path("configs/deepswe/benchmark.json").read_text(encoding="utf-8")
    )
    models = ModelList.model_validate(_get_json(f"{args.endpoint.rstrip('/')}/v1/models"))
    served = next((model for model in models.data if model.id == args.model), None)
    if served is None:
        raise RuntimeError(f"Model {args.model!r} is not served by {args.endpoint}")
    if served.max_model_len != args.expected_context:
        raise RuntimeError(
            f"Context mismatch: server={served.max_model_len}, expected={args.expected_context}"
        )

    revision = _prepare_checkout(pin, args.benchmark_dir)
    tasks = sum(1 for path in (args.benchmark_dir / "tasks").iterdir() if path.is_dir())
    if tasks != pin.task_count:
        raise RuntimeError(f"DeepSWE task-count mismatch: {tasks} != {pin.task_count}")

    print(
        json.dumps(
            {
                "benchmark": pin.name,
                "benchmark_revision": revision,
                "docker_server": None if args.skip_docker else _check_docker(),
                "endpoint": args.endpoint,
                "max_model_len": served.max_model_len,
                "model": served.id,
                "pier_version": pin.pier_version,
                "tasks": tasks,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
