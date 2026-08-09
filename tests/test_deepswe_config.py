import json
import stat
from pathlib import Path

import yaml

from benchmarks.deepswe.files import atomic_replace_text

ROOT = Path(__file__).parents[1]


def test_deepswe_lfm_smoke_is_pinned_and_single_task() -> None:
    pin = json.loads((ROOT / "configs/deepswe/benchmark.json").read_text())
    job = yaml.safe_load((ROOT / "configs/deepswe/lfm-smoke.yaml").read_text())
    model = yaml.safe_load((ROOT / "configs/deepswe/lfm-mini.yaml").read_text())

    assert len(pin["source_revision"]) == 40
    assert pin["task_count"] == 113
    assert job["n_concurrent_trials"] == 1
    assert job["datasets"] == [
        {
            "path": ".cache/deep-swe/tasks",
            "task_names": ["mashumaro-flattened-dataclass-fields"],
            "n_tasks": 1,
        }
    ]
    agent = job["agents"][0]
    assert agent["import_path"].endswith(":PipMiniSweAgent")
    assert agent["model_name"] == "hosted_vllm/lfm2.5-2.6b"
    assert agent["kwargs"]["version"] == "2.4.6"
    assert model["model"]["model_kwargs"]["api_base"].endswith(":8001/v1")
    assert model["model"]["model_kwargs"]["max_tokens"] == 4096
    assert model["agent"]["step_limit"] == 250


def test_named_tool_ablation_changes_only_tool_policy() -> None:
    baseline = yaml.safe_load((ROOT / "configs/deepswe/lfm-mini.yaml").read_text())
    ablation = yaml.safe_load(
        (ROOT / "configs/deepswe/lfm-mini-named-tool.yaml").read_text()
    )
    named_tool = ablation["model"]["model_kwargs"].pop("tool_choice")

    assert ablation == baseline
    assert named_tool == {"type": "function", "function": {"name": "bash"}}


def test_cloud_plan_pair_changes_only_agent_label_and_prompt() -> None:
    job = yaml.safe_load((ROOT / "configs/deepswe/lfm-geo-paired.yaml").read_text())
    baseline, guided = job["agents"]
    guided = dict(guided)
    guided_kwargs = dict(guided["kwargs"])

    prompt = guided_kwargs.pop("prompt_template_path")
    guided["kwargs"] = guided_kwargs
    assert guided == baseline
    assert prompt.endswith("geo-shapeindex-cloud-plan.j2")
    assert job["datasets"][0]["task_names"] == ["geo-shapeindex-serialization"]

    model = yaml.safe_load((ROOT / "configs/deepswe/lfm-mini-paired.yaml").read_text())
    assert model["agent"]["step_limit"] == 50
    assert model["model"]["model_kwargs"]["max_tokens"] == 1536


def test_staged_cloud_arm_has_sparse_bounded_checkpoints() -> None:
    job = yaml.safe_load((ROOT / "configs/deepswe/lfm-geo-staged.yaml").read_text())
    paths = job["agents"][0]["kwargs"]["phase_prompt_paths"]

    assert len(paths) == 3
    assert len(set(paths)) == 3
    assert all((ROOT / path).is_file() for path in paths)
    assert job["datasets"][0]["task_names"] == ["geo-shapeindex-serialization"]

    model = yaml.safe_load((ROOT / "configs/deepswe/lfm-mini-staged.yaml").read_text())
    assert model["agent"]["step_limit"] == 18
    assert model["model"]["model_kwargs"]["max_tokens"] == 1536


def test_staged_log_replace_does_not_require_file_write_permission(
    tmp_path: Path,
) -> None:
    target = tmp_path / "trajectory.json"
    target.write_text("old", encoding="utf-8")
    target.chmod(stat.S_IRUSR)

    atomic_replace_text(target, "new")

    assert target.read_text(encoding="utf-8") == "new"
