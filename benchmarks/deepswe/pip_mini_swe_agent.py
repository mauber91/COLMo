"""Pier adapter for running DeepSWE's x86 images on an ARM64 Docker host."""

from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path
from typing import Any, cast

from pier.agents.installed.mini_swe_agent import MiniSweAgent
from pier.models.agent.install import AgentInstallSpec, InstallStep

from benchmarks.deepswe.files import atomic_replace_text


class PipMiniSweAgent(MiniSweAgent):
    """Install mini-swe-agent without the uv binary that crashes under QEMU.

    DeepSWE currently publishes AMD64-only task images. On the ARM64 Spark,
    Pier's stock bootstrap downloads an AMD64 ``uv`` executable, which exits
    with SIGSEGV under QEMU before the model is called. The image's Python 3.12,
    pip, and venv all pass an emulation smoke test, so this adapter changes only
    the package installer. The agent implementation and execution path remain
    Pier's stock ``MiniSweAgent``.
    """

    def get_version_command(self) -> str:
        return (
            '. "$HOME/.local/bin/env"; '
            'python -c \'from importlib.metadata import version; '
            'print(version("mini-swe-agent"))\''
        )

    def install_spec(self) -> AgentInstallSpec:
        if not self._version:
            raise ValueError("PipMiniSweAgent requires a pinned version")

        spec = super().install_spec()
        packages = [f"mini-swe-agent=={self._version}", *self._install_python_packages]
        quoted_packages = " ".join(shlex.quote(package) for package in packages)
        agent_run = f"""
set -euo pipefail
venv_dir="$HOME/.local/share/mini-swe-agent-venv"
python3 -m venv "$venv_dir"
"$venv_dir/bin/python" -m pip install --disable-pip-version-check {quoted_packages}
mkdir -p "$HOME/.local/bin"
ln -sf "$venv_dir/bin/mini-swe-agent" "$HOME/.local/bin/mini-swe-agent"
cat > "$HOME/.local/bin/env" <<'ENV'
export PATH="$HOME/.local/share/mini-swe-agent-venv/bin:$HOME/.local/bin:$PATH"
ENV
. "$HOME/.local/bin/env"
mini-swe-agent --help
"""
        spec.steps[1] = InstallStep(
            user="agent",
            env={"LITELLM_LOCAL_MODEL_COST_MAP": "true"},
            run=agent_run,
        )
        spec.verification_command = self.get_version_command()
        return spec


class StagedCloudPipMiniSweAgent(PipMiniSweAgent):
    """Run a few autonomous local phases separated by sparse cloud checkpoints."""

    def __init__(self, phase_prompt_paths: list[str], *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if len(phase_prompt_paths) < 2:
            raise ValueError("staged orchestration requires at least two phases")
        self._phase_prompt_paths = [Path(path) for path in phase_prompt_paths]

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        """Give LFM fresh context at phase boundaries while retaining its worktree."""
        original_template = self._prompt_template_path
        trajectories: list[Path] = []
        text_logs: list[Path] = []
        try:
            for phase, prompt_path in enumerate(self._phase_prompt_paths, start=1):
                self._prompt_template_path = prompt_path
                await super().run(instruction, environment, context)

                trajectory = self.logs_dir / "mini-swe-agent.trajectory.json"
                phase_trajectory = self.logs_dir / f"mini-swe-agent.phase-{phase}.json"
                shutil.copy2(trajectory, phase_trajectory)
                trajectories.append(phase_trajectory)

                text_log = self.logs_dir / "mini-swe-agent.txt"
                phase_text_log = self.logs_dir / f"mini-swe-agent.phase-{phase}.txt"
                shutil.copy2(text_log, phase_text_log)
                text_logs.append(phase_text_log)
        finally:
            self._prompt_template_path = original_template

        self._merge_phase_trajectories(trajectories)
        atomic_replace_text(
            self.logs_dir / "mini-swe-agent.txt",
            "\n\n".join(path.read_text(encoding="utf-8") for path in text_logs),
        )

    def _merge_phase_trajectories(self, paths: list[Path]) -> None:
        payloads = [
            cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
            for path in paths
        ]
        combined = payloads[-1]
        combined["messages"] = [
            message
            for payload in payloads
            for message in cast(list[dict[str, Any]], payload["messages"])
        ]
        stats = [
            cast(dict[str, Any], cast(dict[str, Any], payload["info"])["model_stats"])
            for payload in payloads
        ]
        info = cast(dict[str, Any], combined["info"])
        info["model_stats"] = {
            "instance_cost": sum(float(stat.get("instance_cost", 0.0)) for stat in stats),
            "api_calls": sum(int(stat.get("api_calls", 0)) for stat in stats),
        }
        info["orchestration"] = {
            "strategy": "sparse_cloud_phase_checkpoints",
            "phase_count": len(paths),
            "phase_trajectories": [path.name for path in paths],
        }
        atomic_replace_text(
            self.logs_dir / "mini-swe-agent.trajectory.json",
            json.dumps(combined, indent=2),
        )
