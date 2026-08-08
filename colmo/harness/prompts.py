from __future__ import annotations

import hashlib
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path


class PromptLoader:
    """Load and fingerprint prompt templates from the installed package."""

    def __init__(self, version: str = "v1", base_dir: str | Path | None = None) -> None:
        self.version = version
        self.prompt_dir: Traversable
        if base_dir is None:
            self.prompt_dir = files("colmo").joinpath("prompts", version)
        else:
            self.prompt_dir = Path(base_dir).joinpath("prompts", version)

    def load(self, name: str) -> str:
        path = self.prompt_dir.joinpath(f"{name}.txt")
        if not path.is_file():
            raise FileNotFoundError(f"Prompt not found: {path}")
        return path.read_text(encoding="utf-8")

    def render(self, name: str, **kwargs: str) -> str:
        template = self.load(name)
        return template.format(**kwargs)

    def bundle_sha256(self, names: list[str]) -> str:
        """Hash names and bytes so prompt identity is independent of filesystem paths."""
        digest = hashlib.sha256()
        for name in sorted(names):
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(self.load(name).encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()
