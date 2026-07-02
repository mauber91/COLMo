from __future__ import annotations

from pathlib import Path


class PromptLoader:
    """Load versioned prompt templates from prompts/{version}/."""

    def __init__(self, version: str = "v1", base_dir: str | Path | None = None):
        root = Path(base_dir) if base_dir else Path(__file__).resolve().parents[2]
        self.prompt_dir = root / "prompts" / version

    def load(self, name: str) -> str:
        path = self.prompt_dir / f"{name}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Prompt not found: {path}")
        return path.read_text()

    def render(self, name: str, **kwargs: str) -> str:
        template = self.load(name)
        return template.format(**kwargs)
