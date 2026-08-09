"""Filesystem helpers shared by DeepSWE benchmark adapters."""

from pathlib import Path


def atomic_replace_text(path: Path, content: str) -> None:
    """Replace a root-owned bind-mount file through its writable directory."""
    temporary = path.with_name(f".{path.name}.staged.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
