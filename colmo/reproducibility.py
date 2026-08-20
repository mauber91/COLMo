"""Machine-readable provenance for experiment artifacts.

The manifest fingerprints every input needed to interpret a run. It records
configured model identities and environment-variable *names*, never secret
values. A dirty source tree is still reproducible because its source-only diff
receives a content hash alongside the parent commit.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import Field

from colmo.config import AppConfig
from colmo.harness.prompts import PromptLoader
from colmo.schemas import SchemaModel

SOURCE_PATHS = ("colmo", "scripts", "configs", "pyproject.toml", "uv.lock")


class FileFingerprint(SchemaModel):
    """Path and SHA-256 for one immutable run input."""

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SourceRevision(SchemaModel):
    """Git parent plus a hash of source changes when the tree is dirty."""

    git_commit: str | None = None
    dirty: bool
    source_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RunInputProvenance(SchemaModel):
    """Immutable inputs that must agree before checkpoint cells can be reused."""

    provenance_version: str = "colmo-run-input-provenance-v2"
    pricing_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dependency_lock_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    split_manifest_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    source: SourceRevision

    def digest_sha256(self) -> str:
        """Return a deterministic digest suitable for compact checkpoint storage."""
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class RuntimeIdentity(SchemaModel):
    python: str
    platform: str


class RunManifest(SchemaModel):
    """Inputs and runtime identity required to reconstruct an experiment."""

    manifest_version: str = "colmo-run-manifest-v1"
    created_at: datetime
    experiment_id: str
    command: str
    selected_systems: list[str]
    source: SourceRevision
    runtime: RuntimeIdentity
    inputs: dict[str, FileFingerprint]
    prompt_version: str
    prompt_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config: dict[str, object]
    served_model_identities: dict[str, list[str]] = Field(default_factory=dict)


def sha256_file(path: str | Path) -> str:
    """Hash a file without normalizing newlines or serialization."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_output(root: Path, *args: str) -> str | None:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout


def source_revision(
    root: str | Path = ".",
    *,
    package_root: str | Path | None = None,
) -> SourceRevision:
    """Fingerprint tracked and untracked source files, excluding run outputs."""
    root = Path(root).resolve()
    commit = (_git_output(root, "rev-parse", "HEAD") or "").strip() or None
    status = _git_output(
        root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        *SOURCE_PATHS,
    )
    diff = _git_output(root, "diff", "--binary", "HEAD", "--", *SOURCE_PATHS)
    digest = hashlib.sha256()
    digest.update((commit or "no-git-commit").encode("utf-8"))
    digest.update(b"\0")
    digest.update((diff or "").encode("utf-8"))
    installed_root = (
        Path(package_root).resolve()
        if package_root is not None
        else Path(__file__).resolve().parent
    )
    digest.update(b"packaged-source\0")
    for path in sorted(
        item
        for item in installed_root.rglob("*")
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc"
    ):
        digest.update(str(path.relative_to(installed_root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    untracked: list[str] = []
    for line in (status or "").splitlines():
        if line.startswith("?? "):
            untracked.append(line[3:])
    for relative in sorted(untracked):
        path = root / relative
        if path.is_file():
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return SourceRevision(
        git_commit=commit,
        dirty=bool((status or "").strip()),
        source_state_sha256=digest.hexdigest(),
    )


def build_run_input_provenance(
    *,
    pricing_path: str | Path,
    prompt_version: str,
    prompt_names: list[str],
    split_manifest_path: str | Path | None = None,
    root: str | Path = ".",
) -> RunInputProvenance:
    """Fingerprint run inputs that must remain fixed across checkpoint resume."""
    root = Path(root).resolve()
    prompts = PromptLoader(version=prompt_version)
    dependency_lock = root / "uv.lock"
    return RunInputProvenance(
        pricing_sha256=sha256_file(pricing_path),
        prompt_bundle_sha256=prompts.bundle_sha256(prompt_names),
        dependency_lock_sha256=(
            sha256_file(dependency_lock) if dependency_lock.is_file() else None
        ),
        split_manifest_sha256=(
            sha256_file(split_manifest_path) if split_manifest_path is not None else None
        ),
        source=source_revision(root),
    )


def build_run_manifest(
    *,
    config: AppConfig,
    config_path: str | Path,
    pricing_path: str | Path,
    dataset_path: str | Path,
    command: str,
    selected_systems: list[str],
    prompt_names: list[str],
    served_model_identities: dict[str, list[str]] | None = None,
    input_provenance: RunInputProvenance | None = None,
    root: str | Path = ".",
) -> RunManifest:
    """Build a manifest after a run, once provider-reported identities are known."""
    root = Path(root).resolve()
    input_paths: dict[str, Path] = {
        "config": Path(config_path),
        "pricing": Path(pricing_path),
        "dataset": Path(dataset_path),
        "dependency_lock": root / "uv.lock",
    }
    if config.data.split_manifest:
        split_path = Path(config.data.split_manifest)
        if split_path.is_file():
            input_paths["split_manifest"] = split_path
    fingerprints: dict[str, FileFingerprint] = {}
    for name, path in input_paths.items():
        resolved = path.resolve()
        try:
            display_path = str(resolved.relative_to(root))
        except ValueError:
            display_path = str(resolved)
        fingerprints[name] = FileFingerprint(
            path=display_path,
            sha256=sha256_file(resolved),
        )
    prompts = PromptLoader(version=config.experiment.prompt_version)
    prompt_bundle_sha256 = prompts.bundle_sha256(prompt_names)
    current_source = source_revision(root)
    if input_provenance is not None:
        if fingerprints["pricing"].sha256 != input_provenance.pricing_sha256:
            raise ValueError("pricing input changed after run provenance was captured")
        if fingerprints["dependency_lock"].sha256 != input_provenance.dependency_lock_sha256:
            raise ValueError("dependency lock changed after run provenance was captured")
        if prompt_bundle_sha256 != input_provenance.prompt_bundle_sha256:
            raise ValueError("prompt input changed after run provenance was captured")
        split_fingerprint = fingerprints.get("split_manifest")
        split_sha256 = split_fingerprint.sha256 if split_fingerprint is not None else None
        if split_sha256 != input_provenance.split_manifest_sha256:
            raise ValueError("split-manifest input changed after run provenance was captured")
        if current_source.source_state_sha256 != input_provenance.source.source_state_sha256:
            raise ValueError("source input changed after run provenance was captured")
        manifest_source = input_provenance.source
    else:
        manifest_source = current_source
    return RunManifest(
        created_at=datetime.now(UTC),
        experiment_id=config.experiment.experiment_id,
        command=command,
        selected_systems=selected_systems,
        source=manifest_source,
        runtime=RuntimeIdentity(python=sys.version.split()[0], platform=platform.platform()),
        inputs=fingerprints,
        prompt_version=config.experiment.prompt_version,
        prompt_bundle_sha256=prompt_bundle_sha256,
        config=config.model_dump(mode="json"),
        served_model_identities=served_model_identities or {},
    )


def write_run_manifest(manifest: RunManifest, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output
