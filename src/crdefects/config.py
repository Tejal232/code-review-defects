"""Typed runtime settings loaded from environment variables (see .env.example)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

#: Proposals kept per PR when the caller does not ask for a number. `ReviewRequest.top_k`
#: and `/review` both fall back to it, and `.env.example` documents CRD_TOP_K_FILES against it.
DEFAULT_TOP_K_FILES = 5


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file. Blank lines and #comments ignored."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values

class Settings(BaseModel):
    """All knobs the pipeline and API need. Defaults suit local Docker Compose."""

    repos_dir: str = "./data/repos"
    artifacts_dir: str = "./data/artifacts"
    holdout_cutoff: str = Field(
        "2024-06-01",
        description="Fix commits on/after this ISO date are evaluation-only.",
    )
    fp_budget_per_pr: float = 1.0
    top_k_files: int = DEFAULT_TOP_K_FILES
    embed_model: str = "microsoft/codebert-base"
    device: str = "cpu"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    ENV_MAP: ClassVar[dict[str, str]] = {
        "CRD_REPOS_DIR": "repos_dir",
        "CRD_ARTIFACTS_DIR": "artifacts_dir",
        "CRD_HOLDOUT_CUTOFF": "holdout_cutoff",
        "CRD_FP_BUDGET_PER_PR": "fp_budget_per_pr",
        "CRD_TOP_K_FILES": "top_k_files",
        "CRD_EMBED_MODEL": "embed_model",
        "CRD_DEVICE": "device",
        "CRD_API_HOST": "api_host",
        "CRD_API_PORT": "api_port",
        "CRD_LOG_LEVEL": "log_level",
    }

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        """Build from process env, falling back to a local .env file."""
        source = env if env is not None else dict(os.environ)
        if env is None:
            file_values = parse_env_file(Path(".env"))
            for key, value in file_values.items():
                source.setdefault(key, value)
        kwargs: dict[str, object] = {}
        for env_key, field_name in cls.ENV_MAP.items():
            if env_key in source and source[env_key] != "":
                kwargs[field_name] = source[env_key]
        return cls(**kwargs)
