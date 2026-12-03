"""Environment loading for the host pipeline.

The writer speaks the OpenAI chat-completions shape. Nebius Token Factory is the
default. OPENAI_BASE_URL, LLM_API_KEY, and LLM_MODEL override it, which is enough
for Mistral and OpenRouter as well.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"


def load_dotenv(path: Path) -> None:
    """Fill unset variables from a .env file. Existing process values win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def _first(env: dict[str, str], names: tuple[str, ...]) -> str:
    for name in names:
        value = env.get(name, "").strip()
        if value:
            return value
    return ""


@dataclass(frozen=True)
class WriterSettings:
    base_url: str
    api_key: str
    model: str


def resolve_writer_settings(env: dict[str, str] | None = None) -> WriterSettings:
    """Resolve the chat-completions endpoint.

    URL: OPENAI_BASE_URL, then WRITER_BASE_URL, then the Nebius Token Factory URL.
    Key: LLM_API_KEY, then NEBIUS_API_KEY, then WRITER_API_KEY.
    Model: LLM_MODEL, then WRITER_MODEL.
    """
    source = env if env is not None else dict(os.environ)
    base_url = _first(source, ("OPENAI_BASE_URL", "WRITER_BASE_URL")) or NEBIUS_BASE_URL
    api_key = _first(source, ("LLM_API_KEY", "NEBIUS_API_KEY", "WRITER_API_KEY"))
    model = _first(source, ("LLM_MODEL", "WRITER_MODEL"))
    if not api_key:
        raise RuntimeError("Set LLM_API_KEY or NEBIUS_API_KEY for the question writer")
    if not model:
        raise RuntimeError("Set LLM_MODEL to the chat model id")
    return WriterSettings(base_url=base_url.rstrip("/") + "/", api_key=api_key, model=model)
