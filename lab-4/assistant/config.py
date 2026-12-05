"""Налаштування асистента: читаються зі змінних середовища або файлу .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "anthropic": "claude-opus-5-5",
    "offline": "cache-only",
}


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    language: str
    cache_dir: Path
    log_path: Path
    data_dir: Path


def get_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(
            f"LLM_PROVIDER='{provider}' не підтримується. Допустимі: {', '.join(DEFAULT_MODELS)}"
        )
    return Settings(
        provider=provider,
        model=os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider],
        language=os.getenv("LLM_LANGUAGE", "Ukrainian"),
        cache_dir=Path(os.getenv("LLM_CACHE_DIR", ROOT / ".llm_cache")),
        log_path=Path(os.getenv("LLM_LOG_PATH", ROOT / "logs" / "llm_calls.jsonl")),
        data_dir=Path(os.getenv("DATA_DIR", ROOT / "data")),
    )
