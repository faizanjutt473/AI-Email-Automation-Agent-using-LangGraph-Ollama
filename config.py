"""Central configuration, loaded from environment variables / the .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _get_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    ollama_model: str
    ollama_base_url: str
    temperature: float
    max_revisions: int
    dry_run: bool
    smtp_host: str
    smtp_port: int
    smtp_user: str
    smtp_password: str

    @property
    def smtp_configured(self) -> bool:
        return bool(self.smtp_user and self.smtp_password and self.smtp_host)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        temperature=_get_float("LLM_TEMPERATURE", 0.6),
        max_revisions=max(1, _get_int("MAX_REVISIONS", 5)),
        dry_run=_get_bool("DRY_RUN", False),
        smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com").strip(),
        smtp_port=_get_int("SMTP_PORT", 587),
        smtp_user=os.getenv("SMTP_USER", "").strip(),
        # Gmail app passwords are often copied with spaces; remove them.
        smtp_password=os.getenv("SMTP_PASSWORD", "").replace(" ", "").strip(),
    )
