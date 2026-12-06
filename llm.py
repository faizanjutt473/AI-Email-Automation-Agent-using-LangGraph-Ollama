"""Ollama LLM factory and a lightweight health check."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from functools import lru_cache

from langchain_ollama import ChatOllama

from config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    settings = get_settings()
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
    )


def check_ollama() -> tuple[bool, str]:
    """Return (is_ready, human_readable_message). Never raises."""
    settings = get_settings()
    url = settings.ollama_base_url.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            data = json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False, "Ollama is not running. Start the Ollama app (or run `ollama serve`)."

    installed = {model.get("name", "") for model in data.get("models", [])}
    wanted = settings.ollama_model
    candidates = {wanted} if ":" in wanted else {wanted, f"{wanted}:latest"}
    if installed.isdisjoint(candidates):
        return False, f"Model '{wanted}' is not installed. Run: ollama pull {wanted}"
    return True, f"Ollama is running and model '{wanted}' is ready."
