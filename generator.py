"""LLM call that produces a validated EmailDraft (structured output with retries)."""
from __future__ import annotations

import logging

from llm import get_llm
from models import EmailDraft, EmailRequest
from prompts import build_messages

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


def generate_draft(
    request: EmailRequest,
    previous: dict | None = None,
    feedback: str | None = None,
) -> EmailDraft:
    structured_llm = get_llm().with_structured_output(EmailDraft)
    messages = build_messages(request, previous=previous, feedback=feedback)

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = structured_llm.invoke(messages)
            if isinstance(result, EmailDraft):
                return result
            if isinstance(result, dict):
                return EmailDraft(**result)
            raise ValueError("The model returned an empty or unreadable response.")
        except Exception as exc:  # noqa: BLE001 - retry on any model/parsing error
            last_error = exc
            logger.warning("Draft generation attempt %d/%d failed: %s", attempt, MAX_ATTEMPTS, exc)

    raise RuntimeError(
        f"Could not generate a valid email after {MAX_ATTEMPTS} attempts. "
        f"Last error: {str(last_error)[:300]}"
    )
