"""Pydantic schemas: user request and the structured email the LLM must return."""
from __future__ import annotations

import re
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

Tone = Literal["Professional", "Friendly", "Formal", "Persuasive", "Apologetic"]
Length = Literal["Short", "Medium", "Detailed"]

TONES: list[str] = list(get_args(Tone))
LENGTHS: list[str] = list(get_args(Length))

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class EmailRequest(BaseModel):
    """Everything the user tells the agent before a draft is generated."""

    model_config = ConfigDict(str_strip_whitespace=True)

    recipient_email: str
    recipient_name: str = ""
    sender_name: str = Field(min_length=1)
    purpose: str = Field(min_length=10)
    tone: Tone = "Professional"
    length: Length = "Medium"

    @field_validator("recipient_email")
    @classmethod
    def _valid_email(cls, value: str) -> str:
        if not _EMAIL_RE.match(value):
            raise ValueError("enter a valid email address, e.g. name@example.com")
        return value


class EmailDraft(BaseModel):
    """Structured output returned by the LLM."""

    model_config = ConfigDict(str_strip_whitespace=True)

    subject: str = Field(
        min_length=1, max_length=200, description="Short, clear, single-line subject"
    )
    body: str = Field(
        min_length=20,
        description="Complete email body including greeting and sign-off",
    )

    @field_validator("subject")
    @classmethod
    def _single_line(cls, value: str) -> str:
        # Newlines in a subject would break the email header.
        return " ".join(value.split())
