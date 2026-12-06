"""Prompt construction for first drafts and feedback-based regeneration."""
from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from models import EmailRequest

LENGTH_GUIDE = {
    "Short": "about 60-100 words",
    "Medium": "about 120-180 words",
    "Detailed": "about 200-300 words",
}

SYSTEM_PROMPT = """You are an expert professional email writer.
Write one complete email from the user's request.

Rules:
- Return only a subject line and the email body.
- The body must start with a suitable greeting (use the recipient's name when it is given) and end with a sign-off that contains the sender's name.
- Never use placeholders such as [Name], [Company] or [Date]. Use only the details provided.
- Do not invent facts, dates, prices, numbers or commitments that are not in the request.
- Plain text only. No markdown, no bullet symbols like ** or ##.
- Follow the requested tone and length."""


def _details(request: EmailRequest) -> str:
    recipient = request.recipient_name or "not provided (use a neutral greeting such as 'Hello,')"
    return (
        f"Recipient name: {recipient}\n"
        f"Recipient email: {request.recipient_email}\n"
        f"Sender name: {request.sender_name}\n"
        f"Tone: {request.tone}\n"
        f"Length: {LENGTH_GUIDE[request.length]}\n"
        f"What the email must say:\n{request.purpose}"
    )


def build_messages(
    request: EmailRequest,
    previous: dict | None = None,
    feedback: str | None = None,
) -> list[BaseMessage]:
    """Fresh draft prompt, or a rewrite prompt when a previous draft + feedback exist."""
    if previous and feedback:
        human = (
            f"{_details(request)}\n\n"
            f"Current draft:\nSubject: {previous['subject']}\n\n{previous['body']}\n\n"
            f"Reviewer feedback to apply:\n{feedback}\n\n"
            "Rewrite the email applying the feedback. "
            "Keep the parts that were not criticised."
        )
    else:
        human = f"{_details(request)}\n\nWrite the email now."
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human)]
