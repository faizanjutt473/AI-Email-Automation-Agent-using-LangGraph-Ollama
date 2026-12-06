"""LangGraph workflow: generate -> human review (HITL) -> regenerate / send / cancel."""
from __future__ import annotations

import logging
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from config import get_settings
from email_sender import EmailSendError, send_email
from generator import generate_draft
from models import EmailDraft, EmailRequest

logger = logging.getLogger(__name__)


class EmailState(TypedDict, total=False):
    request: dict      # EmailRequest as dict
    draft: dict        # EmailDraft as dict
    feedback: str      # reviewer feedback used for regeneration
    decision: str      # approve | regenerate | cancel
    revision: int      # number of drafts generated so far
    status: str        # awaiting_review | sent | dry_run | cancelled | ...
    error: str         # last error / notice for the UI


# ----------------------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------------------
def generate_email_node(state: EmailState) -> dict:
    request = EmailRequest(**state["request"])
    previous = state.get("draft")
    feedback = state.get("feedback") or None
    revision = state.get("revision", 0)

    try:
        draft = generate_draft(request, previous=previous, feedback=feedback)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Draft generation failed")
        if previous:
            # Keep the old draft so the reviewer does not lose their work.
            return {"status": "awaiting_review", "error": f"Regeneration failed: {exc}", "feedback": ""}
        return {"status": "generation_failed", "error": str(exc)}

    return {
        "draft": draft.model_dump(),
        "revision": revision + 1,
        "status": "awaiting_review",
        "error": "",
        "feedback": "",
    }


def human_review_node(state: EmailState) -> dict:
    """Pause the graph until a human approves, asks for changes, or cancels."""
    response = interrupt(
        {
            "draft": state["draft"],
            "revision": state.get("revision", 1),
            "request": state["request"],
            "notice": state.get("error", ""),
        }
    )
    response = response or {}
    decision = response.get("decision", "cancel")

    # The reviewer may have edited the subject/body by hand; keep valid edits.
    draft = state["draft"]
    try:
        draft = EmailDraft(
            subject=response.get("subject", draft["subject"]),
            body=response.get("body", draft["body"]),
        ).model_dump()
    except ValidationError:
        logger.warning("Ignoring invalid manual edits from reviewer")

    update: dict = {"decision": decision, "draft": draft}
    if decision == "regenerate":
        update["feedback"] = (response.get("feedback") or "").strip() or "Improve the email overall."
    return update


def send_email_node(state: EmailState) -> dict:
    request, draft = state["request"], state["draft"]
    try:
        result = send_email(
            to_email=request["recipient_email"],
            subject=draft["subject"],
            body=draft["body"],
            sender_name=request.get("sender_name"),
        )
    except EmailSendError as exc:
        return {"status": "send_failed", "error": str(exc)}
    return {"status": "sent" if result == "sent" else "dry_run", "error": ""}


def cancelled_node(state: EmailState) -> dict:
    return {"status": "cancelled"}


def limit_reached_node(state: EmailState) -> dict:
    return {"status": "revision_limit_reached"}


# ----------------------------------------------------------------------------
# Conditional routing
# ----------------------------------------------------------------------------
def route_after_generate(state: EmailState) -> str:
    return "human_review" if state.get("status") == "awaiting_review" else "end"


def route_after_review(state: EmailState) -> str:
    decision = state.get("decision")
    if decision == "approve":
        return "send_email"
    if decision == "regenerate":
        if state.get("revision", 0) >= get_settings().max_revisions:
            return "limit_reached"
        return "generate_email"
    return "cancelled"


# ----------------------------------------------------------------------------
# Graph builder
# ----------------------------------------------------------------------------
def build_graph():
    builder = StateGraph(EmailState)
    builder.add_node("generate_email", generate_email_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("send_email", send_email_node)
    builder.add_node("cancelled", cancelled_node)
    builder.add_node("limit_reached", limit_reached_node)

    builder.add_edge(START, "generate_email")
    builder.add_conditional_edges(
        "generate_email",
        route_after_generate,
        {"human_review": "human_review", "end": END},
    )
    builder.add_conditional_edges(
        "human_review",
        route_after_review,
        {
            "send_email": "send_email",
            "generate_email": "generate_email",
            "cancelled": "cancelled",
            "limit_reached": "limit_reached",
        },
    )
    builder.add_edge("send_email", END)
    builder.add_edge("cancelled", END)
    builder.add_edge("limit_reached", END)

    # interrupt() needs a checkpointer to save the paused state.
    return builder.compile(checkpointer=MemorySaver())
