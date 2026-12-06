"""Streamlit UI for the AI Email Automation Agent."""
from __future__ import annotations

import logging
import uuid

import streamlit as st
from langgraph.types import Command
from pydantic import ValidationError

from config import get_settings
from graph import build_graph
from llm import check_ollama
from models import LENGTHS, TONES, EmailDraft, EmailRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI Email Automation Agent", page_icon="✉️", layout="centered")
settings = get_settings()


@st.cache_resource
def get_graph():
    return build_graph()


# ----------------------------------------------------------------------------
# Session helpers
# ----------------------------------------------------------------------------
def init_session() -> None:
    st.session_state.setdefault("thread_id", None)
    st.session_state.setdefault("stage", "input")      # input | review | done
    st.session_state.setdefault("values", {})
    st.session_state.setdefault("pending", None)
    st.session_state.setdefault("flash_error", None)


def reset_session() -> None:
    st.session_state.thread_id = None
    st.session_state.stage = "input"
    st.session_state.values = {}
    st.session_state.pending = None
    st.session_state.flash_error = None


def run_graph(graph_input) -> None:
    """Run/resume the graph, then store its state and decide which screen to show."""
    graph = get_graph()
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    graph.invoke(graph_input, config)

    snapshot = graph.get_state(config)
    st.session_state.values = dict(snapshot.values)
    pending = next((task.interrupts[0].value for task in snapshot.tasks if task.interrupts), None)
    st.session_state.pending = pending
    st.session_state.stage = "review" if pending else "done"


def safe_run(graph_input, spinner_text: str) -> None:
    try:
        with st.spinner(spinner_text):
            run_graph(graph_input)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Graph execution failed")
        st.session_state.flash_error = f"Unexpected error: {exc}"
    st.rerun()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def render_sidebar() -> bool:
    ollama_ok, ollama_msg = check_ollama()
    with st.sidebar:
        st.header("System status")
        (st.success if ollama_ok else st.error)(ollama_msg)
        st.write(f"**Model:** `{settings.ollama_model}`")
        if settings.dry_run:
            st.info("Mode: **Dry-run** (emails are NOT sent)")
        else:
            st.write("Mode: **Live sending**")
            if not settings.smtp_configured:
                st.warning("SMTP credentials missing in .env")
        st.write(f"**Max regenerations:** {settings.max_revisions}")
        if st.session_state.stage != "input":
            st.button("Start a new email", on_click=reset_session)
    return ollama_ok


# ----------------------------------------------------------------------------
# Screens
# ----------------------------------------------------------------------------
def render_input(ollama_ok: bool) -> None:
    st.subheader("1. Describe the email")
    with st.form("request_form"):
        recipient_email = st.text_input("Recipient email *", placeholder="name@example.com")
        col1, col2 = st.columns(2)
        recipient_name = col1.text_input("Recipient name (optional)")
        sender_name = col2.text_input("Your name *")
        col3, col4 = st.columns(2)
        tone = col3.selectbox("Tone", TONES)
        length = col4.selectbox("Length", LENGTHS, index=1)
        purpose = st.text_area(
            "What should the email say? *",
            height=150,
            placeholder="e.g. Ask for a meeting next Tuesday to discuss the project timeline and budget.",
        )
        submitted = st.form_submit_button("Generate email", type="primary")

    if not submitted:
        return
    if not ollama_ok:
        st.error("Ollama is not ready. Check the status in the sidebar.")
        return

    try:
        request = EmailRequest(
            recipient_email=recipient_email,
            recipient_name=recipient_name,
            sender_name=sender_name,
            purpose=purpose,
            tone=tone,
            length=length,
        )
    except ValidationError as exc:
        for err in exc.errors():
            field = str(err["loc"][0]).replace("_", " ")
            st.error(f"{field}: {err['msg']}")
        return

    st.session_state.thread_id = str(uuid.uuid4())
    initial_state = {
        "request": request.model_dump(),
        "revision": 0,
        "feedback": "",
        "status": "started",
        "error": "",
    }
    safe_run(initial_state, "Generating your email with Ollama...")


def render_review() -> None:
    pending = st.session_state.pending
    draft, revision = pending["draft"], pending["revision"]
    request = pending["request"]
    thread = st.session_state.thread_id

    st.subheader(f"2. Review the draft (version {revision})")
    st.caption(f"To: {request['recipient_email']}")
    if pending.get("notice"):
        st.warning(pending["notice"])

    # Keys include the revision so new drafts show fresh text.
    subject = st.text_input("Subject", value=draft["subject"], key=f"subject_{thread}_{revision}")
    body = st.text_area("Body", value=draft["body"], height=320, key=f"body_{thread}_{revision}")
    st.text_area(
        "Feedback for regeneration (what should change?)",
        key=f"feedback_{thread}_{revision}",
        placeholder="e.g. Make it shorter and more polite. Mention that the deadline is Friday.",
    )

    can_regenerate = revision < settings.max_revisions
    col_a, col_b, col_c = st.columns(3)
    approve = col_a.button("✅ Approve & Send", type="primary", use_container_width=True)
    regenerate = col_b.button(
        "🔄 Regenerate", use_container_width=True, disabled=not can_regenerate
    )
    cancel = col_c.button("❌ Cancel", use_container_width=True)
    if not can_regenerate:
        st.caption("Regeneration limit reached. You can still edit the text and approve it.")

    if not (approve or regenerate or cancel):
        return

    if cancel:
        safe_run(Command(resume={"decision": "cancel"}), "Cancelling...")
        return

    try:
        EmailDraft(subject=subject, body=body)
    except ValidationError:
        st.error("Subject cannot be empty and the body must have at least 20 characters.")
        return

    if approve:
        safe_run(
            Command(resume={"decision": "approve", "subject": subject, "body": body}),
            "Sending email...",
        )
    else:
        feedback = st.session_state.get(f"feedback_{thread}_{revision}", "").strip()
        if not feedback:
            st.warning("Please write some feedback first, so I know what to change.")
            return
        safe_run(
            Command(
                resume={"decision": "regenerate", "feedback": feedback, "subject": subject, "body": body}
            ),
            "Regenerating email with your feedback...",
        )


def render_done() -> None:
    values = st.session_state.values
    status = values.get("status")
    error = values.get("error", "")
    draft = values.get("draft")
    request = values.get("request", {})

    st.subheader("3. Result")
    if status == "sent":
        st.success(f"Email sent to {request.get('recipient_email')} ✅")
    elif status == "dry_run":
        st.info("Dry-run mode is ON, so nothing was sent. Set DRY_RUN=false in .env to send real emails.")
    elif status == "cancelled":
        st.info("The email was cancelled. Nothing was sent.")
    elif status == "send_failed":
        st.error(f"Sending failed: {error}")
    elif status == "generation_failed":
        st.error(f"Email generation failed: {error}")
    elif status == "revision_limit_reached":
        st.warning("Maximum number of regenerations reached. Nothing was sent.")
    else:
        st.warning(f"Workflow ended with status: {status}")

    if draft:
        with st.expander("Email content", expanded=status in {"sent", "dry_run", "send_failed"}):
            st.markdown(f"**To:** {request.get('recipient_email')}")
            st.markdown(f"**Subject:** {draft['subject']}")
            st.text(draft["body"])

    st.button("✉️ Write another email", on_click=reset_session, type="primary")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    init_session()
    st.title("✉️ AI Email Automation Agent")
    st.caption("LangGraph • Ollama • Pydantic • Human-in-the-Loop approval")

    ollama_ok = render_sidebar()

    if st.session_state.flash_error:
        st.error(st.session_state.flash_error)
        st.session_state.flash_error = None

    stage = st.session_state.stage
    if stage == "review" and st.session_state.pending:
        render_review()
    elif stage == "done":
        render_done()
    else:
        render_input(ollama_ok)


main()
