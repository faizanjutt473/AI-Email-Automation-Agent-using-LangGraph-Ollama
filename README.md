# AI Email Automation Agent (LangGraph + Ollama)

An AI-powered email automation agent with Human-in-the-Loop approval.

## Features
- AI email generation with a local LLM (Ollama)
- Structured output with Pydantic (subject + body)
- Human-in-the-Loop (HITL) approval using LangGraph `interrupt`
- Feedback-based email regeneration
- Conditional routing (approve / regenerate / cancel / revision limit)
- Automated email sending through SMTP (with a safe dry-run mode)
- Streamlit UI

## Workflow
```
START -> generate_email -> human_review --approve--> send_email -> END
                ^               |--regenerate--+
                |               |--cancel--> END
                +---------------+
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
ollama pull llama3.2
copy .env.example .env         # then edit .env
streamlit run app.py
```

## Configuration (.env)
| Variable | Meaning |
|---|---|
| `OLLAMA_MODEL` | Ollama model name (default `llama3.2`) |
| `DRY_RUN` | `true` = never send, `false` = send real emails |
| `SMTP_USER` / `SMTP_PASSWORD` | Sender account. Gmail needs an App Password |
| `MAX_REVISIONS` | Max regenerations per email |

## Project structure
```
app.py            Streamlit UI
graph.py          LangGraph workflow and routing
generator.py      LLM call with structured output + retries
prompts.py        Prompt templates
models.py         Pydantic schemas
llm.py            Ollama setup and health check
email_sender.py   SMTP sending
config.py         Settings from .env
```
