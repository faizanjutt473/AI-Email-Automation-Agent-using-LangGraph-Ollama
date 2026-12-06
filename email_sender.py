"""SMTP email sending (Gmail-ready) with a safe dry-run mode."""
from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr

from config import get_settings

logger = logging.getLogger(__name__)


class EmailSendError(Exception):
    """Raised when an email cannot be sent. The message is safe to show to the user."""


def send_email(
    to_email: str,
    subject: str,
    body: str,
    sender_name: str | None = None,
) -> str:
    """Send an email. Returns 'sent' or 'dry_run'. Raises EmailSendError on failure."""
    settings = get_settings()

    if settings.dry_run:
        logger.info("DRY_RUN is on - email to %s was not sent.", to_email)
        return "dry_run"

    if not settings.smtp_configured:
        raise EmailSendError(
            "SMTP credentials are missing. Set SMTP_USER and SMTP_PASSWORD in the .env file."
        )

    message = EmailMessage()
    message["From"] = formataddr((sender_name or "", settings.smtp_user))
    message["To"] = to_email
    message["Subject"] = subject
    message.set_content(body)

    context = ssl.create_default_context()
    try:
        if settings.smtp_port == 465:
            with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, context=context, timeout=30) as server:
                server.login(settings.smtp_user, settings.smtp_password)
                server.send_message(message)
        else:
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                server.login(settings.smtp_user, settings.smtp_password)
                server.send_message(message)
    except smtplib.SMTPAuthenticationError as exc:
        raise EmailSendError(
            "SMTP login failed. For Gmail, use an App Password (not your normal password)."
        ) from exc
    except smtplib.SMTPRecipientsRefused as exc:
        raise EmailSendError(f"The recipient address was rejected: {to_email}") from exc
    except (smtplib.SMTPException, OSError) as exc:
        raise EmailSendError(f"Could not send the email: {exc}") from exc

    logger.info("Email sent to %s", to_email)
    return "sent"
