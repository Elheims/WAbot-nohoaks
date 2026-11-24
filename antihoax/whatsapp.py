"""WhatsApp Cloud API: webhook parsing, signature check, and sending.

Payload reference: https://developers.facebook.com/docs/whatsapp/cloud-api/webhooks/payload-examples
"""
import hashlib
import hmac
from dataclasses import dataclass

import httpx

from antihoax import config


@dataclass
class IncomingMessage:
    wa_message_id: str
    from_number: str
    msg_type: str
    text: str | None
    forwarded: bool = False
    frequently_forwarded: bool = False


@dataclass
class StatusUpdate:
    wa_message_id: str
    status: str  # sent | delivered | read | failed


def verify_signature(raw_body: bytes, header: str | None) -> bool:
    """Check X-Hub-Signature-256. Skipped when no app secret is configured (dev)."""
    secret = config.settings.wa_app_secret
    if not secret:
        return True
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def parse_webhook(payload: dict) -> tuple[list[IncomingMessage], list[StatusUpdate]]:
    messages: list[IncomingMessage] = []
    statuses: list[StatusUpdate] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for m in value.get("messages", []):
                msg_type = m.get("type", "unknown")
                if msg_type == "text":
                    text = m.get("text", {}).get("body")
                elif msg_type in ("image", "video", "document"):
                    text = m.get(msg_type, {}).get("caption")
                else:
                    text = None
                ctx = m.get("context", {})
                messages.append(IncomingMessage(
                    wa_message_id=m["id"],
                    from_number=m["from"],
                    msg_type=msg_type,
                    text=text,
                    forwarded=bool(ctx.get("forwarded")),
                    frequently_forwarded=bool(ctx.get("frequently_forwarded")),
                ))
            for s in value.get("statuses", []):
                statuses.append(StatusUpdate(wa_message_id=s["id"], status=s.get("status", "")))
    return messages, statuses


def send_text(to_number: str, body: str, reply_to_wa_id: str | None = None) -> str:
    """Send a text message and return the WhatsApp message id. Raises on failure."""
    s = config.settings
    if s.wa_mode != "cloud":
        # Fake mode: nothing leaves the machine; the outbox row is the "sent" message.
        return f"fake-{hashlib.sha1((to_number + body).encode()).hexdigest()[:12]}"

    payload: dict = {
        "messaging_product": "whatsapp",
        "to": to_number,
        "type": "text",
        "text": {"body": body, "preview_url": False},
    }
    if reply_to_wa_id:
        payload["context"] = {"message_id": reply_to_wa_id}
    resp = httpx.post(
        f"https://graph.facebook.com/{s.wa_graph_version}/{s.wa_phone_number_id}/messages",
        headers={"Authorization": f"Bearer {s.wa_access_token}"},
        json=payload,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["messages"][0]["id"]
