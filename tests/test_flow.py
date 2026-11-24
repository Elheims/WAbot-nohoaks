"""End-to-end: webhook -> queue -> worker -> outbox, through the real FastAPI app."""
import dataclasses
import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from antihoax import config, worker
from antihoax.app import app
from antihoax.db import get_conn


def _payload(wa_id: str, text: str, sender: str = "6281111111111") -> dict:
    return {"object": "whatsapp_business_account", "entry": [{"changes": [{"field": "messages", "value": {
        "messages": [{"from": sender, "id": wa_id, "timestamp": "0", "type": "text",
                      "text": {"body": text}, "context": {"frequently_forwarded": True}}]}}]}]}


def _drain():
    while worker.run_once():
        pass


def test_webhook_to_reply(seeded):
    with TestClient(app) as client:
        r = client.post("/webhook", json=_payload("wamid.1", "Minum air garam hangat menyembuhkan demam berdarah dalam sehari! Sebarkan"))
        assert r.json()["queued"] == 1
        # Meta retries: the same id must not be processed twice
        assert client.post("/webhook", json=_payload("wamid.1", "x")).json()["duplicates"] == 1
        _drain()

    with get_conn() as conn:
        out = conn.execute("SELECT * FROM outbox").fetchall()
        job = conn.execute("SELECT * FROM jobs").fetchone()
        msg = conn.execute("SELECT * FROM messages").fetchone()
    assert len(out) == 1
    assert out[0]["status"] == "sent"
    assert "HOAKS" in out[0]["body"]
    assert out[0]["reply_to_wa_id"] == "wamid.1"
    # phone numbers are not kept after delivery
    assert out[0]["to_number"] is None and job["to_number"] is None
    assert "6281111111111" not in msg["sender_hash"]


def test_repeat_message_is_served_from_cache(seeded):
    text = "Minum air garam hangat menyembuhkan demam berdarah dalam sehari"
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.a", text))
        client.post("/webhook", json=_payload("wamid.b", text, sender="6282222222222"))
        _drain()
        m = client.get("/api/overview").json()["metrics"]
    assert m["verdicts_total"] == 2
    assert m["cache_hit_rate"] == 0.5


def test_feedback_attaches_to_last_verdict(seeded):
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.c", "Minum air garam hangat menyembuhkan demam berdarah"))
        _drain()
        client.post("/webhook", json=_payload("wamid.d", "👍"))
        _drain()
        assert client.get("/api/overview").json()["metrics"]["feedback_up"] == 1


def test_review_creates_fact_check_used_next_time():
    text = "Gempa besar akan terjadi besok pagi jam 9 menurut ramalan, segera mengungsi dan sebarkan"
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.e", text))
        _drain()
        queue = client.get("/api/review-queue").json()
        assert len(queue) == 1
        assert queue[0]["senders"] == 1
        r = client.post(f"/api/review/{queue[0]['id']}",
                        json={"label": "HOAKS", "url": "https://example.org/gempa"})
        assert r.json()["fact_check_added"]
        client.post("/webhook", json=_payload("wamid.f", text, sender="6283333333333"))
        _drain()
    with get_conn() as conn:
        last = conn.execute("SELECT body FROM outbox ORDER BY id DESC LIMIT 1").fetchone()["body"]
    assert "HOAKS" in last and "https://example.org/gempa" in last


def test_signature_is_enforced(monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, wa_app_secret="s3cret"))
    body = json.dumps(_payload("wamid.g", "halo")).encode()
    good = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    with TestClient(app) as client:
        assert client.post("/webhook", content=body, headers={"X-Hub-Signature-256": "sha256=bad"}).status_code == 401
        assert client.post("/webhook", content=body, headers={"X-Hub-Signature-256": good}).status_code == 200


def test_webhook_verification_handshake():
    with TestClient(app) as client:
        ok = client.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": config.settings.wa_verify_token, "hub.challenge": "42"})
        assert ok.text == "42"
        assert client.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "42"}).status_code == 403


def test_admin_token_protects_api(monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, admin_token="tok"))
    with TestClient(app) as client:
        assert client.get("/api/overview").status_code == 401
        assert client.get("/api/overview", headers={"X-Admin-Token": "tok"}).status_code == 200
        assert client.get("/metrics", headers={"Authorization": "Bearer tok"}).status_code == 200


def test_failed_send_is_retried(monkeypatch, seeded):
    calls = {"n": 0}

    def flaky(*_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("WhatsApp API down")
        return "wamid.out"

    monkeypatch.setattr(worker.whatsapp, "send_text", flaky)
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.h", "Minum air garam hangat menyembuhkan demam berdarah"))
        _drain()
        worker.flush_outbox()
    with get_conn() as conn:
        row = conn.execute("SELECT status, attempts FROM outbox").fetchone()
    assert (row["status"], row["attempts"]) == ("sent", 2)
