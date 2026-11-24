"""Endpoints behind the console UI."""
from fastapi.testclient import TestClient

from antihoax import worker
from antihoax.app import app
from tests.test_flow import _drain, _payload

HOAX = "Minum air garam hangat menyembuhkan demam berdarah dalam sehari, sebarkan!"


def test_overview_has_series_and_alerts(seeded):
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.1", HOAX))
        _drain()
        d = client.get("/api/overview", params={"range": "1h"}).json()
    assert d["series"]["bucket_s"] == 300
    assert len(d["series"]["buckets"]) == 12
    assert sum(b["HOAKS"] for b in d["series"]["buckets"]) == 1
    assert d["alerts"] == []


def test_overview_rejects_unknown_range():
    with TestClient(app) as client:
        assert client.get("/api/overview", params={"range": "1y"}).status_code == 422


def test_alert_when_no_fact_checks():
    with TestClient(app) as client:
        alerts = client.get("/api/overview").json()["alerts"]
    assert alerts[0]["title"] == "No fact-checks loaded"


def test_message_filters_and_detail(seeded):
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.1", HOAX))
        client.post("/webhook", json=_payload("wamid.2", "Harga cabai di pasar naik dua kali lipat minggu ini"))
        _drain()
        assert len(client.get("/api/messages").json()) == 2
        hoaks = client.get("/api/messages", params={"filter": "HOAKS"}).json()
        assert [m["wa_message_id"] for m in hoaks] == ["wamid.1"]
        detail = client.get(f"/api/messages/{hoaks[0]['id']}").json()
        assert detail["outbox_status"] == "sent" and "HOAKS" in detail["reply"]
        assert client.get("/api/messages/999").status_code == 404


def test_review_queue_ranks_by_senders_and_shows_candidate(seeded):
    spread = "AWAS!!! Air garam bikin kebal virus baru, sebarkan ke semua grup segera!!!"
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.a", "Rapat warga tentang air bersih ditunda, sebarkan ke grup RT segera!!!"))
        client.post("/webhook", json=_payload("wamid.b", spread, sender="6281"))
        client.post("/webhook", json=_payload("wamid.c", spread, sender="6282"))
        _drain()
        queue = client.get("/api/review-queue").json()
    assert queue[0]["text"] == spread and queue[0]["senders"] == 2
    assert queue[0]["cand_title"]  # closest fact-check is shown even below the match threshold


def test_failed_send_shows_in_problems(monkeypatch, seeded):
    def down(*_a, **_k):
        raise RuntimeError("WhatsApp API down")

    monkeypatch.setattr(worker.whatsapp, "send_text", down)
    monkeypatch.setattr(worker, "OUTBOX_MAX_ATTEMPTS", 1)
    with TestClient(app) as client:
        client.post("/webhook", json=_payload("wamid.x", HOAX))
        _drain()
        problems = client.get("/api/messages", params={"filter": "problems"}).json()
        alerts = client.get("/api/overview").json()["alerts"]
    assert len(problems) == 1
    assert any("could not be sent" in a["title"] for a in alerts)
