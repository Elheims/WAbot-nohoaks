"""Web process: WhatsApp webhook, dev chat simulator, dashboard API, metrics.

Run:  uvicorn antihoax.app:app --reload
"""
import json
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel

from antihoax import classifier, config, jobs, metrics, whatsapp
from antihoax.db import get_conn, init_db
from antihoax.ingest import run_ingest
from antihoax.log import log

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    stop = threading.Event()
    thread = None
    if config.settings.inline_worker:
        from antihoax.worker import run_forever
        thread = threading.Thread(target=run_forever, args=(stop,), daemon=True, name="worker")
        thread.start()
    yield
    stop.set()
    if thread:
        thread.join(timeout=5)


app = FastAPI(title="Anti-hoax WhatsApp bot", lifespan=lifespan)


def require_admin(x_admin_token: str | None = Header(default=None),
                  authorization: str | None = Header(default=None)) -> None:
    """Dashboard sends X-Admin-Token; Prometheus sends Authorization: Bearer <token>."""
    expected = config.settings.admin_token
    if not expected:
        return
    given = x_admin_token or (authorization or "").removeprefix("Bearer ").strip()
    if not (given and secrets.compare_digest(given, expected)):
        raise HTTPException(status_code=401, detail="admin token required")


def require_fake_mode() -> None:
    if config.settings.wa_mode != "fake":
        raise HTTPException(status_code=404)


# --- WhatsApp webhook --------------------------------------------------------

@app.get("/webhook", response_class=PlainTextResponse)
def verify_webhook(
    mode: str = Query(alias="hub.mode", default=""),
    token: str = Query(alias="hub.verify_token", default=""),
    challenge: str = Query(alias="hub.challenge", default=""),
):
    """Meta calls this once when you register the webhook URL."""
    if mode == "subscribe" and secrets.compare_digest(token, config.settings.wa_verify_token):
        return challenge
    raise HTTPException(status_code=403)


def _accept_payload(payload: dict) -> dict:
    messages, statuses = whatsapp.parse_webhook(payload)
    queued = duplicates = 0
    for msg in messages:
        if jobs.enqueue(msg) is None:
            duplicates += 1
            log("webhook.duplicate", trace_id=msg.wa_message_id)
        else:
            queued += 1
            log("webhook.queued", trace_id=msg.wa_message_id, msg_type=msg.msg_type,
                forwarded=msg.forwarded, frequently_forwarded=msg.frequently_forwarded)
    if statuses:
        with get_conn() as conn:
            for s in statuses:
                conn.execute("UPDATE outbox SET delivery_status=? WHERE wa_response_id=?",
                             (s.status, s.wa_message_id))
    return {"queued": queued, "duplicates": duplicates, "statuses": len(statuses)}


@app.post("/webhook")
async def receive_webhook(request: Request):
    """Verify, store, queue, and return 200 fast. No classification happens here."""
    raw = await request.body()
    if not whatsapp.verify_signature(raw, request.headers.get("x-hub-signature-256")):
        log("webhook.bad_signature", level=30)
        raise HTTPException(status_code=401)
    return _accept_payload(json.loads(raw))


# --- Dev simulator (fake mode only) ------------------------------------------

class SimulatedMessage(BaseModel):
    sender: str = "6281200000000"
    text: str
    forwarded: bool = False
    frequently_forwarded: bool = False


@app.post("/dev/simulate", dependencies=[Depends(require_fake_mode), Depends(require_admin)])
def simulate(msg: SimulatedMessage):
    """Build a Cloud-API-shaped payload and push it through the real webhook path."""
    wa_id = f"wamid.sim-{uuid.uuid4().hex[:16]}"
    payload = {"object": "whatsapp_business_account", "entry": [{"changes": [{"field": "messages", "value": {
        "messages": [{
            "from": msg.sender, "id": wa_id, "timestamp": str(int(time.time())), "type": "text",
            "text": {"body": msg.text},
            "context": {"forwarded": msg.forwarded, "frequently_forwarded": msg.frequently_forwarded},
        }],
    }}]}]}
    return {"wa_message_id": wa_id, **_accept_payload(payload)}


@app.get("/dev/conversation", dependencies=[Depends(require_fake_mode), Depends(require_admin)])
def conversation(sender: str = "6281200000000", limit: int = 30):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT m.id, m.wa_message_id, m.text, m.received_at, o.body reply, o.sent_at, v.label"
            " FROM messages m LEFT JOIN outbox o ON o.message_id=m.id"
            " LEFT JOIN verdicts v ON v.message_id=m.id"
            " WHERE m.sender_hash=? ORDER BY m.id DESC LIMIT ?",
            (jobs.hash_phone(sender), limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


# --- Dashboard API -------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/dashboard")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return (STATIC / "dashboard.html").read_text(encoding="utf-8")


@app.get("/api/meta", dependencies=[Depends(require_admin)])
def meta():
    strong, weak = classifier.thresholds()
    floor, same_min, bypass = classifier.claim_settings()
    return {"mode": config.settings.wa_mode, "matcher": config.settings.matcher,
            "match_weak": weak, "match_strong": strong,
            "claim_check": config.settings.claim_check, "claim_floor": floor,
            "claim_same_min": same_min, "claim_bypass": bypass}


MESSAGE_ROW_SQL = (
    "SELECT m.id, m.wa_message_id, m.msg_type, m.text, m.received_at, m.forwarded,"
    " m.frequently_forwarded,"
    " j.status job_status, j.attempts, j.last_error, j.started_at job_started_at,"
    " v.id verdict_id, v.label, v.match_score, v.risk_score, v.risk_reasons, v.cached,"
    " v.same_claim, v.opposite_claim,"
    " v.needs_review, v.reviewed_label, v.processing_ms, v.created_at verdict_at,"
    " f.title fc_title, f.url fc_url,"
    " o.status outbox_status, o.delivery_status, o.sent_at, o.body reply, o.last_error send_error"
    " FROM messages m LEFT JOIN jobs j ON j.message_id=m.id"
    " LEFT JOIN verdicts v ON v.message_id=m.id"
    " LEFT JOIN fact_checks f ON f.id=v.fact_check_id"
    " LEFT JOIN outbox o ON o.message_id=m.id"
)


@app.get("/api/overview", dependencies=[Depends(require_admin)])
def overview(range: str = Query(default="24h", pattern="^(1h|24h|7d)$")):
    window_s, _ = metrics.RANGES[range]
    m = metrics.collect(window_s)
    with get_conn() as conn:
        ingests = conn.execute("SELECT * FROM ingest_runs ORDER BY id DESC LIMIT 5").fetchall()
        last_ok = conn.execute(
            "SELECT MAX(finished_at) FROM ingest_runs WHERE error IS NULL").fetchone()[0]
    return {
        "mode": config.settings.wa_mode,
        "range": range,
        "metrics": m,
        "alerts": metrics.alerts(m),
        "series": metrics.timeseries(range),
        "ingest_runs": [dict(r) for r in ingests],
        "last_ingest_ok_at": last_ok,
    }


@app.get("/api/messages", dependencies=[Depends(require_admin)])
def list_messages(filter: str = Query(default="all"), limit: int = Query(default=50, le=200)):
    """filter: all | problems | review | <LABEL>"""
    where, args = "", []
    if filter == "problems":
        where = " WHERE j.status='failed' OR o.status='failed'"
    elif filter == "review":
        where = " WHERE v.needs_review=1 AND v.reviewed_at IS NULL"
    elif filter in metrics.LABELS:
        where, args = " WHERE v.label=?", [filter]
    with get_conn() as conn:
        rows = conn.execute(MESSAGE_ROW_SQL + where + " ORDER BY m.id DESC LIMIT ?",
                            (*args, limit)).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/messages/{message_id}", dependencies=[Depends(require_admin)])
def message_detail(message_id: int):
    with get_conn() as conn:
        row = conn.execute(MESSAGE_ROW_SQL + " WHERE m.id=?", (message_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404)
        fb = conn.execute(
            "SELECT value, created_at FROM feedback WHERE verdict_id=?", (row["verdict_id"],)).fetchall()
    return {**dict(row), "feedback": [dict(f) for f in fb]}


@app.get("/api/review-queue", dependencies=[Depends(require_admin)])
def review_queue():
    """Open reviews, most-forwarded first: a claim many people send matters more."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT v.id, v.label, v.match_score, v.risk_score, v.risk_reasons, v.created_at,"
            " v.same_claim, v.opposite_claim, m.text, m.frequently_forwarded,"
            " (SELECT COUNT(*) FROM verdicts v2 WHERE v2.text_hash=v.text_hash) senders,"
            " (SELECT MIN(created_at) FROM verdicts v2 WHERE v2.text_hash=v.text_hash) first_seen,"
            " c.id cand_id, c.title cand_title, c.label cand_label, c.url cand_url, c.body cand_body"
            " FROM verdicts v JOIN messages m ON m.id=v.message_id"
            " LEFT JOIN fact_checks c ON c.id=v.candidate_fact_check_id"
            " WHERE v.needs_review=1 AND v.reviewed_at IS NULL"
            " ORDER BY senders DESC, v.risk_score DESC, v.id DESC LIMIT 50").fetchall()
    return [dict(r) for r in rows]


class ReviewDecision(BaseModel):
    label: str  # HOAKS | MENYESATKAN | PENIPUAN | BENAR | BELUM_TERVERIFIKASI
    title: str | None = None
    url: str | None = None


@app.post("/api/review/{verdict_id}", dependencies=[Depends(require_admin)])
def review(verdict_id: int, decision: ReviewDecision):
    """Record a reviewer's decision. A decision with a source becomes a new fact-check,
    so the next person who forwards the same message gets an answer automatically."""
    now = time.time()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT v.id, m.text FROM verdicts v JOIN messages m ON m.id=v.message_id WHERE v.id=?",
            (verdict_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404)
        conn.execute("UPDATE verdicts SET reviewed_label=?, reviewed_at=? WHERE id=?",
                     (decision.label, now, verdict_id))
        added = False
        if decision.label != "BELUM_TERVERIFIKASI" and decision.url:
            conn.execute(
                "INSERT OR IGNORE INTO fact_checks (source, external_id, title, label, source_label,"
                " url, body, created_at) VALUES ('reviewer', ?, ?, ?, ?, ?, ?, ?)",
                (f"verdict-{verdict_id}", decision.title or row["text"][:120], decision.label,
                 decision.label, decision.url, row["text"], now))
            added = True
    log("review.done", verdict_id=verdict_id, label=decision.label, fact_check_added=added)
    return {"ok": True, "fact_check_added": added}


@app.post("/api/ingest", dependencies=[Depends(require_admin)])
def ingest_now():
    return run_ingest()


# --- Health & metrics ------------------------------------------------------------

@app.get("/healthz")
def healthz():
    with get_conn() as conn:
        conn.execute("SELECT 1")
    return {"ok": True, "mode": config.settings.wa_mode}


@app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_admin)])
def prometheus_metrics():
    return metrics.prometheus_text()
