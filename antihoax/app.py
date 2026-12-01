"""Web process: WhatsApp webhook, dev chat simulator, dashboard API, metrics.

Run:  uvicorn antihoax.app:app --reload
"""
import json
import re
import secrets
import threading
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from antihoax import classifier, config, jobs, metrics, timpa, whatsapp
from antihoax.db import get_conn, init_db
from antihoax.ingest import run_ingest
from antihoax.log import log

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    timpa.cleanup_old_uploads()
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


# --- Anti-Timpa public web checker -------------------------------------------

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, list[float]] = defaultdict(list)
_UPLOAD_NAME_RE = re.compile(r"^[a-f0-9]{24}\.jpg$")


def _client_ip(request: Request) -> str:
    """The visitor's address. X-Forwarded-For is only trusted behind our own proxy
    (TRUST_PROXY=1), and then only its last entry, the one that proxy added: the
    entries before it are whatever the visitor sent."""
    direct = request.client.host if request.client else "unknown"
    if config.settings.trust_proxy:
        forwarded = [p.strip() for p in (request.headers.get("x-forwarded-for") or "").split(",") if p.strip()]
        if forwarded:
            return forwarded[-1]
    return direct


def _check_public_rate_limit(request: Request, bucket: str = "check", max_req: int = 20, window_s: int = 900) -> None:
    key = f"{bucket}:{_client_ip(request)}"
    now = time.time()
    cutoff = now - window_s
    with _RATE_LOCK:
        hits = [t for t in _RATE_BUCKETS[key] if t >= cutoff]
        if len(hits) >= max_req:
            _RATE_BUCKETS[key] = hits
            raise HTTPException(status_code=429, detail="Terlalu banyak permintaan. Coba lagi beberapa menit lagi.")
        hits.append(now)
        _RATE_BUCKETS[key] = hits


class PublicCheckRequest(BaseModel):
    text: str | None = None
    image_base64: str | None = None


class PublishOptInRequest(BaseModel):
    token: str  # the publish_token returned with the check result
    note: str | None = None


class ChannelStatusUpdate(BaseModel):
    status: str  # pending | published | dismissed


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/cek", response_class=HTMLResponse)
def public_checker():
    return (STATIC / "checker.html").read_text(encoding="utf-8")


@app.get("/api/public/meta")
def public_meta():
    with get_conn() as conn:
        fc_total = conn.execute("SELECT COUNT(*) FROM fact_checks").fetchone()[0]
    usage = timpa.vision_usage_today()
    return {
        "vision_configured": usage["configured"],
        "vision_remaining": usage["remaining"],
        "wa_channel_url": config.settings.wa_channel_url,
        "fact_checks_total": fc_total,
    }


def _strip_private_fields(result: dict) -> dict:
    """Public /cek responses do not expose internal upload filenames or raw model dumps."""
    return {k: v for k, v in result.items() if k not in ("image_file", "image_url", "vision_raw")}


@app.post("/api/public/check")
def public_check(payload: PublicCheckRequest, request: Request):
    _check_public_rate_limit(request)
    try:
        return _strip_private_fields(
            timpa.analyze_web_submission(text=payload.text, image_base64=payload.image_base64)
        )
    except timpa.TimpaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post("/api/public/check/{check_id}/publish")
def public_request_publish(check_id: int, body: PublishOptInRequest, request: Request):
    _check_public_rate_limit(request, bucket="publish", max_req=10)
    try:
        return _strip_private_fields(timpa.request_publish(check_id, body.note, body.token))
    except timpa.TimpaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.get("/api/uploads/{filename}", dependencies=[Depends(require_admin)])
def get_upload(filename: str):
    if not _UPLOAD_NAME_RE.match(filename):
        raise HTTPException(status_code=404)
    path = timpa.uploads_dir() / filename
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/jpeg")


# --- Dashboard API -------------------------------------------------------------

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return (STATIC / "dashboard.html").read_text(encoding="utf-8")


@app.get("/api/channel-queue", dependencies=[Depends(require_admin)])
def channel_queue(status: str = Query(default="pending", pattern="^(pending|published|dismissed|all|recent)$"),
                  limit: int = Query(default=50, le=200)):
    return {
        "items": timpa.list_channel_queue(status=status, limit=limit),
        "usage": timpa.vision_usage_today(),
    }


@app.post("/api/channel-queue/{check_id}", dependencies=[Depends(require_admin)])
def set_channel_status(check_id: int, body: ChannelStatusUpdate):
    try:
        return timpa.update_channel_status(check_id, body.status)
    except timpa.TimpaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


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
    include_web = filter == "all" or filter in metrics.LABELS
    if filter == "problems":
        where = " WHERE j.status='failed' OR o.status='failed'"
    elif filter == "review":
        where = " WHERE v.needs_review=1 AND v.reviewed_at IS NULL"
    elif filter in metrics.LABELS:
        where, args = " WHERE v.label=?", [filter]
    with get_conn() as conn:
        wa_rows = [{**dict(r), "source_kind": "whatsapp"} for r in conn.execute(
            MESSAGE_ROW_SQL + where + " ORDER BY m.id DESC LIMIT ?", (*args, limit)
        ).fetchall()]
        web_rows = []
        if include_web:
            w_where = " WHERE w.verdict_label=?" if filter in metrics.LABELS else ""
            w_args = [filter] if filter in metrics.LABELS else []
            for r in conn.execute(
                "SELECT w.*, f.title fc_title, f.url fc_url"
                " FROM web_checks w LEFT JOIN fact_checks f ON f.id=w.fact_check_id"
                + w_where + " ORDER BY w.id DESC LIMIT ?",
                (*w_args, limit),
            ).fetchall():
                web_rows.append({
                    "id": r["id"],
                    "source_kind": "web",
                    "wa_message_id": f"web.{r['id']}",
                    "msg_type": r["input_kind"],
                    "text": r["extracted_claim"] or r["input_text"] or f"({r['input_kind']})",
                    "received_at": r["created_at"],
                    "label": r["verdict_label"],
                    "match_score": r["match_score"],
                    "cached": r["cached"],
                    "outbox_status": "web",
                    "delivery_status": r["input_kind"],
                    "job_status": "done",
                    "fc_title": r["fc_title"],
                    "fc_url": r["fc_url"],
                    "total_tokens": r["total_tokens"],
                    "cost_usd": r["cost_usd"],
                })
    combined = sorted(wa_rows + web_rows, key=lambda x: x["received_at"], reverse=True)
    return combined[:limit]


@app.get("/api/web-checks/{check_id}", dependencies=[Depends(require_admin)])
def web_check_detail(check_id: int):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM web_checks WHERE id=?", (check_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404)
        return timpa._hydrate_row(conn, row)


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
