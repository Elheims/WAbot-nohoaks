"""Anti-Timpa web app: public image/text checker, admin console API, and metrics.

Run:  uvicorn antihoax.app:app --reload
"""
import re
import secrets
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from antihoax import classifier, config, metrics, timpa
from antihoax.db import get_conn, init_db
from antihoax.ingest import run_ingest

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


app = FastAPI(title="Anti-Timpa", lifespan=lifespan)


def require_admin(x_admin_token: str | None = Header(default=None),
                  authorization: str | None = Header(default=None)) -> None:
    """Dashboard sends X-Admin-Token; Prometheus sends Authorization: Bearer <token>."""
    expected = config.settings.admin_token
    if not expected:
        return
    given = x_admin_token or (authorization or "").removeprefix("Bearer ").strip()
    if not (given and secrets.compare_digest(given, expected)):
        raise HTTPException(status_code=401, detail="admin token required")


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


def _strip_private_fields(result: dict) -> dict:
    """Public /cek responses do not expose internal upload filenames or raw model dumps."""
    return {k: v for k, v in result.items() if k not in ("image_file", "image_url", "vision_raw")}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/cek", response_class=HTMLResponse)
def public_checker():
    return (STATIC / "checker.html").read_text(encoding="utf-8")


@app.get("/icons/icons.svg", include_in_schema=False)
def icon_sprite():
    return FileResponse(STATIC / "icons" / "icons.svg", media_type="image/svg+xml")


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


# --- Admin console API -------------------------------------------------------

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return (STATIC / "dashboard.html").read_text(encoding="utf-8")


@app.get("/api/meta", dependencies=[Depends(require_admin)])
def meta():
    strong, weak = classifier.thresholds()
    floor, same_min, bypass = classifier.claim_settings()
    return {
        "matcher": config.settings.matcher,
        "match_weak": weak,
        "match_strong": strong,
        "claim_check": config.settings.claim_check,
        "claim_floor": floor,
        "claim_same_min": same_min,
        "claim_bypass": bypass,
        "vision_model": config.settings.vision_model,
        "vision_configured": bool(config.settings.vision_api_key.strip()),
    }


@app.get("/api/overview", dependencies=[Depends(require_admin)])
def overview(range: str = Query(default="24h", pattern="^(1h|24h|7d)$")):
    window_s, _ = metrics.RANGES[range]
    m = metrics.collect(window_s)
    with get_conn() as conn:
        ingests = conn.execute("SELECT * FROM ingest_runs ORDER BY id DESC LIMIT 5").fetchall()
        last_ok = conn.execute("SELECT MAX(finished_at) FROM ingest_runs WHERE error IS NULL").fetchone()[0]
    return {
        "range": range,
        "metrics": m,
        "alerts": metrics.alerts(m),
        "series": metrics.timeseries(range),
        "ingest_runs": [dict(r) for r in ingests],
        "last_ingest_ok_at": last_ok,
    }


@app.get("/api/checks", dependencies=[Depends(require_admin)])
def list_checks(filter: str = Query(default="all"), limit: int = Query(default=50, le=200)):
    """filter: all | pending | published | <LABEL>"""
    where, args = "", []
    if filter == "pending":
        where = " WHERE w.publish_status='pending'"
    elif filter == "published":
        where = " WHERE w.publish_status='published'"
    elif filter in metrics.LABELS:
        where, args = " WHERE w.verdict_label=?", [filter]
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT w.*, f.title fc_title, f.url fc_url"
            " FROM web_checks w LEFT JOIN fact_checks f ON f.id=w.fact_check_id"
            + where + " ORDER BY w.id DESC LIMIT ?",
            (*args, limit),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "input_kind": r["input_kind"],
            "text": r["extracted_claim"] or r["input_text"] or f"({r['input_kind']})",
            "claimed_outlet": r["claimed_outlet"],
            "label": r["verdict_label"],
            "match_score": r["match_score"],
            "cached": r["cached"],
            "publish_status": r["publish_status"],
            "total_tokens": r["total_tokens"],
            "cost_usd": r["cost_usd"],
            "processing_ms": r["processing_ms"],
            "created_at": r["created_at"],
            "fc_title": r["fc_title"],
            "fc_url": r["fc_url"],
        }
        for r in rows
    ]


@app.get("/api/web-checks/{check_id}", dependencies=[Depends(require_admin)])
def web_check_detail(check_id: int):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM web_checks WHERE id=?", (check_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404)
        return timpa._hydrate_row(conn, row)


@app.get("/api/channel-queue", dependencies=[Depends(require_admin)])
def channel_queue(
    status: str = Query(default="pending", pattern="^(pending|published|dismissed|all|recent)$"),
    limit: int = Query(default=50, le=200),
):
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


@app.post("/api/cache/clear", dependencies=[Depends(require_admin)])
def clear_cache():
    return timpa.clear_verdict_cache()


@app.post("/api/ingest", dependencies=[Depends(require_admin)])
def ingest_now():
    return run_ingest()


# --- Health & metrics --------------------------------------------------------

@app.get("/healthz")
def healthz():
    with get_conn() as conn:
        conn.execute("SELECT 1")
    return {"ok": True}


@app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_admin)])
def prometheus_metrics():
    return metrics.prometheus_text()
