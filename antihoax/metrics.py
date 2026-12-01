"""Metrics computed from the database at read time.

Because the queue and results live in the DB, the web process can report on
work done by any number of separate worker processes. Exposed in Prometheus
text format at /metrics and as JSON for the dashboard.
"""
import time

from antihoax.db import get_conn


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]


def collect(window_s: int = 3600) -> dict:
    since = time.time() - window_s
    with get_conn() as conn:
        q = lambda sql, *a: conn.execute(sql, a).fetchall()  # noqa: E731
        jobs = {r["status"]: r["n"] for r in q("SELECT status, COUNT(*) n FROM jobs GROUP BY status")}
        outbox = {r["status"]: r["n"] for r in q("SELECT status, COUNT(*) n FROM outbox GROUP BY status")}
        labels: dict[str, int] = {}
        for r in q("SELECT label, COUNT(*) n FROM verdicts WHERE created_at>=? GROUP BY label", since):
            labels[r["label"]] = labels.get(r["label"], 0) + r["n"]
        for r in q("SELECT verdict_label label, COUNT(*) n FROM web_checks WHERE created_at>=? GROUP BY verdict_label", since):
            labels[r["label"]] = labels.get(r["label"], 0) + r["n"]

        verdict_rows = [dict(r) for r in q(
            "SELECT cached, needs_review, processing_ms FROM verdicts WHERE created_at>=?", since)]
        web_rows = [dict(r) for r in q(
            "SELECT cached, processing_ms, total_tokens, cost_usd, vision_model FROM web_checks WHERE created_at>=?",
            since)]
        all_rows = verdict_rows + [{"cached": r["cached"], "processing_ms": r["processing_ms"]} for r in web_rows]

        e2e = [r["e2e"] for r in q(
            "SELECT (o.sent_at - m.received_at) * 1000 e2e FROM outbox o JOIN messages m ON m.id=o.message_id"
            " WHERE o.sent_at IS NOT NULL AND o.sent_at>=?", since)]
        e2e.extend(r["processing_ms"] for r in web_rows if r["processing_ms"] is not None)

        fb = {r["value"]: r["n"] for r in q(
            "SELECT value, COUNT(*) n FROM feedback WHERE created_at>=? GROUP BY value", since)}
        review_open = conn.execute(
            "SELECT COUNT(*) FROM verdicts WHERE needs_review=1 AND reviewed_at IS NULL").fetchone()[0]
        channel_pending = conn.execute(
            "SELECT COUNT(*) FROM web_checks WHERE publish_status='pending'").fetchone()[0]
        fact_checks = conn.execute("SELECT COUNT(*) FROM fact_checks").fetchone()[0]
        wa_messages = conn.execute("SELECT COUNT(*) FROM messages WHERE received_at>=?", (since,)).fetchone()[0]
        last_ingest = conn.execute(
            "SELECT * FROM ingest_runs ORDER BY id DESC LIMIT 1").fetchone()
        oldest_pending = conn.execute(
            "SELECT MIN(created_at) FROM jobs WHERE status='pending'").fetchone()[0]
        tok_all = conn.execute(
            "SELECT COALESCE(SUM(total_tokens), 0) tok, COALESCE(SUM(cost_usd), 0.0) cost,"
            " COUNT(*) calls FROM web_checks WHERE cached=0 AND vision_model IS NOT NULL"
        ).fetchone()

    total_verdicts = len(all_rows)
    processing = [r["processing_ms"] for r in all_rows if r["processing_ms"] is not None]
    vision_tokens_window = sum(int(r["total_tokens"] or 0) for r in web_rows if not r["cached"])
    vision_cost_window = sum(float(r["cost_usd"] or 0.0) for r in web_rows if not r["cached"])
    return {
        "window_s": window_s,
        "messages": wa_messages + len(web_rows),
        "web_checks": len(web_rows),
        "jobs": jobs,
        "queue_oldest_pending_s": round(time.time() - oldest_pending, 1) if oldest_pending else 0,
        "outbox": outbox,
        "verdicts_by_label": labels,
        "verdicts_total": total_verdicts,
        "cache_hit_rate": round(sum(r["cached"] for r in all_rows) / total_verdicts, 3) if total_verdicts else 0,
        "unverified_rate": round(labels.get("BELUM_TERVERIFIKASI", 0) / total_verdicts, 3) if total_verdicts else 0,
        "processing_ms_p50": round(_percentile(processing, 0.5), 1),
        "processing_ms_p95": round(_percentile(processing, 0.95), 1),
        "end_to_end_ms_p50": round(_percentile(e2e, 0.5), 1),
        "end_to_end_ms_p95": round(_percentile(e2e, 0.95), 1),
        "feedback_up": fb.get(1, 0),
        "feedback_down": fb.get(-1, 0),
        "review_queue_open": review_open,
        "channel_queue_pending": channel_pending,
        "vision_calls_total": int(tok_all["calls"] or 0),
        "vision_tokens_window": vision_tokens_window,
        "vision_cost_window_usd": round(vision_cost_window, 5),
        "vision_tokens_total": int(tok_all["tok"] or 0),
        "vision_cost_total_usd": round(float(tok_all["cost"] or 0.0), 5),
        "fact_checks_total": fact_checks,
        "last_ingest": dict(last_ingest) if last_ingest else None,
    }


RANGES = {
    # name: (window seconds, bucket seconds)
    "1h": (3600, 300),
    "24h": (86400, 3600),
    "7d": (7 * 86400, 6 * 3600),
}
LABELS = ["TIMPAAN", "FORGE", "HOAKS", "TERKAIT", "PENIPUAN", "MENYESATKAN", "BENAR", "BELUM_TERVERIFIKASI"]


def timeseries(range_name: str) -> dict:
    """Verdict counts per time bucket, by label. Buckets align to the bucket size."""
    window_s, bucket_s = RANGES[range_name]
    now = time.time()
    end = (int(now) // bucket_s + 1) * bucket_s
    start = end - window_s
    n = window_s // bucket_s
    buckets = [{"t": start + i * bucket_s, **{lbl: 0 for lbl in LABELS}} for i in range(n)]
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT label, created_at FROM verdicts WHERE created_at>=?"
            " UNION ALL"
            " SELECT verdict_label AS label, created_at FROM web_checks WHERE created_at>=?",
            (start, start),
        ).fetchall()
    for r in rows:
        i = int((r["created_at"] - start) // bucket_s)
        if 0 <= i < n and r["label"] in LABELS:
            buckets[i][r["label"]] += 1
    return {"bucket_s": bucket_s, "labels": LABELS, "buckets": buckets}


def alerts(m: dict) -> list[dict]:
    """Conditions an operator should act on, worst first. level: critical | warning."""
    out = []
    if m["fact_checks_total"] == 0:
        out.append({"level": "critical", "title": "No fact-checks loaded",
                    "detail": "Every message will come back unverified. Run an ingest from the Sources panel."})
    if m["jobs"].get("failed", 0):
        out.append({"level": "critical", "title": f"{m['jobs']['failed']} messages failed processing",
                    "detail": "They got no reply. Open them in Recent messages to see the error."})
    if m["outbox"].get("failed", 0):
        out.append({"level": "critical", "title": f"{m['outbox']['failed']} replies could not be sent",
                    "detail": "Check the WhatsApp access token and phone number ID."})
    age = m["queue_oldest_pending_s"]
    if age >= 60:
        out.append({"level": "critical", "title": f"Queue stuck for {int(age)}s",
                    "detail": "Is the worker running? Start it with: python -m antihoax.worker"})
    elif age >= 15:
        out.append({"level": "warning", "title": f"Queue backing up ({m['jobs'].get('pending', 0)} waiting)",
                    "detail": f"Oldest message has waited {int(age)}s."})
    if m["review_queue_open"] >= 10:
        out.append({"level": "warning", "title": f"{m['review_queue_open']} messages waiting for review",
                    "detail": "Reviewed messages become fact-checks, so the bot can answer them next time."})
    last = m["last_ingest"]
    if last and last.get("error"):
        out.append({"level": "warning", "title": "Last fact-check ingest failed", "detail": last["error"]})
    return out


def prometheus_text() -> str:
    m = collect()
    lines = []

    def gauge(name: str, value, help_text: str, labels: dict | None = None):
        if not any(l.startswith(f"# HELP {name} ") for l in lines):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
        lbl = ""
        if labels:
            lbl = "{" + ",".join(f'{k}="{v}"' for k, v in labels.items()) + "}"
        lines.append(f"{name}{lbl} {value}")

    for status in ("pending", "running", "done", "failed"):
        gauge("antihoax_jobs", m["jobs"].get(status, 0), "Jobs by status", {"status": status})
    gauge("antihoax_queue_oldest_pending_seconds", m["queue_oldest_pending_s"], "Age of oldest pending job")
    for status in ("pending", "sent", "failed"):
        gauge("antihoax_outbox", m["outbox"].get(status, 0), "Outbox replies by status", {"status": status})
    for label, n in m["verdicts_by_label"].items():
        gauge("antihoax_verdicts_last_hour", n, "Verdicts in the last hour by label", {"label": label})
    gauge("antihoax_cache_hit_rate", m["cache_hit_rate"], "Share of verdicts served from cache (1h)")
    gauge("antihoax_unverified_rate", m["unverified_rate"], "Share of unverified verdicts (1h)")
    gauge("antihoax_processing_ms_p95", m["processing_ms_p95"], "Pipeline time p95 (1h)")
    gauge("antihoax_end_to_end_ms_p95", m["end_to_end_ms_p95"], "Received-to-sent time p95 (1h)")
    gauge("antihoax_review_queue_open", m["review_queue_open"], "Verdicts waiting for human review")
    gauge("antihoax_fact_checks_total", m["fact_checks_total"], "Fact-checks in the database")
    gauge("antihoax_feedback", m["feedback_up"], "User feedback (1h)", {"value": "up"})
    gauge("antihoax_feedback", m["feedback_down"], "User feedback (1h)", {"value": "down"})
    return "\n".join(lines) + "\n"
