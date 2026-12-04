"""Metrics computed from SQLite at read time.

Exposed in Prometheus text format at /metrics and as JSON for the admin console.
"""
import time

from antihoax.db import get_conn

RANGES = {
    # name: (window seconds, bucket seconds)
    "1h": (3600, 300),
    "24h": (86400, 3600),
    "7d": (7 * 86400, 6 * 3600),
}
LABELS = ["TIMPAAN", "FORGE", "HOAKS", "TERKAIT", "PENIPUAN", "MENYESATKAN", "BENAR", "DIBERITAKAN",
          "BELUM_TERVERIFIKASI"]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]


def collect(window_s: int = 3600) -> dict:
    since = time.time() - window_s
    with get_conn() as conn:
        q = lambda sql, *a: conn.execute(sql, a).fetchall()  # noqa: E731
        labels = {
            r["label"]: r["n"]
            for r in q(
                "SELECT verdict_label label, COUNT(*) n FROM web_checks WHERE created_at>=? GROUP BY verdict_label",
                since,
            )
        }
        web_rows = [
            dict(r)
            for r in q(
                "SELECT cached, processing_ms, total_tokens, cost_usd, vision_model"
                " FROM web_checks WHERE created_at>=?",
                since,
            )
        ]
        channel_pending = conn.execute(
            "SELECT COUNT(*) FROM web_checks WHERE publish_status='pending'"
        ).fetchone()[0]
        fact_checks = conn.execute("SELECT COUNT(*) FROM fact_checks").fetchone()[0]
        last_ingest = conn.execute("SELECT * FROM ingest_runs ORDER BY id DESC LIMIT 1").fetchone()
        tok_all = conn.execute(
            "SELECT COALESCE(SUM(total_tokens), 0) tok, COALESCE(SUM(cost_usd), 0.0) cost,"
            " COUNT(*) calls FROM web_checks WHERE cached=0 AND vision_model IS NOT NULL"
        ).fetchone()

    total = len(web_rows)
    processing = [r["processing_ms"] for r in web_rows if r["processing_ms"] is not None]
    vision_tokens_window = sum(int(r["total_tokens"] or 0) for r in web_rows if not r["cached"])
    vision_cost_window = sum(float(r["cost_usd"] or 0.0) for r in web_rows if not r["cached"])
    return {
        "window_s": window_s,
        "checks": total,
        "verdicts_by_label": labels,
        "verdicts_total": total,
        "cache_hit_rate": round(sum(r["cached"] for r in web_rows) / total, 3) if total else 0,
        "unverified_rate": round(labels.get("BELUM_TERVERIFIKASI", 0) / total, 3) if total else 0,
        "processing_ms_p50": round(_percentile(processing, 0.5), 1),
        "processing_ms_p95": round(_percentile(processing, 0.95), 1),
        "channel_queue_pending": channel_pending,
        "vision_calls_total": int(tok_all["calls"] or 0),
        "vision_tokens_window": vision_tokens_window,
        "vision_cost_window_usd": round(vision_cost_window, 5),
        "vision_tokens_total": int(tok_all["tok"] or 0),
        "vision_cost_total_usd": round(float(tok_all["cost"] or 0.0), 5),
        "fact_checks_total": fact_checks,
        "last_ingest": dict(last_ingest) if last_ingest else None,
    }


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
            "SELECT verdict_label AS label, created_at FROM web_checks WHERE created_at>=?",
            (start,),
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
                    "detail": "Run an ingest from the Fact-check sources panel."})
    if m["channel_queue_pending"] >= 10:
        out.append({"level": "warning", "title": f"{m['channel_queue_pending']} findings waiting for Channel WA",
                    "detail": "Open the Channel WA tab to review and publish them."})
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

    for label, n in m["verdicts_by_label"].items():
        gauge("antitimpa_checks_last_hour", n, "Web checks in the last hour by label", {"label": label})
    gauge("antitimpa_cache_hit_rate", m["cache_hit_rate"], "Share of checks served from cache (1h)")
    gauge("antitimpa_unverified_rate", m["unverified_rate"], "Share of unverified checks (1h)")
    gauge("antitimpa_processing_ms_p95", m["processing_ms_p95"], "Check latency p95 (1h)")
    gauge("antitimpa_channel_queue_pending", m["channel_queue_pending"], "Findings waiting for Channel WA")
    gauge("antitimpa_vision_calls_total", m["vision_calls_total"], "Total paid Vision API calls")
    gauge("antitimpa_vision_tokens_total", m["vision_tokens_total"], "Total Vision API tokens used")
    gauge("antitimpa_fact_checks_total", m["fact_checks_total"], "Fact-checks in the database")
    return "\n".join(lines) + "\n"
