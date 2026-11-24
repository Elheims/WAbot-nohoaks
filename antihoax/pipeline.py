"""What happens to one message: decide what kind it is, classify, compose the reply.

Kept free of queue/transport details so it can be tested and evaluated alone.
"""
import hashlib
import json
import time

from antihoax import classifier, config, replies
from antihoax.db import get_conn
from antihoax.log import log


def _text_hash(text: str) -> str:
    return hashlib.sha256(classifier.normalize(text).encode()).hexdigest()


# Verdicts from before this process started may come from other settings or code
# (matcher, thresholds, claim check), so the cache only reuses this run's answers.
STARTED_AT = time.time()


def _cached_verdict(conn, text_hash: str):
    since = max(time.time() - config.settings.verdict_cache_hours * 3600, STARTED_AT)
    # A verdict made before the newest fact-check arrived may now be outdated.
    return conn.execute(
        "SELECT * FROM verdicts WHERE text_hash=? AND created_at>=? AND cached=0"
        " AND created_at > (SELECT COALESCE(MAX(created_at), 0) FROM fact_checks)"
        " ORDER BY id DESC LIMIT 1",
        (text_hash, since),
    ).fetchone()


def _record_feedback(conn, message: dict, value: int) -> str:
    last = conn.execute(
        "SELECT v.id FROM verdicts v JOIN messages m ON m.id=v.message_id"
        " WHERE m.sender_hash=? AND v.id NOT IN (SELECT verdict_id FROM feedback WHERE sender_hash=?)"
        " ORDER BY v.id DESC LIMIT 1",
        (message["sender_hash"], message["sender_hash"]),
    ).fetchone()
    if not last:
        return replies.FEEDBACK_NOTHING
    conn.execute(
        "INSERT INTO feedback (verdict_id, sender_hash, value, created_at) VALUES (?, ?, ?, ?)",
        (last["id"], message["sender_hash"], value, time.time()),
    )
    return replies.FEEDBACK_THANKS


def process_message(message_id: int) -> str:
    """Classify a stored message, store the verdict, and return the reply text."""
    started = time.time()
    with get_conn() as conn:
        message = dict(conn.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone())
    trace = message["wa_message_id"]
    text = message["text"]

    if message["msg_type"] not in ("text", "image", "video", "document") or not text:
        log("pipeline.unsupported", trace_id=trace, msg_type=message["msg_type"])
        return replies.UNSUPPORTED_TEXT

    kind = classifier.message_kind(text)
    if kind in ("help", "greeting", "empty"):
        log("pipeline.help", trace_id=trace, kind=kind)
        return replies.HELP_TEXT
    if kind in ("feedback_up", "feedback_down"):
        with get_conn() as conn:
            reply = _record_feedback(conn, message, 1 if kind == "feedback_up" else -1)
        log("pipeline.feedback", trace_id=trace, kind=kind)
        return reply

    text_hash = _text_hash(text)
    with get_conn() as conn:
        cached = _cached_verdict(conn, text_hash)
        if cached:
            conn.execute(
                "INSERT INTO verdicts (message_id, text_hash, label, confidence, fact_check_id,"
                " candidate_fact_check_id, same_claim, opposite_claim, match_score, risk_score,"
                " risk_reasons, needs_review, cached, reply_text, processing_ms, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?, ?, ?)",
                (message_id, text_hash, cached["label"], cached["confidence"],
                 cached["fact_check_id"], cached["candidate_fact_check_id"],
                 cached["same_claim"], cached["opposite_claim"],
                 cached["match_score"], cached["risk_score"],
                 cached["risk_reasons"], cached["reply_text"],
                 (time.time() - started) * 1000, time.time()),
            )
            log("pipeline.cache_hit", trace_id=trace, label=cached["label"])
            return cached["reply_text"]

    t0 = time.time()
    verdict = classifier.classify(text, bool(message["forwarded"]),
                                  bool(message["frequently_forwarded"]))
    classify_ms = (time.time() - t0) * 1000
    reply = replies.verdict_reply(verdict)
    processing_ms = (time.time() - started) * 1000

    with get_conn() as conn:
        conn.execute(
            "INSERT INTO verdicts (message_id, text_hash, label, confidence, fact_check_id,"
            " candidate_fact_check_id, same_claim, opposite_claim, match_score, risk_score,"
            " risk_reasons, needs_review, cached, reply_text, processing_ms, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
            (message_id, text_hash, verdict.label, verdict.confidence,
             verdict.fact_check["id"] if verdict.fact_check else None,
             verdict.candidate["id"] if verdict.candidate else None,
             verdict.claim.entailment if verdict.claim else None,
             verdict.claim.contradiction if verdict.claim else None,
             verdict.match_score, verdict.risk, json.dumps(verdict.risk_reasons),
             int(verdict.needs_review), reply, processing_ms, time.time()),
        )
    log("pipeline.verdict", trace_id=trace, label=verdict.label,
        match_score=round(verdict.match_score, 3), risk=round(verdict.risk, 2),
        same_claim=round(verdict.claim.entailment, 2) if verdict.claim else None,
        needs_review=verdict.needs_review, classify_ms=round(classify_ms, 1),
        processing_ms=round(processing_ms, 1))
    return reply
