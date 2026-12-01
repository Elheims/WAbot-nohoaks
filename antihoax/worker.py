"""Worker: take jobs off the queue, run the pipeline, deliver replies via the outbox.

Run standalone:  python -m antihoax.worker
(or let the web app run it in a thread with INLINE_WORKER=1)
"""
import threading
import time

from antihoax import classifier, config, jobs, timpa, whatsapp
from antihoax.db import get_conn, init_db
from antihoax.ingest import run_ingest
from antihoax.log import log
from antihoax.pipeline import process_message

OUTBOX_MAX_ATTEMPTS = 5


def handle_job(job) -> None:
    started = time.time()
    with get_conn() as conn:
        wa_id = conn.execute("SELECT wa_message_id FROM messages WHERE id=?",
                             (job["message_id"],)).fetchone()["wa_message_id"]
    try:
        reply = process_message(job["message_id"])
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO outbox (message_id, to_number, body, reply_to_wa_id, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (job["message_id"], job["to_number"], reply, wa_id, time.time()),
            )
        jobs.complete(job["id"])
        log("job.done", trace_id=wa_id, job_id=job["id"],
            duration_ms=round((time.time() - started) * 1000, 1))
    except Exception as exc:
        jobs.fail(job["id"], job["attempts"], repr(exc))
        log("job.error", level=40, trace_id=wa_id, job_id=job["id"],
            attempts=job["attempts"], error=repr(exc))


def flush_outbox() -> int:
    """Send pending replies. Failures are retried on the next pass."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM outbox WHERE status='pending' ORDER BY id LIMIT 20").fetchall()
    for row in rows:
        try:
            wa_response_id = whatsapp.send_text(row["to_number"], row["body"], row["reply_to_wa_id"])
            with get_conn() as conn:
                conn.execute(
                    "UPDATE outbox SET status='sent', attempts=attempts+1, sent_at=?,"
                    " wa_response_id=?, to_number=NULL WHERE id=?",
                    (time.time(), wa_response_id, row["id"]),
                )
            log("outbox.sent", trace_id=row["reply_to_wa_id"], outbox_id=row["id"])
        except Exception as exc:
            status = "failed" if row["attempts"] + 1 >= OUTBOX_MAX_ATTEMPTS else "pending"
            with get_conn() as conn:
                conn.execute(
                    "UPDATE outbox SET status=?, attempts=attempts+1, last_error=? WHERE id=?",
                    (status, repr(exc), row["id"]),
                )
            log("outbox.error", level=40, trace_id=row["reply_to_wa_id"],
                outbox_id=row["id"], error=repr(exc))
    return len(rows)


def run_once() -> bool:
    """Process at most one job and flush the outbox. Returns True if a job ran."""
    job = jobs.claim()
    if job:
        handle_job(job)
    flush_outbox()
    return job is not None


def run_forever(stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    interval = config.settings.ingest_interval_min * 60
    last_ingest = 0.0
    last_recover = 0.0
    last_cleanup = 0.0
    log("worker.start", wa_mode=config.settings.wa_mode, matcher=config.settings.matcher)
    while not stop.is_set():
        now = time.time()
        if interval and now - last_ingest >= interval:
            last_ingest = now
            run_ingest()
            # Build/extend the index now (first run loads the model and embeds every
            # fact-check) so a user's message never waits for it.
            try:
                classifier.matcher.refresh()
                if config.settings.claim_check:
                    classifier.get_checker().probs("pemanasan", "pemanasan")  # load the NLI model
            except Exception as exc:
                log("matcher.error", level=40, error=repr(exc))
        if now - last_recover >= 60:
            last_recover = now
            jobs.recover_stuck()
        if now - last_cleanup >= 900:
            last_cleanup = now
            try:
                timpa.cleanup_old_uploads()
            except Exception as exc:
                log("timpa.cleanup_error", level=30, error=repr(exc))
        try:
            busy = run_once()
        except Exception as exc:  # keep the loop alive; the error is logged
            log("worker.error", level=40, error=repr(exc))
            busy = False
        if not busy:
            stop.wait(0.5)
    log("worker.stop")


if __name__ == "__main__":
    init_db()
    run_forever()
