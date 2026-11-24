"""A small durable job queue on top of the `jobs` table.

Swap for Redis + RQ/arq later; the worker only uses enqueue/claim/complete/fail.
"""
import hashlib
import sqlite3
import time

from antihoax import config
from antihoax.db import get_conn
from antihoax.whatsapp import IncomingMessage

MAX_ATTEMPTS = 3


def hash_phone(number: str) -> str:
    return hashlib.sha256((config.settings.phone_hash_salt + number).encode()).hexdigest()[:24]


def enqueue(msg: IncomingMessage) -> int | None:
    """Store the message and queue a job for it. Returns None for duplicates
    (Meta retries webhooks, so the same message id can arrive more than once)."""
    now = time.time()
    with get_conn() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO messages (wa_message_id, sender_hash, msg_type, text, forwarded,"
                " frequently_forwarded, received_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (msg.wa_message_id, hash_phone(msg.from_number), msg.msg_type, msg.text,
                 int(msg.forwarded), int(msg.frequently_forwarded), now),
            )
        except sqlite3.IntegrityError:
            return None
        message_id = cur.lastrowid
        # The raw number lives only on the job, and is wiped once the reply is queued.
        conn.execute(
            "INSERT INTO jobs (message_id, to_number, available_at, created_at) VALUES (?, ?, ?, ?)",
            (message_id, msg.from_number, now, now),
        )
        return message_id


def claim() -> sqlite3.Row | None:
    now = time.time()
    with get_conn() as conn:
        return conn.execute(
            "UPDATE jobs SET status='running', attempts=attempts+1, started_at=?"
            " WHERE id = (SELECT id FROM jobs WHERE status='pending' AND available_at<=?"
            "             ORDER BY id LIMIT 1)"
            " RETURNING *",
            (now, now),
        ).fetchone()


def complete(job_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE jobs SET status='done', finished_at=?, to_number=NULL WHERE id=?",
            (time.time(), job_id),
        )


def fail(job_id: int, attempts: int, error: str) -> None:
    """Retry with exponential backoff, then give up after MAX_ATTEMPTS."""
    now = time.time()
    with get_conn() as conn:
        if attempts >= MAX_ATTEMPTS:
            conn.execute(
                "UPDATE jobs SET status='failed', finished_at=?, last_error=? WHERE id=?",
                (now, error, job_id),
            )
        else:
            conn.execute(
                "UPDATE jobs SET status='pending', available_at=?, last_error=? WHERE id=?",
                (now + 2 ** attempts, error, job_id),
            )


def recover_stuck(older_than_s: float = 300) -> int:
    """Put back jobs whose worker died mid-run."""
    with get_conn() as conn:
        return conn.execute(
            "UPDATE jobs SET status='pending' WHERE status='running' AND started_at < ?",
            (time.time() - older_than_s,),
        ).rowcount
