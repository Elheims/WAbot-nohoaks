"""Background worker: refreshes fact-check feeds, warms up local models, and cleans up old uploads.

Run standalone:  python -m antihoax.worker
(or let the web app run it in a thread with INLINE_WORKER=1)
"""
import threading
import time

from antihoax import classifier, config, timpa
from antihoax.db import init_db
from antihoax.ingest import run_ingest
from antihoax.log import log


def run_forever(stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    interval = config.settings.ingest_interval_min * 60
    last_ingest = 0.0
    last_cleanup = 0.0
    log("worker.start", matcher=config.settings.matcher, vision_model=config.settings.vision_model)
    while not stop.is_set():
        now = time.time()
        if interval and now - last_ingest >= interval:
            last_ingest = now
            run_ingest()
            # Build/extend the index now (first run loads the model and embeds every
            # fact-check) so a visitor's check never waits for it.
            try:
                classifier.matcher.refresh()
                if config.settings.claim_check:
                    classifier.get_checker().probs("pemanasan", "pemanasan")
            except Exception as exc:
                log("matcher.error", level=40, error=repr(exc))
        if now - last_cleanup >= 900:
            last_cleanup = now
            try:
                timpa.cleanup_old_uploads()
            except Exception as exc:
                log("timpa.cleanup_error", level=30, error=repr(exc))
        stop.wait(5.0)
    log("worker.stop")


if __name__ == "__main__":
    init_db()
    run_forever()
