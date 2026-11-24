"""JSON-lines logging. Every pipeline log carries a trace_id (the WhatsApp
message id) so one message can be followed from webhook to reply."""
import json
import logging
import sys
import time

_logger = logging.getLogger("antihoax")
if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def log(event: str, level: int = logging.INFO, **fields) -> None:
    record = {"ts": round(time.time(), 3), "event": event, **fields}
    _logger.log(level, json.dumps(record, ensure_ascii=False, default=str))
