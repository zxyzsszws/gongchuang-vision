"""Structured runtime logging helper.

Every log line carries the measured values and the configured thresholds together,
both in the human-readable message and as JSON fields in ``logs/*.jsonl``.
"""
import json
import logging


def _show(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    return str(value)


def log_event(logger, event, message="", **fields):
    """Log one structured event at INFO level.

    ``fields`` values are formatted into the message as ``key=value`` and also
    passed as ``extra`` so the JSONL formatter keeps them as structured data.
    """
    parts = [str(event)]
    if message:
        parts.append(str(message))
    for key, value in fields.items():
        if key.startswith("_"):
            continue
        parts.append("%s=%s" % (key, _show(value)))
    extra = {"event": str(event)}
    for key, value in fields.items():
        if key.startswith("_"):
            continue
        extra[key] = value
    logger.info(" ".join(parts), extra=extra)


def get_logger(name):
    return logging.getLogger(name)
