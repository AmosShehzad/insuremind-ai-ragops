from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import Any, Optional

request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)

SENSITIVE_KEYS = {"password", "secret", "token", "api_key", "apikey", "authorization"}


def _sanitize_extra(data: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in data.items():
        if key.lower() in SENSITIVE_KEYS:
            cleaned[key] = "[REDACTED]"
        else:
            cleaned[key] = value
    return cleaned


class JsonFormatter(logging.Formatter):
    def __init__(self, service_name: str):
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        req_id = getattr(record, "request_id", None) or request_id_var.get()
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": self.service_name,
            "level": record.levelname,
            "message": record.getMessage(),
            "request_id": req_id,
        }

        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict) and extra_fields:
            payload.update(_sanitize_extra(extra_fields))

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def get_logger(service_name: str, level: Optional[str] = None) -> logging.Logger:
    logger_name = f"insuremind.{service_name}"
    logger = logging.getLogger(logger_name)
    env_level = level or os.getenv("LOG_LEVEL", "INFO")
    logger.setLevel(getattr(logging, env_level.upper(), logging.INFO))
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter(service_name=service_name))
        logger.addHandler(handler)

    return logger


def log_event(
    logger: logging.Logger,
    level: str,
    message: str,
    request_id: Optional[str] = None,
    **extra: Any,
) -> None:
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(
        message,
        extra={
            "request_id": request_id,
            "extra_fields": extra,
        },
    )
