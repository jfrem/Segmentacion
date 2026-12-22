"""Logging JSON de una linea por evento, con redaccion de datos sensibles.

Los mensajes de log son constantes y los datos van en `extra`, restringidos a una lista
cerrada. Una expresion regular no puede reconocer nombres de pacientes: por eso no se
confia en el texto libre y solo se aplican redacciones defensivas sobre `message`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from types import TracebackType
from typing import Any

_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)

ALLOWED_EXTRA_FIELDS: tuple[str, ...] = (
    "run_id",
    "document_id",
    "status",
    "document_type",
    "processing_time_ms",
    "stage_ms",
    "page_index",
    "total_pages",
    "pages_analyzed",
    "classifier_conf",
    "signature_conf",
    "out_of_region_count",
    "service",
    "latency_ms",
    "http_method",
    "http_route",
    "http_status",
    "error_type",
    "missing_key",
    "groups_skipped",
)

_DISPENSATION_PATTERN = re.compile(r"^[A-Z]{1,2}\d{8,14}$")
# Id ya anonimizado por la aplicacion (`doc-<10 hex>`): no se vuelve a hashear.
_ANONYMIZED_ID_PATTERN = re.compile(r"^doc-[0-9a-f]{10}$")
_SECRET_PATTERN = re.compile(r"(?i)\b(api_key|pwd|password)\s*=\s*[^\s;&,]+")
_BASE64_PATTERN = re.compile(r"[A-Za-z0-9+/]{101,}={0,2}")
_LONG_DIGITS_PATTERN = re.compile(r"\d{6,}")

_REDACTED = "[REDACTED]"
_MAX_FRAMES = 12


def set_correlation_id(value: str) -> Token[str | None]:
    return _correlation_id.set(value)


def reset_correlation_id(token: Token[str | None]) -> None:
    _correlation_id.reset(token)


def get_correlation_id() -> str | None:
    return _correlation_id.get()


def redact_message(message: str) -> str:
    """Oculta secretos, bloques base64 largos y secuencias de 6 o mas digitos."""
    message = _SECRET_PATTERN.sub(lambda m: f"{m.group(1)}={_REDACTED}", message)
    message = _BASE64_PATTERN.sub(_REDACTED, message)
    return _LONG_DIGITS_PATTERN.sub(_REDACTED, message)


def loggable_document_id(document_id: object) -> str:
    """Numero de dispensacion tal cual; cualquier otro valor, como `doc-<10 hex de SHA-256>`."""
    text = str(document_id)
    if _DISPENSATION_PATTERN.match(text) or _ANONYMIZED_ID_PATTERN.match(text):
        return text
    return "doc-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def _frames(tb: TracebackType | None) -> list[str]:
    frames: list[str] = []
    while tb is not None:
        code = tb.tb_frame.f_code
        filename = code.co_filename.replace("\\", "/").rsplit("/", 1)[-1]
        frames.append(f"{filename}:{tb.tb_lineno} {code.co_name}")
        tb = tb.tb_next
    return frames[-_MAX_FRAMES:]


class JsonRedactingFormatter(logging.Formatter):
    """Serializa cada registro como una linea JSON sin datos personales."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_message(record.getMessage()),
            "correlation_id": get_correlation_id(),
        }
        for key in ALLOWED_EXTRA_FIELDS:
            if key not in record.__dict__:
                continue
            value = record.__dict__[key]
            payload[key] = loggable_document_id(value) if key == "document_id" else value

        if record.exc_info and record.exc_info[0] is not None:
            payload.setdefault("error_type", record.exc_info[0].__name__)
            payload["frames"] = _frames(record.exc_info[2])

        return json.dumps(payload, ensure_ascii=False, default=str)


_HANDLER_MARK = "_segmentacion_json_handler"


def route_ultralytics_logging() -> None:
    """Redirige el logger `ultralytics` al logger raiz (JSON).

    Ultralytics instala al importarse su propio handler con `propagate=False`; por eso hay
    que llamarla tambien despues de importarlo (lo hacen los adaptadores YOLO).
    """
    ultralytics_logger = logging.getLogger("ultralytics")
    for existing in list(ultralytics_logger.handlers):
        ultralytics_logger.removeHandler(existing)
    ultralytics_logger.propagate = True


def configure_logging(level: str = "INFO") -> None:
    """Instala el formateador JSON en el logger raiz y en los de uvicorn."""
    formatter = JsonRedactingFormatter()
    root = logging.getLogger()
    root.setLevel(level.upper())

    # httpx/httpcore registran en INFO la URL completa (con el id del archivo de Drive).
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    route_ultralytics_logging()

    handler = next((h for h in root.handlers if getattr(h, _HANDLER_MARK, False)), None)
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        setattr(handler, _HANDLER_MARK, True)
        root.addHandler(handler)
    handler.setFormatter(formatter)

    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        for existing in uvicorn_logger.handlers:
            existing.setFormatter(formatter)

    # uvicorn.access registra la URL completa (con parametros): se desactiva.
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False
    access.disabled = True
