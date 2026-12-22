"""Ciclo de vida compartido (cache, estado y carga perezosa) para modelos YOLO."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from app.domain.enums import ModelState
from app.domain.errors import ModelUnavailableError
from app.infrastructure.logging import route_ultralytics_logging

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


class _YoloModelSlot:
    """Gestiona cache por ruta, estado y carga perezosa de un modelo Ultralytics."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        service_name: str,
        missing_error: str,
        load_error: str,
        log_on_load: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self._service_name = service_name
        self._missing_error = missing_error
        self._load_error = load_error
        self._log_on_load = log_on_load
        self._load_failed = False

    @property
    def model_version(self) -> str:
        return self.model_path.stem

    def _cache_key(self) -> str:
        return str(self.model_path.resolve())

    def state(self) -> ModelState:
        """Estado actual sin provocar la carga."""
        if not self.model_path.exists():
            return ModelState.MISSING
        with _CACHE_LOCK:
            if self._cache_key() in _MODEL_CACHE:
                return ModelState.LOADED
        return ModelState.ERROR if self._load_failed else ModelState.NOT_LOADED

    def load(self) -> Any:
        if not self.model_path.exists():
            raise ModelUnavailableError(self._missing_error)
        path_key = self._cache_key()
        with _CACHE_LOCK:
            if path_key not in _MODEL_CACHE:
                try:
                    from ultralytics import YOLO

                    route_ultralytics_logging()
                    _MODEL_CACHE[path_key] = YOLO(path_key)
                    if self._log_on_load:
                        logger.info("model_loaded", extra={"service": self._service_name})
                except Exception as exc:
                    self._load_failed = True
                    logger.error(
                        "model_load_failed",
                        extra={
                            "service": self._service_name,
                            "error_type": type(exc).__name__,
                        },
                    )
                    raise ModelUnavailableError(self._load_error) from exc
            self._load_failed = False
            return _MODEL_CACHE[path_key]
