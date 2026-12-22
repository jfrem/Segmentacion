"""Descarga de PDFs publicos de Google Drive en streaming (origen: legado `drive_client.py`)."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable

import httpx

from app.domain.errors import IntegrationError, InvalidInputError, PayloadTooLargeError

logger = logging.getLogger(__name__)

SERVICE = "drive"
DRIVE_FILE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{10,128}$")
DRIVE_URL = "https://drive.google.com/uc"
DRIVE_CONFIRM_URL = "https://drive.usercontent.google.com/download"
_CHUNK_SIZE = 64 * 1024


def _is_quota_exceeded_html(html: str) -> bool:
    lowered = html.lower()
    return "quota exceeded" in lowered or "too many users have viewed or downloaded" in lowered


def _is_quota_response(response: _Response) -> bool:
    if response.status_code == 429:
        return True
    if response.status_code == 200 and "text/html" in response.content_type:
        return _is_quota_exceeded_html(response.body.decode("utf-8", errors="replace"))
    return False


class _Response:
    """Respuesta ya leida (con corte por tamano)."""

    __slots__ = ("body", "content_type", "status_code")

    def __init__(self, status_code: int, content_type: str, body: bytes) -> None:
        self.status_code = status_code
        self.content_type = content_type
        self.body = body


class GoogleDrivePdfClient:
    """Implementa `DriveDownloadPort`."""

    def __init__(
        self,
        *,
        timeout: float = 25.0,
        max_attempts: int = 3,
        retry_delay_seconds: float = 0.75,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._timeout = timeout
        self._max_attempts = max(1, max_attempts)
        self._retry_delay_seconds = retry_delay_seconds
        self._sleep = sleep

    def download_pdf(self, file_id: str, max_size: int) -> bytes:
        cleaned_id = file_id.strip()
        if not DRIVE_FILE_ID_PATTERN.match(cleaned_id):
            raise InvalidInputError("Identificador de Google Drive invalido.")

        started = time.perf_counter()
        try:
            return self._download(cleaned_id, max_size)
        finally:
            logger.info(
                "drive_download_done",
                extra={
                    "service": SERVICE,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                },
            )

    def _download_attempt(
        self, http_client: httpx.Client, file_id: str, max_size: int, *, attempt: int
    ) -> _Response:
        if attempt % 2 == 0:
            upstream = self._fetch(
                http_client,
                DRIVE_CONFIRM_URL,
                {"export": "download", "id": file_id, "confirm": "t"},
                max_size,
            )
        else:
            upstream = self._fetch(
                http_client, DRIVE_URL, {"export": "download", "id": file_id}, max_size
            )

        if upstream.status_code == 200 and "text/html" in upstream.content_type:
            html = upstream.body.decode("utf-8", errors="replace")
            if _is_quota_exceeded_html(html):
                return upstream
            confirm = re.search(r'name="confirm"\s+value="([^"]+)"', html) or re.search(
                r"confirm=([0-9A-Za-z_-]+)", html
            )
            if confirm:
                params = {"export": "download", "id": file_id, "confirm": confirm.group(1)}
                uuid_match = re.search(r'name="uuid"\s+value="([^"]+)"', html)
                if uuid_match:
                    params["uuid"] = uuid_match.group(1)
                return self._fetch(http_client, DRIVE_CONFIRM_URL, params, max_size)
        return upstream

    def _download(self, file_id: str, max_size: int) -> bytes:
        upstream = _Response(500, "", b"")
        try:
            with httpx.Client(follow_redirects=True, timeout=self._timeout) as http_client:
                for attempt in range(1, self._max_attempts + 1):
                    upstream = self._download_attempt(
                        http_client, file_id, max_size, attempt=attempt
                    )
                    if not _is_quota_response(upstream):
                        break
                    if attempt < self._max_attempts:
                        logger.warning("drive_quota_retry", extra={"service": SERVICE})
                        self._sleep(self._retry_delay_seconds * attempt)
        except httpx.HTTPError as exc:
            logger.warning(
                "drive_request_failed",
                extra={"service": SERVICE, "error_type": type(exc).__name__},
                exc_info=True,
            )
            raise IntegrationError(
                "No se pudo descargar el PDF desde Google Drive.", service=SERVICE
            ) from exc

        if _is_quota_response(upstream):
            raise IntegrationError(
                "Google Drive excedio temporalmente la cuota de descarga para este archivo. "
                "Intenta nuevamente en unos segundos.",
                service=SERVICE,
            )
        if upstream.status_code >= 400:
            raise IntegrationError(
                f"Google Drive devolvio codigo {upstream.status_code} al descargar el archivo.",
                service=SERVICE,
            )
        if not upstream.body.startswith(b"%PDF-"):
            raise IntegrationError(
                "El archivo de Google Drive no es un PDF valido o requiere permisos publicos.",
                service=SERVICE,
            )
        return upstream.body

    @staticmethod
    def _fetch(
        http_client: httpx.Client, url: str, params: dict[str, str], max_size: int
    ) -> _Response:
        """GET en streaming; corta en cuanto el cuerpo supera `max_size`."""
        with http_client.stream("GET", url, params=params) as response:
            status_code = response.status_code
            content_type = response.headers.get("content-type", "").lower()
            if status_code >= 400:
                return _Response(status_code, content_type, b"")
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > max_size:
                raise _too_large()
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes(_CHUNK_SIZE):
                total += len(chunk)
                if total > max_size:
                    raise _too_large()
                chunks.append(chunk)
            return _Response(status_code, content_type, b"".join(chunks))


def _too_large() -> PayloadTooLargeError:
    return PayloadTooLargeError("El archivo de Google Drive excede el tamano maximo permitido.")
