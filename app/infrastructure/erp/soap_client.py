"""Cliente SOAP minimo para GetAppDocumentos (origen: legado `soap_documentos.py`)."""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import httpx

from app.domain.errors import IntegrationError

logger = logging.getLogger(__name__)

SERVICE = "soap"
SOAP_ACTION = "MantisFiccGx6action/AGETAPPDOCUMENTOS.Execute"


class SoapDocumentClient:
    """Implementa `SoapDocumentPort`."""

    def __init__(self, endpoint: str, *, timeout: float = 20.0) -> None:
        self._endpoint = endpoint
        self._timeout = timeout

    def fetch_document_url(self, fac_nro: str, timeout: float | None = None) -> str | None:
        cleaned = fac_nro.strip()
        if not cleaned:
            return None

        envelope = (
            '<soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/" '
            'xmlns:man="MantisFiccGx6">'
            "<soapenv:Header/><soapenv:Body><man:GetAppDocumentos.Execute>"
            f"<man:Facnro>{escape(cleaned)}</man:Facnro>"
            "<man:Fuecod>DISP</man:Fuecod>"
            "<man:Opcion>1</man:Opcion>"
            "<man:Tipodocumento>M</man:Tipodocumento>"
            "</man:GetAppDocumentos.Execute></soapenv:Body></soapenv:Envelope>"
        )

        started = time.perf_counter()
        try:
            return self._call(envelope, self._phase_timeout(timeout))
        finally:
            logger.info(
                "soap_call_done",
                extra={
                    "service": SERVICE,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                },
            )

    def _phase_timeout(self, budget: float | None) -> float:
        """httpx limits connect, write and read separately: a total budget is split in three."""
        if budget is None:
            return self._timeout
        return max(0.1, min(self._timeout, budget / 3))

    def _call(self, envelope: str, timeout: float) -> str | None:
        try:
            response = httpx.post(
                self._endpoint,
                content=envelope.encode("utf-8"),
                headers={
                    "Content-Type": "text/xml; charset=utf-8",
                    "SOAPAction": SOAP_ACTION,
                },
                timeout=timeout,
            )
            response.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            logger.warning(
                "soap_request_failed",
                extra={"service": SERVICE, "error_type": type(exc).__name__},
                exc_info=True,
            )
            raise IntegrationError(
                "Error consultando el servicio SOAP.", service=SERVICE
            ) from exc

        try:
            root = ET.fromstring(response.text)
        except ET.ParseError as exc:
            raise IntegrationError(
                "Respuesta XML invalida del servicio SOAP.", service=SERVICE
            ) from exc

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag.lower() == "fault":
                raise IntegrationError("El servicio SOAP devolvio un Fault.", service=SERVICE)
            if tag == "RutaUrl" and elem.text and elem.text.strip():
                return elem.text.strip()
        return None
