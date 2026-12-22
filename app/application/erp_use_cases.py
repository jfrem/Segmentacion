"""ERP query grouping and signature registration independent of HTTP/SQL."""

import base64
import logging
import re
import time
from collections.abc import Callable, Iterable

from app.application.ports import ErpRepositoryPort, ErpRow, SoapDocumentPort
from app.domain.errors import IntegrationError, InvalidInputError, RecordNotFoundError

logger = logging.getLogger(__name__)
_SOAP_GAVE_UP = "Servicio SOAP no disponible: plazo agotado."
_FACTURAS_SKIPPED = "No se consultaron las facturas: el registro no tiene {key}."
_MAX_SIGNATURE_BYTES = 2 * 1024 * 1024
_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")
_AUDIT_USER = re.compile(r"[\w .@-]{1,50}")


def _is_timeout(exc: BaseException) -> bool:
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, TimeoutError) or "Timeout" in type(cause).__name__:
            return True
        cause = cause.__cause__
    return False


def _key_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def clean_required(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise InvalidInputError(f"El parámetro {field_name} no puede estar vacío.")
    return cleaned


class QueryDispensacionUseCase:
    def __init__(
        self,
        repository: ErpRepositoryPort,
        soap: SoapDocumentPort,
        *,
        soap_deadline_seconds: float = 30.0,
        release_repository: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.repository = repository
        self.soap = soap
        self._soap_deadline_seconds = soap_deadline_seconds
        # Called once all SQL reads are done, so the caller can close the connection.
        self._release_repository = release_repository
        self._clock = clock

    def adjuntos(self, dis_det_nro: str) -> list[ErpRow]:
        return self.repository.get_adjuntos(clean_required(dis_det_nro, "DisDetNro"))

    def facturas(self, dis_id: str, dis_det_id: int) -> list[ErpRow]:
        return self.repository.get_facturas(clean_required(dis_id, "DisId"), dis_det_id)

    def completa(self, dis_det_nro: str) -> list[ErpRow]:
        number = clean_required(dis_det_nro, "DisDetNro")
        grouped: dict[tuple[str, int | None], ErpRow] = {}
        for row in self.adjuntos(number):
            # Normalize the key: CHAR columns pad with spaces, so 'DIS2' and 'DIS2 ' are one
            # dispensation and must not run the same invoice query twice. NULL, '' and blanks
            # share one group whose DisId is reported as None, whatever the row order.
            dis_id = _key_text(row["DisId"])
            key = dis_id, row["DisDetId"]
            entry = grouped.setdefault(
                key,
                {
                    "DisId": dis_id or None,
                    "DisDetId": key[1],
                    "adjuntos": [],
                    "facturas": [],
                },
            )
            entry["adjuntos"].append(
                {k: v for k, v in row.items() if k not in {"DisId", "DisDetId"}}
            )
        # Everything from SQL first, so the connection is not held during the slow SOAP calls.
        pending: list[tuple[ErpRow, ErpRow, str]] = []
        skipped: dict[str, int] = {}
        for (dis_id, dis_det_id), entry in grouped.items():
            # Keys come from SQL itself, so no request validation; but a NULL or blank key is a
            # data problem: keep the attachments, skip the lookup (never query 'None' or NULL,
            # which silently returns nothing) and flag the group so an empty `facturas` list is
            # not mistaken for a dispensation without invoices.
            missing = [
                name
                for name, absent in (("DisId", not dis_id), ("DisDetId", dis_det_id is None))
                if absent
            ]
            if missing:
                for name in missing:  # a group lacking both keys counts under each of them
                    skipped[name] = skipped.get(name, 0) + 1
                entry["FacturasError"] = _FACTURAS_SKIPPED.format(key=" ni ".join(missing))
                continue
            for row in self.repository.get_facturas(dis_id, dis_det_id):
                factura = {k: v for k, v in row.items() if k not in {"DisId", "DisDetId"}}
                pending.append((entry, factura, str(factura.get("FacNro") or "").strip()))
        # One warning per missing column (at most two) with how many groups it affected, so an
        # alert on `missing_key == "DisId"` matches and the size of the problem is visible.
        for missing_key, groups_skipped in sorted(skipped.items()):
            logger.warning(
                "invoice_lookup_skipped_missing_key",
                extra={
                    "missing_key": missing_key,
                    "groups_skipped": groups_skipped,
                    "document_id": number,
                },
            )
        if self._release_repository is not None:
            self._release_repository()
        cache = self._fetch_documents(dict.fromkeys(n for _, _, n in pending if n))
        for entry, factura, fac_nro in pending:
            info = cache[fac_nro] if fac_nro else {"DocumentoUrl": None}
            entry["facturas"].append({**factura, **info})
        return list(grouped.values())

    def _fetch_documents(self, numbers: Iterable[str]) -> dict[str, ErpRow]:
        """One SOAP query per invoice under a total deadline; stops after the first timeout."""
        cache: dict[str, ErpRow] = {}
        deadline = self._clock() + self._soap_deadline_seconds
        give_up = False
        for number in numbers:
            remaining = deadline - self._clock()
            if give_up or remaining <= 0:
                give_up = True
                cache[number] = {"DocumentoUrl": None, "DocumentoError": _SOAP_GAVE_UP}
                continue
            try:
                # The call gets only what is left, so the total deadline holds mid-call too.
                url = self.soap.fetch_document_url(number, timeout=remaining)
                cache[number] = {"DocumentoUrl": url}
            except IntegrationError as exc:
                logger.warning(
                    "invoice_document_unavailable",
                    extra={"service": "soap", "error_type": type(exc).__name__},
                )
                cache[number] = {"DocumentoUrl": None, "DocumentoError": exc.detail}
                give_up = _is_timeout(exc)
        return cache


class RegisterSignatureInErpUseCase:
    def __init__(self, repository: ErpRepositoryPort) -> None:
        self.repository = repository

    def execute(
        self,
        dis_id: str,
        dis_det_id: int,
        dis_det_fac_fac_sec: str,
        firma_base64: str,
        usuario: str = "UserIA",
    ) -> ErpRow:
        dis_id = clean_required(dis_id, "DisId")
        dis_det_fac_fac_sec = clean_required(dis_det_fac_fac_sec, "DisDetFacFacSec")
        usuario = clean_required(usuario, "DisDetFirUsuCre")
        if not _AUDIT_USER.fullmatch(usuario):
            raise InvalidInputError("DisDetFirUsuCre contiene caracteres no permitidos.")
        raw = firma_base64.strip()
        clean = raw.split(",", 1)[-1] if raw.lower().startswith("data:") else raw
        # Reject before decoding: Base64 is 4/3 of the bytes, so a huge string never gets decoded.
        if len(clean) > _MAX_SIGNATURE_BYTES * 4 // 3 + 4:
            raise InvalidInputError("DisDetFirLong excede el tamaño máximo permitido.")
        try:
            blob = base64.b64decode(clean, validate=True)
        except ValueError as exc:
            raise InvalidInputError("DisDetFirLong no contiene Base64 válido.") from exc
        if not blob:
            raise InvalidInputError("DisDetFirLong no puede estar vacío.")
        if len(blob) > _MAX_SIGNATURE_BYTES:
            raise InvalidInputError("DisDetFirLong excede el tamaño máximo permitido.")
        if not blob.startswith(_IMAGE_MAGIC):
            raise InvalidInputError("DisDetFirLong debe ser una imagen PNG o JPEG.")
        updated = self.repository.update_firma(
            dis_id, dis_det_id, dis_det_fac_fac_sec, clean, blob, usuario
        )
        # pyodbc reports -1 when the count is suppressed (NOCOUNT/triggers): not a success.
        if updated <= 0:
            raise RecordNotFoundError("Registro no encontrado en DispensacionFacturaDetalle.")
        return {
            "updated": updated,
            "DisId": dis_id,
            "DisDetId": dis_det_id,
            "DisDetFacFacSec": dis_det_fac_fac_sec,
        }
