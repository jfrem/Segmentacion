"""Acceso a SQL Server para el ERP: conexion por peticion y consultas parametrizadas.

Origen: legado `app/services/erp_db.py` y el SQL de `erp_dispensacion.py`. Esta capa no importa
`app.settings`: recibe la configuracion por constructor (`SqlServerConfig`).
"""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import pyodbc

from app.application.ports import ErpRow
from app.domain.errors import IntegrationConfigError, IntegrationError

logger = logging.getLogger(__name__)

SERVICE = "sqlserver"

ADJUNTOS_QUERY = """
SELECT a.DisId, a.DisDetId, a.AdjDisNom, a.AdjDisDoc, a.AdjDisDocUrl
FROM AdjuntosDispensacion a WITH (NOLOCK)
INNER JOIN DispensacionDetalleServicio dd WITH (NOLOCK)
    ON dd.DisId = a.DisId AND dd.DisDetId = a.DisDetId
WHERE a.AdjDisDocId = 1 AND dd.DisDetNro = ?
""".strip()

FACTURAS_QUERY = """
SELECT
    fr.DisId,
    fr.DisDetId,
    DisDetFacFacSec,
    f.FacNro,
    CASE WHEN LEN(fr.DisDetFirLong) = 0 THEN 'N' ELSE 'S' END Firma,
    fr.DisDetFirFecCre,
    fr.DisDetFirUsuCre
FROM DispensacionFacturaDetalle fr WITH (NOLOCK)
INNER JOIN factura f WITH (NOLOCK)
    ON f.FacSec = fr.DisDetFacFacSec
WHERE fr.DisId = ? AND fr.DisDetId = ?
ORDER BY f.FacNro
""".strip()

UPDATE_FIRMA_QUERY = """
UPDATE DispensacionFacturaDetalle
SET
    DisDetFirLong = ?,
    DisDetFirBlob = ?,
    DisDetFirUsuCre = ?,
    DisDetFirFecCre = GETDATE()
WHERE DisId = ? AND DisDetId = ? AND DisDetFacFacSec = ?
""".strip()


@dataclass(frozen=True, slots=True)
class SqlServerConfig:
    """Datos de conexion. La contrasena no aparece en `repr`."""

    server: str
    database: str
    user: str
    password: str = field(repr=False)
    port: int = 1433
    driver: str = "ODBC Driver 18 for SQL Server"
    encrypt: str = "yes"
    trust_server_certificate: str = "yes"
    timeout: int = 10


def _escape_braced(value: str) -> str:
    """Escapa '}' dentro de un valor entre llaves de una cadena ODBC."""
    return value.replace("}", "}}")


def build_connection_string(config: SqlServerConfig) -> str:
    """Construye la cadena ODBC. Lanza IntegrationConfigError si faltan datos."""
    required = (
        ("DB_SERVER", config.server.strip()),
        ("DB_DATABASE", config.database.strip()),
        ("DB_USER", config.user.strip()),
        ("DB_PASSWORD", config.password),
    )
    missing = [name for name, value in required if not value]
    if missing:
        raise IntegrationConfigError(
            f"Faltan variables de entorno en .env: {', '.join(missing)}"
        )

    server = config.server.strip()
    if config.port and "," not in server and "\\" not in server:
        server = f"{server},{config.port}"

    return (
        f"DRIVER={{{_escape_braced(config.driver.strip())}}};"
        f"SERVER={{{_escape_braced(server)}}};"
        f"DATABASE={{{_escape_braced(config.database.strip())}}};"
        f"UID={{{_escape_braced(config.user.strip())}}};"
        f"PWD={{{_escape_braced(config.password)}}};"
        f"Encrypt={config.encrypt.strip()};"
        f"TrustServerCertificate={config.trust_server_certificate.strip()}"
    )


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def open_connection(config: SqlServerConfig) -> pyodbc.Connection:
    """Abre una conexion nueva. El llamador la cierra.

    Lanza IntegrationConfigError (faltan datos) o IntegrationError (fallo de conexion).
    """
    connection_string = build_connection_string(config)
    started = time.perf_counter()
    try:
        connection = pyodbc.connect(connection_string, timeout=config.timeout)
        # `timeout` de connect() solo limita la conexion; el limite por consulta es este.
        connection.timeout = config.timeout
    except pyodbc.Error as exc:
        logger.error(
            "sqlserver_connect_failed",
            extra={
                "service": SERVICE,
                "latency_ms": _elapsed_ms(started),
                "error_type": type(exc).__name__,
            },
            exc_info=True,
        )
        raise IntegrationError("Error al conectar con SQL Server.", service=SERVICE) from exc
    logger.info(
        "sqlserver_connect_ok",
        extra={"service": SERVICE, "latency_ms": _elapsed_ms(started)},
    )
    return connection


def serialize_row(columns: list[str], row: Any) -> ErpRow:
    """Convierte una fila ODBC a un dict; los binarios pasan a Base64."""
    return {
        col: base64.b64encode(bytes(val)).decode("ascii")
        if isinstance(val, bytes | bytearray | memoryview)
        else val
        for col, val in zip(columns, row, strict=False)
    }


class SqlServerErpRepository:
    """Implementa `ErpRepositoryPort` sobre una conexion ya abierta."""

    def __init__(self, connection: pyodbc.Connection) -> None:
        self._connection = connection

    def get_adjuntos(self, dis_det_nro: str) -> list[ErpRow]:
        return self._run_query(ADJUNTOS_QUERY, (dis_det_nro,))

    def get_facturas(self, dis_id: str, dis_det_id: int) -> list[ErpRow]:
        return self._run_query(FACTURAS_QUERY, (dis_id, dis_det_id))

    def update_firma(
        self,
        dis_id: str,
        dis_det_id: int,
        dis_det_fac_fac_sec: str,
        firma_base64: str,
        firma_blob: bytes,
        usuario: str,
    ) -> int:
        params = (
            firma_base64,
            pyodbc.Binary(firma_blob),
            usuario,
            dis_id,
            dis_det_id,
            dis_det_fac_fac_sec,
        )
        started = time.perf_counter()
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(UPDATE_FIRMA_QUERY, params)
                affected = cursor.rowcount
            self._connection.commit()
        except pyodbc.Error as exc:
            self._safe_rollback()
            logger.error(
                "sqlserver_update_failed",
                extra={
                    "service": SERVICE,
                    "latency_ms": _elapsed_ms(started),
                    "error_type": type(exc).__name__,
                },
                exc_info=True,
            )
            raise IntegrationError("Error al actualizar SQL Server.", service=SERVICE) from exc
        logger.info(
            "sqlserver_update_ok",
            extra={"service": SERVICE, "latency_ms": _elapsed_ms(started)},
        )
        return affected

    def _safe_rollback(self) -> None:
        try:
            self._connection.rollback()
        except pyodbc.Error as exc:
            logger.error(
                "sqlserver_rollback_failed",
                extra={"service": SERVICE, "error_type": type(exc).__name__},
                exc_info=True,
            )

    def _run_query(self, query: str, params: tuple[Any, ...]) -> list[ErpRow]:
        started = time.perf_counter()
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(query, params)
                columns = [col[0] for col in cursor.description] if cursor.description else []
                rows = [serialize_row(columns, row) for row in cursor.fetchall()]
        except pyodbc.Error as exc:
            logger.error(
                "sqlserver_query_failed",
                extra={
                    "service": SERVICE,
                    "latency_ms": _elapsed_ms(started),
                    "error_type": type(exc).__name__,
                },
                exc_info=True,
            )
            raise IntegrationError("Error al consultar SQL Server.", service=SERVICE) from exc
        logger.info(
            "sqlserver_query_ok",
            extra={"service": SERVICE, "latency_ms": _elapsed_ms(started)},
        )
        return rows
