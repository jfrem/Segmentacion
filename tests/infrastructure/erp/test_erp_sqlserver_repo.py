import logging
from datetime import datetime
from unittest.mock import MagicMock

import pyodbc
import pytest

from app.domain.errors import IntegrationConfigError, IntegrationError
from app.infrastructure.erp import sqlserver_repo
from app.infrastructure.erp.sqlserver_repo import (
    ADJUNTOS_QUERY,
    FACTURAS_QUERY,
    UPDATE_FIRMA_QUERY,
    SqlServerConfig,
    SqlServerErpRepository,
    build_connection_string,
    open_connection,
)

ADJ_COLS = [("DisId",), ("DisDetId",), ("AdjDisNom",), ("AdjDisDoc",), ("AdjDisDocUrl",)]
FAC_COLS = [
    ("DisId",),
    ("DisDetId",),
    ("DisDetFacFacSec",),
    ("FacNro",),
    ("Firma",),
    ("DisDetFirFecCre",),
    ("DisDetFirUsuCre",),
]


def _conn_with_cursor(cursor):
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cursor
    return conn


def _config(**overrides):
    values = {"server": "srv", "database": "db", "user": "usr", "password": "p@ss"}
    values.update(overrides)
    return SqlServerConfig(**values)


def test_queries_are_verbatim():
    assert ADJUNTOS_QUERY.startswith("SELECT a.DisId, a.DisDetId, a.AdjDisNom")
    assert "a.AdjDisDocId = 1 AND dd.DisDetNro = ?" in ADJUNTOS_QUERY
    assert FACTURAS_QUERY.endswith("ORDER BY f.FacNro")
    assert "CASE WHEN LEN(fr.DisDetFirLong) = 0 THEN 'N' ELSE 'S' END Firma" in FACTURAS_QUERY
    assert UPDATE_FIRMA_QUERY.endswith("WHERE DisId = ? AND DisDetId = ? AND DisDetFacFacSec = ?")
    assert "DisDetFirFecCre = GETDATE()" in UPDATE_FIRMA_QUERY


def test_config_repr_hides_password():
    assert "p@ss" not in repr(_config())


def test_missing_config_raises_config_error_listing_names():
    with pytest.raises(IntegrationConfigError) as exc_info:
        open_connection(_config(server="", password=""))
    assert exc_info.value.detail == "Faltan variables de entorno en .env: DB_SERVER, DB_PASSWORD"


def test_connection_string_adds_port_and_escapes_braces():
    text = build_connection_string(_config(password="a}b"))
    assert "SERVER={srv,1433};" in text
    assert "PWD={a}}b};" in text
    assert text.endswith("Encrypt=yes;TrustServerCertificate=yes")


def test_connection_string_keeps_named_instance_without_port():
    assert "SERVER={host\\inst};" in build_connection_string(_config(server="host\\inst"))


def test_open_connection_passes_timeout(monkeypatch):
    fake = MagicMock()
    connect = MagicMock(return_value=fake)
    monkeypatch.setattr(sqlserver_repo.pyodbc, "connect", connect)
    assert open_connection(_config(timeout=7)) is fake
    assert connect.call_args.kwargs == {"timeout": 7}


def test_open_connection_sets_query_timeout_on_connection(monkeypatch):
    """M-1: el timeout de connect() no limita las consultas; Connection.timeout si."""
    fake = MagicMock()
    fake.timeout = 0
    monkeypatch.setattr(sqlserver_repo.pyodbc, "connect", MagicMock(return_value=fake))
    open_connection(_config(timeout=7))
    assert fake.timeout == 7


def test_open_connection_failure_hides_original_message(monkeypatch):
    secret = "login failed for user usr at srv"
    monkeypatch.setattr(
        sqlserver_repo.pyodbc, "connect", MagicMock(side_effect=pyodbc.Error("28000", secret))
    )
    with pytest.raises(IntegrationError) as exc_info:
        open_connection(_config())
    assert exc_info.value.service == "sqlserver"
    assert secret not in exc_info.value.detail
    assert "srv" not in exc_info.value.detail


def test_get_adjuntos_serializes_bytes_and_uses_query(caplog):
    cursor = MagicMock()
    cursor.description = ADJ_COLS
    cursor.fetchall.return_value = [("DIS1", 2, "DISPENSA", b"abc", "1NqeMqBkCd2Gkr1WKf468d3kV2f")]
    repo = SqlServerErpRepository(_conn_with_cursor(cursor))

    with caplog.at_level(logging.INFO, logger=sqlserver_repo.logger.name):
        rows = repo.get_adjuntos("D92261000140")

    assert rows == [
        {
            "DisId": "DIS1",
            "DisDetId": 2,
            "AdjDisNom": "DISPENSA",
            "AdjDisDoc": "YWJj",
            "AdjDisDocUrl": "1NqeMqBkCd2Gkr1WKf468d3kV2f",
        }
    ]
    cursor.execute.assert_called_once_with(ADJUNTOS_QUERY, ("D92261000140",))
    record = caplog.records[-1]
    assert record.service == "sqlserver"
    assert isinstance(record.latency_ms, int)


def test_get_facturas_keeps_datetime_and_params():
    cursor = MagicMock()
    cursor.description = FAC_COLS
    stamp = datetime(1753, 1, 1)
    cursor.fetchall.return_value = [("DIS1", 2, "DIS1-2-1", "D1-2-1", "N", stamp, "")]
    repo = SqlServerErpRepository(_conn_with_cursor(cursor))

    rows = repo.get_facturas("DIS1", 2)

    assert rows[0]["DisDetFirFecCre"] == stamp
    assert rows[0]["Firma"] == "N"
    cursor.execute.assert_called_once_with(FACTURAS_QUERY, ("DIS1", 2))


def test_empty_result_returns_empty_list():
    cursor = MagicMock()
    cursor.description = [("DisId",), ("DisDetId",)]
    cursor.fetchall.return_value = []
    assert SqlServerErpRepository(_conn_with_cursor(cursor)).get_adjuntos("NOEXISTE") == []


def test_query_error_becomes_integration_error_without_original_text():
    cursor = MagicMock()
    cursor.execute.side_effect = pyodbc.Error("HY000", "Query failed on secret-server")
    repo = SqlServerErpRepository(_conn_with_cursor(cursor))

    with pytest.raises(IntegrationError) as exc_info:
        repo.get_adjuntos("D1")

    assert exc_info.value.service == "sqlserver"
    assert exc_info.value.detail == "Error al consultar SQL Server."
    assert "secret-server" not in exc_info.value.detail


def test_update_firma_commits_and_returns_rowcount():
    cursor = MagicMock()
    cursor.rowcount = 1
    conn = _conn_with_cursor(cursor)

    affected = SqlServerErpRepository(conn).update_firma(
        "DIS1", 2, "DIS1-2-1", "YWJj", b"abc", "UserIA"
    )

    assert affected == 1
    conn.commit.assert_called_once()
    conn.rollback.assert_not_called()
    query, params = cursor.execute.call_args.args
    assert query == UPDATE_FIRMA_QUERY
    assert params[0] == "YWJj"
    assert bytes(params[1]) == b"abc"
    assert params[2:] == ("UserIA", "DIS1", 2, "DIS1-2-1")


def test_update_firma_zero_rows_is_not_an_error():
    cursor = MagicMock()
    cursor.rowcount = 0
    conn = _conn_with_cursor(cursor)
    assert SqlServerErpRepository(conn).update_firma("D", 1, "D-1-1", "YWJj", b"abc", "U") == 0


def test_update_firma_rolls_back_on_sql_error():
    cursor = MagicMock()
    cursor.execute.side_effect = pyodbc.Error("HY000", "Update failed")
    conn = _conn_with_cursor(cursor)

    with pytest.raises(IntegrationError) as exc_info:
        SqlServerErpRepository(conn).update_firma("D", 1, "D-1-1", "YWJj", b"abc", "U")

    assert exc_info.value.detail == "Error al actualizar SQL Server."
    conn.rollback.assert_called_once()
    conn.commit.assert_not_called()


def test_rollback_failure_is_logged_and_original_error_kept(caplog):
    cursor = MagicMock()
    cursor.execute.side_effect = pyodbc.Error("HY000", "Update failed")
    conn = _conn_with_cursor(cursor)
    conn.rollback.side_effect = pyodbc.Error("08S01", "link broken")

    with caplog.at_level(logging.ERROR, logger=sqlserver_repo.logger.name):
        with pytest.raises(IntegrationError):
            SqlServerErpRepository(conn).update_firma("D", 1, "D-1-1", "YWJj", b"abc", "U")

    messages = [record.getMessage() for record in caplog.records]
    assert "sqlserver_rollback_failed" in messages
    assert "sqlserver_update_failed" in messages
