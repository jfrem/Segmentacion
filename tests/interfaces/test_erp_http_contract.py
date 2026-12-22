import base64
from datetime import datetime
from unittest.mock import Mock

import pytest

from app.domain.errors import IntegrationConfigError, IntegrationError

BASE = "/api/v1/erp"
PNG = b"\x89PNG\r\n\x1a\n" + b"payload"
PNG_B64 = base64.b64encode(PNG).decode()
DIS_ID = "DIS26-10-7-11-53-1-5072EBFA42EE2786732768F6CC6E04096C6"
DRIVE_ID = "1NqeMqBkCd2Gkr1WKf468d3kV2faeFePU"


def test_health_check(web):
    response = web.client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "route,params",
    [
        ("adjuntos", {"DisDetNro": "   "}),
        ("facturas", {"DisId": "   ", "DisDetId": 2}),
        ("facturas", {"DisId": "DIS1", "DisDetId": 0}),
    ],
)
def test_blank_or_invalid_query_returns_422(web, route, params):
    assert web.client.get(f"{BASE}/{route}", params=params).status_code == 422


def test_missing_credentials_returns_503_and_does_not_open_erp(app_builder):
    opener = Mock(
        side_effect=IntegrationConfigError("Faltan variables de entorno en .env: DB_SERVER")
    )
    web = app_builder(container_changes={"open_connection": opener})
    response = web.client.get(f"{BASE}/adjuntos", params={"DisDetNro": "D92261000140"})
    assert response.status_code == 503
    assert "Faltan variables de entorno" in response.json()["detail"]


def test_get_adjuntos_preserves_json_contract(web):
    row = {
        "DisId": DIS_ID,
        "DisDetId": 2,
        "AdjDisNom": "DISPENSA",
        "AdjDisDoc": "YWJj",
        "AdjDisDocUrl": DRIVE_ID,
    }
    web.repository.get_adjuntos.return_value = [row]
    response = web.client.get(f"{BASE}/adjuntos", params={"DisDetNro": " D92261000140 "})
    assert response.status_code == 200
    assert response.json() == {"DisDetNro": "D92261000140", "total": 1, "data": [row]}
    web.repository.get_adjuntos.assert_called_once_with("D92261000140")
    web.connection.close.assert_called_once()


def test_sql_error_returns_502_and_closes_connection(web):
    web.repository.get_adjuntos.side_effect = IntegrationError(
        "Error SQL Server", service="sqlserver"
    )
    response = web.client.get(f"{BASE}/adjuntos", params={"DisDetNro": "D92261000140"})
    assert response.status_code == 502
    assert "SQL Server" in response.json()["detail"]
    web.connection.close.assert_called_once()


def test_get_facturas_preserves_json_contract(web):
    row = {
        "DisId": DIS_ID,
        "DisDetId": 2,
        "DisDetFacFacSec": f"{DIS_ID}-2-1",
        "FacNro": "D92261000140-2-1",
        "Firma": "N",
        "DisDetFirFecCre": datetime(1753, 1, 1),
        "DisDetFirUsuCre": "",
    }
    web.repository.get_facturas.return_value = [row]
    response = web.client.get(f"{BASE}/facturas", params={"DisId": f" {DIS_ID} ", "DisDetId": 2})
    assert response.status_code == 200
    assert response.json() == {
        "DisId": DIS_ID,
        "DisDetId": 2,
        "total": 1,
        "data": [{**row, "DisDetFirFecCre": "1753-01-01T00:00:00"}],
    }
    web.repository.get_facturas.assert_called_once_with(DIS_ID, 2)


def test_completa_combines_without_duplicate_columns(web):
    web.repository.get_adjuntos.return_value = [
        {
            "DisId": DIS_ID,
            "DisDetId": 2,
            "AdjDisNom": "DISPENSA",
            "AdjDisDoc": None,
            "AdjDisDocUrl": DRIVE_ID,
        },
    ]
    factura = {
        "DisDetFacFacSec": f"{DIS_ID}-2-1",
        "FacNro": "D92261000140-2-1",
        "Firma": "N",
        "DisDetFirFecCre": "1753-01-01T00:00:00",
        "DisDetFirUsuCre": "",
    }
    web.repository.get_facturas.return_value = [{"DisId": DIS_ID, "DisDetId": 2, **factura}]
    soap_url = (
        "https://mantisficc.discolmets.com.co:8439/FiccReportes/temporal/MomentoDispensacion.PDF"
    )
    web.container.soap.fetch_document_url.return_value = soap_url
    response = web.client.get(f"{BASE}/dispensaciones/D92261000140/completa")
    assert response.status_code == 200
    assert response.json() == {
        "DisDetNro": "D92261000140",
        "total": 1,
        "data": [
            {
                "DisId": DIS_ID,
                "DisDetId": 2,
                "adjuntos": [
                    {"AdjDisNom": "DISPENSA", "AdjDisDoc": None, "AdjDisDocUrl": DRIVE_ID}
                ],
                "facturas": [{**factura, "DocumentoUrl": soap_url}],
            }
        ],
    }


def test_completa_soap_failure_isolated(web):
    web.repository.get_adjuntos.return_value = [{"DisId": "DIS1", "DisDetId": 2}]
    web.repository.get_facturas.return_value = [{"FacNro": "D92261000140-2-1"}]
    web.container.soap.fetch_document_url.side_effect = IntegrationError(
        "SOAP timeout", service="soap"
    )
    response = web.client.get(f"{BASE}/dispensaciones/D92261000140/completa")
    assert response.status_code == 200
    factura = response.json()["data"][0]["facturas"][0]
    assert factura["DocumentoUrl"] is None
    assert factura["DocumentoError"] == "SOAP timeout"


def test_completa_closes_sql_connection_before_soap_calls(web):
    web.repository.get_adjuntos.return_value = [{"DisId": "DIS1", "DisDetId": 2}]
    web.repository.get_facturas.return_value = [{"FacNro": "D92261000140-2-1"}]
    closed_during_soap: list[bool] = []

    def fetch(_number, timeout=None):
        closed_during_soap.append(web.connection.close.call_count == 1)
        return "https://example.test/doc.pdf"

    web.container.soap.fetch_document_url.side_effect = fetch
    response = web.client.get(f"{BASE}/dispensaciones/D92261000140/completa")
    assert response.status_code == 200
    assert closed_during_soap == [True]
    web.connection.close.assert_called_once()


def test_completa_empty_returns_zero_total(web):
    response = web.client.get(f"{BASE}/dispensaciones/NOEXISTE/completa")
    assert response.status_code == 200
    assert response.json() == {"DisDetNro": "NOEXISTE", "total": 0, "data": []}
    web.repository.get_facturas.assert_not_called()


def test_put_firma_preserves_http_and_port_contract(web):
    response = web.client.put(
        f"{BASE}/dispensaciones/firma",
        json={
            "DisId": " DIS1 ",
            "DisDetId": 2,
            "DisDetFacFacSec": " DIS1-2-1 ",
            "DisDetFirLong": f"data:image/png;base64,{PNG_B64}",
        },
    )
    assert response.status_code == 200
    assert response.json() == {
        "updated": 1,
        "DisId": "DIS1",
        "DisDetId": 2,
        "DisDetFacFacSec": "DIS1-2-1",
    }
    web.repository.update_firma.assert_called_once_with(
        "DIS1", 2, "DIS1-2-1", PNG_B64, PNG, "UserIA"
    )
    web.connection.close.assert_called_once()


@pytest.mark.parametrize("mode,status", [("missing", 404), ("base64", 422), ("sql", 502)])
def test_put_firma_errors(web, mode, status):
    if mode == "missing":
        web.repository.update_firma.return_value = 0
    elif mode == "sql":
        web.repository.update_firma.side_effect = IntegrationError(
            "SQL Server", service="sqlserver"
        )
    response = web.client.put(
        f"{BASE}/dispensaciones/firma",
        json={
            "DisId": "DIS1",
            "DisDetId": 1,
            "DisDetFacFacSec": "DIS1-1-1",
            "DisDetFirLong": "not-valid-base64!!!" if mode == "base64" else PNG_B64,
        },
    )
    assert response.status_code == status
    web.connection.close.assert_called_once()


def test_close_failure_logged_without_changing_response(web, caplog):
    web.connection.close.side_effect = RuntimeError("secret connection")
    response = web.client.get(f"{BASE}/adjuntos", params={"DisDetNro": "test"})
    assert response.status_code == 200
    assert any(record.message == "erp_connection_close_failed" for record in caplog.records)
    assert "secret connection" not in response.text
