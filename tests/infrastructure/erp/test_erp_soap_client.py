import logging
from unittest.mock import MagicMock

import httpx
import pytest

from app.domain.errors import IntegrationError
from app.infrastructure.erp import soap_client
from app.infrastructure.erp.soap_client import SoapDocumentClient

ENDPOINT = "https://soap.example.test/FiccReportes/agetappdocumentos"

OK_XML = """<?xml version="1.0" encoding="utf-8"?>
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://schemas.xmlsoap.org/soap/envelope/">
  <SOAP-ENV:Body>
    <GetAppDocumentos.ExecuteResponse xmlns="MantisFiccGx6">
      <Sdturl>
        <sdtUrlItem>
          <RutaUrl>https://soap.example.test/temporal/Test.PDF</RutaUrl>
        </sdtUrlItem>
      </Sdturl>
    </GetAppDocumentos.ExecuteResponse>
  </SOAP-ENV:Body>
</SOAP-ENV:Envelope>"""

FAULT_XML = """<?xml version="1.0" encoding="utf-8"?>
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://schemas.xmlsoap.org/soap/envelope/">
  <SOAP-ENV:Body>
    <SOAP-ENV:Fault><faultstring>Factura secreta no encontrada</faultstring></SOAP-ENV:Fault>
  </SOAP-ENV:Body>
</SOAP-ENV:Envelope>"""

EMPTY_XML = """<?xml version="1.0"?>
<Envelope><Body><Response><Sdturl/></Response></Body></Envelope>"""


def _response(text):
    resp = MagicMock()
    resp.text = text
    return resp


def test_posts_soap_envelope_and_parses_url(monkeypatch):
    captured = {}

    def fake_post(url, content=None, headers=None, timeout=None):
        captured.update(url=url, headers=headers, body=content.decode("utf-8"), timeout=timeout)
        return _response(OK_XML)

    monkeypatch.setattr(soap_client.httpx, "post", fake_post)

    url = SoapDocumentClient(ENDPOINT, timeout=5.0).fetch_document_url(" D92261000140-2-1 ")

    assert url == "https://soap.example.test/temporal/Test.PDF"
    assert captured["url"] == ENDPOINT
    assert captured["timeout"] == 5.0
    assert "MantisFiccGx6action/AGETAPPDOCUMENTOS.Execute" in captured["headers"]["SOAPAction"]
    assert "<man:Facnro>D92261000140-2-1</man:Facnro>" in captured["body"]
    assert "<man:Fuecod>DISP</man:Fuecod>" in captured["body"]


@pytest.mark.parametrize(
    "budget,expected", [(None, 20.0), (30.0, 10.0), (3.0, 1.0), (300.0, 20.0), (0.0, 0.1)]
)
def test_total_budget_is_split_across_httpx_phases(monkeypatch, budget, expected):
    # httpx applies its timeout to connect, write and read separately: a third each keeps
    # the whole call near the budget instead of three times over it.
    seen = {}

    def fake_post(url, content=None, headers=None, timeout=None):
        seen["timeout"] = timeout
        return _response(OK_XML)

    monkeypatch.setattr(soap_client.httpx, "post", fake_post)
    SoapDocumentClient(ENDPOINT, timeout=20.0).fetch_document_url("F1", timeout=budget)
    assert seen["timeout"] == pytest.approx(expected)


def test_escapes_fac_nro_in_envelope(monkeypatch):
    captured = {}

    def fake_post(url, content=None, headers=None, timeout=None):
        captured["body"] = content.decode("utf-8")
        return _response(OK_XML)

    monkeypatch.setattr(soap_client.httpx, "post", fake_post)
    SoapDocumentClient(ENDPOINT).fetch_document_url("A<B>&C")
    assert "<man:Facnro>A&lt;B&gt;&amp;C</man:Facnro>" in captured["body"]


def test_blank_fac_nro_returns_none_without_request(monkeypatch):
    post = MagicMock()
    monkeypatch.setattr(soap_client.httpx, "post", post)
    assert SoapDocumentClient(ENDPOINT).fetch_document_url("   ") is None
    post.assert_not_called()


def test_no_url_in_response_returns_none(monkeypatch):
    monkeypatch.setattr(soap_client.httpx, "post", lambda *a, **k: _response(EMPTY_XML))
    assert SoapDocumentClient(ENDPOINT).fetch_document_url("F1") is None


def test_soap_fault_raises_integration_error_without_fault_text(monkeypatch):
    monkeypatch.setattr(soap_client.httpx, "post", lambda *a, **k: _response(FAULT_XML))
    with pytest.raises(IntegrationError) as exc_info:
        SoapDocumentClient(ENDPOINT).fetch_document_url("F1")
    assert exc_info.value.service == "soap"
    assert "secreta" not in exc_info.value.detail


def test_invalid_xml_raises_integration_error(monkeypatch):
    monkeypatch.setattr(soap_client.httpx, "post", lambda *a, **k: _response("<no-xml"))
    with pytest.raises(IntegrationError) as exc_info:
        SoapDocumentClient(ENDPOINT).fetch_document_url("F1")
    assert exc_info.value.service == "soap"


@pytest.mark.parametrize("endpoint", ["http://host:abc/svc", "http://[::1/svc"])
def test_malformed_endpoint_raises_integration_error(endpoint):
    """B-3: httpx.InvalidURL no hereda de HTTPError y antes escapaba como 500."""
    with pytest.raises(IntegrationError) as exc_info:
        SoapDocumentClient(endpoint).fetch_document_url("F1")
    assert exc_info.value.service == "soap"
    assert "abc" not in exc_info.value.detail


def test_invalid_url_raised_by_httpx_is_wrapped(monkeypatch):
    def boom(*args, **kwargs):
        raise httpx.InvalidURL("URL con puerto invalido")

    monkeypatch.setattr(soap_client.httpx, "post", boom)
    with pytest.raises(IntegrationError) as exc_info:
        SoapDocumentClient(ENDPOINT).fetch_document_url("F1")
    assert exc_info.value.service == "soap"


def test_http_error_hides_endpoint_and_logs_latency(monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise httpx.ConnectError(f"cannot reach {ENDPOINT}")

    monkeypatch.setattr(soap_client.httpx, "post", boom)

    with caplog.at_level(logging.INFO, logger=soap_client.logger.name):
        with pytest.raises(IntegrationError) as exc_info:
            SoapDocumentClient(ENDPOINT).fetch_document_url("F1")

    assert "soap.example.test" not in exc_info.value.detail
    assert exc_info.value.service == "soap"
    last = caplog.records[-1]
    assert last.service == "soap"
    assert isinstance(last.latency_ms, int)
