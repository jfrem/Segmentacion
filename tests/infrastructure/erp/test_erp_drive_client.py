import logging

import httpx
import pytest

from app.domain.errors import IntegrationError, InvalidInputError, PayloadTooLargeError
from app.infrastructure.erp import drive_client
from app.infrastructure.erp.drive_client import GoogleDrivePdfClient

FILE_ID = "1NqeMqBkCd2Gkr1WKf468d3kV2faeFePU"
REAL_CLIENT = httpx.Client


def _install(monkeypatch, handler, seen=None):
    """Sustituye httpx.Client por uno real con transporte simulado (sin red)."""

    def factory(**kwargs):
        if seen is not None:
            seen.update(kwargs)
        return REAL_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(drive_client.httpx, "Client", factory)


def test_invalid_id_raises_invalid_input_without_request(monkeypatch):
    called = []
    _install(monkeypatch, lambda request: called.append(request))
    with pytest.raises(InvalidInputError):
        GoogleDrivePdfClient().download_pdf("bad", 1000)
    assert called == []


def test_downloads_pdf_bytes(monkeypatch):
    seen = {}

    def handler(request):
        assert request.url.params["id"] == FILE_ID
        return httpx.Response(
            200, content=b"%PDF-1.4 sample", headers={"content-type": "application/octet-stream"}
        )

    _install(monkeypatch, handler, seen)
    client = GoogleDrivePdfClient(timeout=9.0)
    assert client.download_pdf(f" {FILE_ID} ", 1000) == b"%PDF-1.4 sample"
    assert seen["timeout"] == 9.0
    assert seen["follow_redirects"] is True


def test_html_without_confirm_is_integration_error(monkeypatch):
    _install(
        monkeypatch,
        lambda request: httpx.Response(
            200, content=b"<html>login</html>", headers={"content-type": "text/html"}
        ),
    )
    with pytest.raises(IntegrationError) as exc_info:
        GoogleDrivePdfClient().download_pdf(FILE_ID, 1000)
    assert exc_info.value.service == "drive"


def test_virus_scan_confirmation_page_is_followed(monkeypatch):
    html = (
        b'<form><input name="confirm" value="tok123"><input name="uuid" value="u-1"></form>'
    )

    def handler(request):
        if request.url.host == "drive.google.com":
            return httpx.Response(200, content=html, headers={"content-type": "text/html"})
        assert request.url.host == "drive.usercontent.google.com"
        assert request.url.params["confirm"] == "tok123"
        assert request.url.params["uuid"] == "u-1"
        return httpx.Response(200, content=b"%PDF-1.7 big")

    _install(monkeypatch, handler)
    assert GoogleDrivePdfClient().download_pdf(FILE_ID, 1000) == b"%PDF-1.7 big"


def test_http_error_status_is_integration_error(monkeypatch):
    _install(monkeypatch, lambda request: httpx.Response(404, content=b"nope"))
    with pytest.raises(IntegrationError) as exc_info:
        GoogleDrivePdfClient().download_pdf(FILE_ID, 1000)
    assert "404" in exc_info.value.detail


def test_non_pdf_body_is_integration_error(monkeypatch):
    _install(monkeypatch, lambda request: httpx.Response(200, content=b"GIF89a....."))
    with pytest.raises(IntegrationError):
        GoogleDrivePdfClient().download_pdf(FILE_ID, 1000)


def test_oversize_body_raises_payload_too_large(monkeypatch):
    _install(monkeypatch, lambda request: httpx.Response(200, content=b"%PDF-" + b"x" * 500))
    with pytest.raises(PayloadTooLargeError):
        GoogleDrivePdfClient().download_pdf(FILE_ID, 100)


def test_streaming_stops_reading_after_limit(monkeypatch):
    produced = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield b"%PDF-" + b"x" * 100_000
            for _ in range(50):
                produced.append(1)
                yield b"y" * 100_000

    _install(monkeypatch, lambda request: httpx.Response(200, stream=Body()))

    with pytest.raises(PayloadTooLargeError):
        GoogleDrivePdfClient().download_pdf(FILE_ID, 150_000)
    assert len(produced) < 3


def test_declared_content_length_over_limit_is_rejected(monkeypatch):
    _install(
        monkeypatch,
        lambda request: httpx.Response(200, content=b"%PDF-1", headers={"content-length": "9999"}),
    )
    with pytest.raises(PayloadTooLargeError):
        GoogleDrivePdfClient().download_pdf(FILE_ID, 100)


def test_network_error_hides_original_text_and_logs_service(monkeypatch, caplog):
    def handler(request):
        raise httpx.ConnectError("dns failure for internal-host")

    _install(monkeypatch, handler)

    with caplog.at_level(logging.INFO, logger=drive_client.logger.name):
        with pytest.raises(IntegrationError) as exc_info:
            GoogleDrivePdfClient().download_pdf(FILE_ID, 1000)

    assert "internal-host" not in exc_info.value.detail
    assert exc_info.value.service == "drive"
    last = caplog.records[-1]
    assert last.service == "drive"
    assert isinstance(last.latency_ms, int)


def test_quota_exceeded_html_retries_and_succeeds(monkeypatch):
    calls = []
    sleeps = []

    def handler(request):
        calls.append((request.url.host, dict(request.url.params)))
        if len(calls) == 1:
            return httpx.Response(
                200,
                content=b"<html><head><title>Google Drive - Quota exceeded</title></head></html>",
                headers={"content-type": "text/html"},
            )
        assert request.url.host == "drive.usercontent.google.com"
        assert request.url.params["confirm"] == "t"
        return httpx.Response(200, content=b"%PDF-1.7 ok")

    _install(monkeypatch, handler)
    client = GoogleDrivePdfClient(max_attempts=3, retry_delay_seconds=0.5, sleep=sleeps.append)
    assert client.download_pdf(FILE_ID, 1000) == b"%PDF-1.7 ok"
    assert len(calls) == 2
    assert sleeps == [0.5]


def test_quota_exceeded_exhausted_raises_clear_error(monkeypatch):
    sleeps = []

    _install(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            content=b"<html><title>Google Drive - Quota exceeded</title></html>",
            headers={"content-type": "text/html"},
        ),
    )
    client = GoogleDrivePdfClient(max_attempts=3, retry_delay_seconds=0.25, sleep=sleeps.append)
    with pytest.raises(IntegrationError) as exc_info:
        client.download_pdf(FILE_ID, 1000)
    assert exc_info.value.service == "drive"
    assert "cuota" in exc_info.value.detail.lower()
    assert sleeps == [0.25, 0.5]


def test_http_429_retries_and_succeeds(monkeypatch):
    attempts = 0
    sleeps = []

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, content=b"Too Many Requests")
        return httpx.Response(200, content=b"%PDF-1.7 ok")

    _install(monkeypatch, handler)
    client = GoogleDrivePdfClient(max_attempts=3, retry_delay_seconds=0.2, sleep=sleeps.append)
    assert client.download_pdf(FILE_ID, 1000) == b"%PDF-1.7 ok"
    assert attempts == 2
    assert sleeps == [0.2]
