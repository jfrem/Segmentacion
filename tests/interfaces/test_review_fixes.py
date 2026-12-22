"""Regression tests for the interface-layer code review (A-01, M-01..M-05, M-08, B-*)."""

import asyncio
import base64
import logging
import re
import struct
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.application.concurrency import InferenceExecutor
from app.domain.enums import ModelState
from app.interfaces.api import middleware
from app.interfaces.api.app_factory import create_app
from app.interfaces.api.routers import live, system

STATIC = Path(__file__).resolve().parents[2] / "app" / "interfaces" / "static"
BASE = "/api/v1/documents"
AUTH = {"auth_enabled": True, "api_keys": ["test-key"]}


def _png_header(width: int, height: int) -> str:
    """Valid PNG signature + IHDR only: enough to declare a size, far too small to decode."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"
    return base64.b64encode(raw).decode()


# M-01: authentication must not depend on root_path -------------------------------------


def test_auth_applies_with_root_path(app_builder):
    web = app_builder(settings_changes=AUTH)
    with TestClient(web.app, root_path="/x") as client:
        assert client.get("/api/v1/erp/adjuntos", params={"DisDetNro": "D1"}).status_code == 401
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
        keyed = client.get(f"{BASE}/drive/bad", headers={"X-API-Key": "test-key"})
        assert keyed.status_code == 422


@pytest.mark.parametrize(
    "path,root,public",
    [
        ("/health", "", True),
        ("/x/health", "/x", True),
        ("/x/ready", "/x", True),
        ("/static/dev-ui.js", "", True),
        ("/x/static/dev-ui.js", "/x", True),
        ("/x/api/v1/erp/adjuntos", "/x", False),
        ("/api/v1/erp/adjuntos", "/x", False),
        ("/ws/detect", "", False),
        ("/x/ws/detect", "/x", False),
        ("/unknown", "", False),
        ("//health", "", False),
        ("/healthz", "", False),
    ],
)
def test_public_path_list_is_exact(path, root, public):
    assert middleware.is_public_path({"path": path, "root_path": root}) is public


def test_auth_blocks_prefixed_path_at_asgi_level():
    inner = AsyncMock()
    guard = middleware.AuthMiddleware(inner, enabled=True, api_keys=["test-key"])
    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "path": "/firmas/api/v1/erp/adjuntos",
        "root_path": "/firmas",
        "method": "GET",
        "headers": [],
    }
    asyncio.run(guard(scope, AsyncMock(), send))
    assert sent[0]["status"] == 401
    inner.assert_not_called()


# M-03: body limits ------------------------------------------------------------------------


def test_upload_body_over_limit_is_413_before_parsing(app_builder):
    web = app_builder(settings_changes={"max_total_files": 1, "max_upload_size_bytes": 1024})
    big = b"%PDF-" + b"0" * (middleware_limit(web) + 10)
    response = web.client.post(f"{BASE}/upload", files=[("files", ("a.pdf", big))])
    assert response.status_code == 413
    assert "tamaño" in response.json()["detail"]
    assert response.headers["X-Correlation-ID"]


def middleware_limit(web) -> int:
    settings = web.settings
    return settings.max_total_files * settings.max_upload_size_bytes + 1024 * 1024


def test_streamed_body_without_content_length_is_cut_off(app_builder):
    web = app_builder(settings_changes={"max_total_files": 1, "max_upload_size_bytes": 1024})
    chunk = b"0" * 65536

    def body():
        for _ in range(middleware_limit(web) // len(chunk) + 2):
            yield chunk

    headers = {"Content-Type": "multipart/form-data; boundary=x"}
    response = web.client.post(f"{BASE}/upload", content=body(), headers=headers)
    assert response.status_code == 413


def test_signature_json_is_bounded(web):
    payload = {
        "DisId": "DIS1",
        "DisDetId": 1,
        "DisDetFacFacSec": "FAC1",
        "DisDetFirLong": "A" * 4_000_001,
    }
    response = web.client.put("/api/v1/erp/dispensaciones/firma", json=payload)
    assert response.status_code in {413, 422}
    web.repository.update_firma.assert_not_called()
    web.container.open_connection.assert_not_called()
    huge = {**payload, "DisDetFirLong": "A" * 5_000_000}
    assert web.client.put("/api/v1/erp/dispensaciones/firma", json=huge).status_code == 413


def test_signature_field_has_max_length(web):
    payload = {
        "DisId": "DIS1",
        "DisDetId": 1,
        "DisDetFacFacSec": "FAC1",
        "DisDetFirLong": "A" * 4_000_001,
    }
    assert web.client.put("/api/v1/erp/dispensaciones/firma", json=payload).status_code == 422


def test_body_limit_passes_normal_requests(web):
    assert web.client.get("/health").status_code == 200
    assert web.client.get(f"{BASE}/drive/valid-file-id").status_code == 200


# M-04: Drive, cleanup and /ready stay off the inference pool ----------------------------


def test_drive_cleanup_and_ready_do_not_use_inference_executor(web, make_pdf, monkeypatch):
    def forbidden(self, fn, *args, **kwargs):
        raise AssertionError("the inference executor must not be used here")

    monkeypatch.setattr(InferenceExecutor, "run", forbidden)
    assert web.client.get(f"{BASE}/drive/valid-file-id").status_code == 200
    assert web.client.get("/ready").status_code == 200
    path = make_pdf()
    response = web.client.post(
        f"{BASE}/upload", files=[("files", ("D14261007021.pdf", path.read_bytes()))]
    )
    # the pipeline itself runs in the pool, so the guard trips there; cleanup ran before it
    assert response.json()["results"][0]["status"] == "ERROR"
    web.container.artifact_store.cleanup_expired.assert_called()


def test_ready_does_not_warm_loaded_models(web):
    assert web.client.get("/ready").status_code == 200
    for model in web.container.models:
        model.warm_up.assert_not_called()


def test_ready_warms_only_when_a_model_is_not_loaded(web):
    states = [ModelState.MISSING, ModelState.LOADED]
    web.container.models[1].state.side_effect = lambda: (
        states.pop(0) if states else ModelState.LOADED
    )
    response = web.client.get("/ready")
    assert response.status_code == 200
    web.container.models[1].warm_up.assert_called_once()


# B-08: unique model keys ------------------------------------------------------------------


def test_ready_with_repeated_model_file_names(web):
    for model in web.container.models:
        model.model_version = "best.pt"
    response = web.client.get("/ready")
    assert response.status_code == 200
    assert sorted(response.json()["models"]) == ["best.pt", "best.pt#2", "best.pt#3"]


# M-05: /ws/detect --------------------------------------------------------------------------


def test_ws_rejects_pixel_bomb_without_decoding(web):
    with web.client.websocket_connect("/ws/detect") as socket:
        socket.send_text(_png_header(30000, 30000))
        assert socket.receive_json() == {"error": "Invalid image format"}
    web.pipeline.detector.detect.assert_not_called()


def test_ws_accepts_declared_size_within_limit():
    assert live.frame_within_limits(_png_header(3000, 3000))
    assert not live.frame_within_limits(_png_header(3200, 3200))
    assert not live.frame_within_limits(_png_header(0, 100))
    assert not live.frame_within_limits("%%%")
    assert not live.frame_within_limits(base64.b64encode(b"GIF89a....").decode())


def test_jpeg_header_dimensions_are_read():
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, 720, 1280, 3) + b"\x00" * 9
    jpeg = b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 4) + b"\x00\x00" + sof
    assert live._image_size(jpeg) == (1280, 720)
    assert live._image_size(b"\xff\xd8\xff") is None


def test_ws_oversized_message_closes_1009(web, monkeypatch):
    monkeypatch.setattr(live, "MAX_MESSAGE_CHARS", 100)
    with web.client.websocket_connect("/ws/detect") as socket:
        socket.send_text("A" * 101)
        assert socket.receive_json() == {"error": "Frame too large"}
        with pytest.raises(WebSocketDisconnect) as caught:
            socket.receive_json()
        assert caught.value.code == 1009


def test_ws_foreign_origin_is_rejected(web):
    with pytest.raises(WebSocketDisconnect) as caught:
        with web.client.websocket_connect("/ws/detect", headers={"Origin": "http://evil.test"}):
            pass
    assert caught.value.code == 1008


@pytest.mark.parametrize("origin", ["http://localhost:3000", "http://testserver"])
def test_ws_allowed_and_same_host_origins_connect(web, origin):
    with web.client.websocket_connect("/ws/detect", headers={"Origin": origin}) as socket:
        socket.send_text("!!!")
        assert socket.receive_json() == {"error": "Invalid image format"}


# M-08: periodic cleanup ---------------------------------------------------------------------


def test_periodic_cleanup_runs_and_stops_on_shutdown(web, monkeypatch):
    real_sleep = asyncio.sleep

    async def fast_sleep(_):
        await real_sleep(0.01)

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    store = web.container.artifact_store
    app = create_app(web.settings, web.container)
    with TestClient(app):
        deadline = time.monotonic() + 3
        while store.cleanup_expired.call_count < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert store.cleanup_expired.call_count >= 3
    stopped = store.cleanup_expired.call_count
    time.sleep(0.1)
    assert store.cleanup_expired.call_count == stopped


def test_periodic_cleanup_survives_store_errors(web, monkeypatch):
    real_sleep = asyncio.sleep

    async def fast_sleep(_):
        await real_sleep(0.01)

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    store = web.container.artifact_store

    def flaky(*args, **kwargs):
        if store.cleanup_expired.call_count == 2:  # first periodic run
            raise OSError("disk")
        return 0

    store.cleanup_expired.side_effect = flaky
    app = create_app(web.settings, web.container)
    with TestClient(app):
        deadline = time.monotonic() + 3
        while store.cleanup_expired.call_count < 4 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert store.cleanup_expired.call_count >= 4


# M-02: console hardening --------------------------------------------------------------------


def test_console_sends_csp_without_unsafe_inline(web):
    response = web.client.get("/")
    policy = response.headers["Content-Security-Policy"]
    assert "script-src 'self'" in policy
    assert "object-src 'none'" in policy
    assert "frame-ancestors 'none'" in policy
    assert "unsafe-inline" not in policy
    assert policy == system.CONSOLE_CSP
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_index_has_no_inline_script_or_handlers():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)
    assert not re.search(r"\son[a-z]+\s*=", html)


def test_console_script_never_writes_markup():
    script = (STATIC / "dev-ui.js").read_text(encoding="utf-8")
    assert "innerHTML" not in script
    assert "outerHTML" not in script
    assert "insertAdjacentHTML" not in script


def test_console_validates_erp_urls_before_href_or_iframe():
    script = (STATIC / "dev-ui.js").read_text(encoding="utf-8")
    assert "function safeHttpUrl" in script
    assert 'url.protocol === "https:" || url.protocol === "http:"' in script
    assert "safeHttpUrl(f.DocumentoUrl)" in script
    assert "safeHttpUrl(factura.DocumentoUrl)" in script
    assert not re.search(r"href:\s*f\.DocumentoUrl|src:\s*factura\.DocumentoUrl", script)


# A-01 / B-14: console binds the signature to its origin (static checks, no JS runtime) -----


def test_console_binds_signature_to_dispensation_group():
    script = (STATIC / "dev-ui.js").read_text(encoding="utf-8")
    assert "segmentedSignatureUrl" not in script
    assert "function signatureMatches" in script
    for field in ("disDetNro", "disId", "disDetId"):
        assert f"origin.{field} ===" in script
    assert "actionBtn.disabled = !matches" in script
    assert "if (!signatureMatches(group))" in script


def test_console_clears_signature_and_drops_stale_answers_on_lookup():
    script = (STATIC / "dev-ui.js").read_text(encoding="utf-8")
    start = script.index("async function lookupErp")
    lookup = script[start : script.index("async function resolveDispensaPdfFile")]
    assert "state.signature = null" in lookup
    assert "++state.queryGeneration" in lookup
    assert "state.uploadGeneration += 1" in lookup
    assert "dom.resultsPanel.hidden = true" in lookup
    assert lookup.count("generation !== state.queryGeneration") >= 2
    start = script.index("async function submitPdfToPipeline")
    submit = script[start : script.index("function buildPdfFromJpeg")]
    assert "const origin = activeOrigin()" in submit
    assert "generation !== state.uploadGeneration" in submit
    assert "renderResults(payload, origin)" in submit


def test_console_omits_api_key_input_and_formats_details():
    script = (STATIC / "dev-ui.js").read_text(encoding="utf-8")
    assert "apiKeyInput" not in script
    assert "function formatDetail" in script
    assert "payload?.detail ||" not in script


# B-01: WebSocket status in the request log --------------------------------------------------


def _statuses(caplog):
    return [
        r.http_status
        for r in caplog.records
        if r.getMessage() == "request_completed" and r.http_method == "WEBSOCKET"
    ]


def test_websocket_session_is_not_logged_as_500(app_builder, caplog):
    web = app_builder(settings_changes=AUTH)
    with caplog.at_level(logging.INFO, logger="app.interfaces.api.middleware"):
        with web.client.websocket_connect("/ws/detect?api_key=test-key") as socket:
            socket.send_text("!!!")
            socket.receive_json()
        with web.client.websocket_connect("/ws/detect?api_key=bad") as socket:
            with pytest.raises(WebSocketDisconnect):
                socket.receive_json()
    assert _statuses(caplog) == [101, 403]


# B-02 / B-03: /analyze input checks ----------------------------------------------------------


def test_analyze_rejects_fake_pdf_and_oversize(app_builder, tmp_path):
    web = app_builder(settings_changes={"max_upload_size_bytes": 1024})
    fake = tmp_path / "fake.pdf"
    fake.write_bytes(b"NOT A PDF" * 10)
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(fake)})
    assert response.status_code == 400
    assert "PDF válido" in response.json()["detail"]
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-1.4" + b"0" * 2048)
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(big)})
    assert response.status_code == 413
    web.container.artifact_store.cleanup_expired.assert_not_called()


@pytest.mark.parametrize(
    "path", ["\\\\server\\share\\a.pdf", "//server/share/a.pdf", "  \\\\10.0.0.1\\x\\a.pdf"]
)
def test_analyze_rejects_unc_paths_before_resolving(web, path, monkeypatch):
    def forbidden(self, *args, **kwargs):
        raise AssertionError("resolve() must not be reached for UNC paths")

    monkeypatch.setattr(Path, "resolve", forbidden)
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": path})
    assert response.status_code == 400
    assert response.json()["detail"] == "Ruta de archivo no válida."


def test_analyze_pdf_path_is_length_bounded(web):
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": "a" * 2000})
    assert response.status_code == 422


# B-04: validation happens before touching SQL Server -------------------------------------------


@pytest.mark.parametrize(
    "method,url,kwargs",
    [
        ("get", "/api/v1/erp/adjuntos", {"params": {}}),
        ("get", "/api/v1/erp/facturas", {"params": {"DisId": "D", "DisDetId": 0}}),
        ("get", "/api/v1/erp/adjuntos", {"params": {"DisDetNro": "x" * 101}}),
        ("put", "/api/v1/erp/dispensaciones/firma", {"json": {"DisId": "D"}}),
    ],
)
def test_invalid_erp_request_never_opens_connection(web, method, url, kwargs):
    response = getattr(web.client, method)(url, **kwargs)
    assert response.status_code == 422
    web.container.open_connection.assert_not_called()


def test_erp_down_does_not_mask_validation_errors(app_builder):
    from app.domain.errors import IntegrationError

    web = app_builder(
        container_changes={
            "open_connection": Mock(side_effect=IntegrationError("down", service="sqlserver"))
        }
    )
    invalid = web.client.get("/api/v1/erp/facturas", params={"DisId": "D", "DisDetId": 0})
    assert invalid.status_code == 422
    down = web.client.get("/api/v1/erp/adjuntos", params={"DisDetNro": "D1"})
    assert down.status_code == 502


# B-11: no caching of PDFs ----------------------------------------------------------------------


def test_api_responses_are_not_cacheable(web):
    drive = web.client.get(f"{BASE}/drive/valid-file-id")
    assert drive.headers["Cache-Control"] == "no-store"
    erp = web.client.get("/api/v1/erp/adjuntos", params={"DisDetNro": "D92261000140"})
    assert erp.headers["Cache-Control"] == "no-store"
    assert "no-store" not in web.client.get("/health").headers.get("Cache-Control", "")
