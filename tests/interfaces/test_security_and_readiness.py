import asyncio
import base64
import io
import json
import logging
import re
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.domain.enums import ModelState
from app.domain.errors import ModelUnavailableError
from app.infrastructure.logging import JsonRedactingFormatter, get_correlation_id
from app.interfaces.api.app_factory import create_app
from app.interfaces.api.middleware import AuthMiddleware
from app.interfaces.container import build_container
from app.settings import Settings


@pytest.mark.parametrize(
    "headers", [{"X-API-Key": "test-key"}, {"Authorization": "Bearer test-key"}]
)
def test_http_key_auth_and_public_routes(app_builder, headers):
    web = app_builder(settings_changes={"auth_enabled": True, "api_keys": ["test-key"]})
    assert web.client.get("/health").status_code == 200
    assert web.client.get("/").status_code == 200
    assert web.client.get("/static/dev-ui.js").status_code == 200
    assert web.client.get("/llms.txt").status_code == 200
    assert web.client.get("/docs/llms.txt").status_code == 200
    assert web.client.get("/docs/overview.md").status_code == 200
    assert web.client.get("/docs/missing-page.md").status_code == 404
    assert web.client.get("/docs/..%2FREADME.md").status_code == 404
    assert web.client.get("/api/v1/openapi.json").status_code == 401
    assert web.client.get("/api/v1/artifacts/doc/run/file.png").status_code == 401
    assert web.client.get("/api/v1/documents/drive/bad").status_code == 401
    assert web.client.get("/api/v1/documents/drive/bad", headers=headers).status_code == 422
    bad = web.client.post(
        "/api/v1/documents/upload", headers={"X-API-Key": "wrong"}, content=b"bad"
    )
    assert bad.status_code == 401
    assert re.fullmatch("req-[0-9a-f]{8}", bad.headers["X-Correlation-ID"])


def test_auth_rejects_before_reading_body():
    inner = Mock()
    middleware = AuthMiddleware(inner, enabled=True, api_keys=["test-key"])
    messages = []

    async def receive():
        raise AssertionError("body must not be read")

    async def send(message):
        messages.append(message)

    asyncio.run(
        middleware(
            {"type": "http", "path": "/api/v1/documents/upload", "method": "POST", "headers": []},
            receive,
            send,
        )
    )
    assert messages[0]["status"] == 401
    inner.assert_not_called()


def test_cors_preflight_bypasses_auth(app_builder):
    web = app_builder(settings_changes={"auth_enabled": True, "api_keys": ["test-key"]})
    response = web.client.options(
        "/api/v1/documents/upload",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key,X-Correlation-ID",
        },
    )
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
    assert response.headers["X-Correlation-ID"]
    response = web.client.get(
        "/api/v1/documents/drive/bad", headers={"Origin": "http://localhost:3000"}
    )
    assert response.status_code == 401
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
    assert response.headers["Access-Control-Expose-Headers"] == "X-Correlation-ID"


@pytest.mark.parametrize(
    "value,accepted",
    [("valid-1234", True), ("short", False), ("bad/path/value", False), ("a" * 65, False)],
)
def test_correlation_validation_and_echo(web, value, accepted):
    response = web.client.get("/health", headers={"X-Correlation-ID": value})
    actual = response.headers["X-Correlation-ID"]
    if accepted:
        assert actual == value
    else:
        assert re.fullmatch("req-[0-9a-f]{8}", actual)
    assert get_correlation_id() is None


def test_websocket_rejects_invalid_key_with_1008(app_builder):
    web = app_builder(settings_changes={"auth_enabled": True, "api_keys": ["test-key"]})
    with web.client.websocket_connect("/ws/detect?api_key=wrong") as socket:
        with pytest.raises(WebSocketDisconnect) as caught:
            socket.receive_json()
        assert caught.value.code == 1008


@pytest.mark.parametrize(
    "query,headers",
    [
        ("?api_key=test-key", {}),
        ("", {"X-API-Key": "test-key"}),
        ("", {"Authorization": "Bearer test-key"}),
    ],
)
def test_websocket_accepts_credentials_and_recovers_invalid_frames(app_builder, query, headers):
    web = app_builder(settings_changes={"auth_enabled": True, "api_keys": ["test-key"]})
    _, encoded = cv2.imencode(".png", np.zeros((80, 120, 3), np.uint8))
    with web.client.websocket_connect("/ws/detect" + query, headers=headers) as socket:
        socket.send_text("!!!")
        assert socket.receive_json() == {"error": "Invalid image format"}
        socket.send_bytes(b"bad")
        assert socket.receive_json() == {"error": "Invalid image format"}
        socket.send_text(base64.b64encode(encoded).decode())
        assert socket.receive_json()["live_status"] in {"NO_DOCUMENT", "LOW_QUALITY_FRAME"}


def test_live_bbox_lists_and_independent_sessions(web, detection):
    image = np.full((720, 1280, 3), 170, np.uint8)
    cv2.putText(image, "Test", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 5)
    _, encoded = cv2.imencode(".png", image)
    data = base64.b64encode(encoded).decode()
    web.pipeline.detector.detect.return_value = [
        detection("Acta_Entrega", 0.95, (100, 100, 800, 500)),
        detection("Firma", 0.95, (400, 400, 250, 100)),
    ]
    with web.client.websocket_connect("/ws/detect") as socket:
        for _ in range(3):
            socket.send_text(data)
            result = socket.receive_json()
        boxes = (
            result["detections"] + result["suppressed_detections"] + result["pending_detections"]
        )
        assert boxes
        assert all(isinstance(d["bbox"], list) and len(d["bbox"]) == 4 for d in boxes)
    first = web.container.live_factory()
    second = web.container.live_factory()
    assert first.policy is not second.policy


def test_live_model_unavailable_safe_error(web):
    web.pipeline.detector.detect.side_effect = ModelUnavailableError("Missing model")
    _, encoded = cv2.imencode(".png", np.zeros((80, 120, 3), np.uint8))
    with web.client.websocket_connect("/ws/detect") as socket:
        socket.send_text(base64.b64encode(encoded).decode())
        assert socket.receive_json() == {"error": "Model not initialized"}
        with pytest.raises(WebSocketDisconnect) as caught:
            socket.receive_json()
        assert caught.value.code == 1011


def test_ready_reports_all_three_models_without_reloading_them(web):
    response = web.client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "models": {
            "classifier": "loaded",
            "detector": "loaded",
            "ink": "loaded",
        },
    }
    # D-23: loaded models are only probed, never warmed again from /ready.
    for model in web.container.models:
        model.warm_up.assert_not_called()


def test_ready_missing_model_returns_503_and_still_checks_rest(web):
    model = web.container.models[0]
    model.warm_up.side_effect = ModelUnavailableError("Missing")
    model.state.return_value = ModelState.MISSING
    response = web.client.get("/ready")
    assert response.status_code == 503
    assert response.json()["models"]["classifier"] == "missing"
    assert response.json()["status"] == "not_ready"
    for model in web.container.models:
        model.warm_up.assert_called_once()


def test_warmup_exception_cannot_claim_loaded(web):
    model = web.container.models[0]
    model.warm_up.side_effect = ModelUnavailableError("Unavailable")
    states = [ModelState.MISSING, ModelState.LOADED]  # probe, then state() after the failure
    model.state.side_effect = lambda: states.pop(0) if states else ModelState.LOADED
    assert web.client.get("/ready").json()["models"]["classifier"] == "error"


def test_missing_real_weights_do_not_prevent_startup(tmp_path):
    settings = Settings(
        _env_file=None,
        warmup_models=True,
        auth_enabled=False,
        api_keys=[],
        doc_classifier_model_path=tmp_path / "classifier.pt",
        signature_model_path=tmp_path / "signature.pt",
        ink_separator_model_path=tmp_path / "ink.pt",
        output_dir=tmp_path / "out",
    )
    container = build_container(settings)
    app = create_app(settings, container)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert set(ready.json()["models"].values()) == {"missing"}
    assert not (tmp_path / "out").exists()


def test_lifespan_cleanup_and_warmup(web):
    settings = web.settings.model_copy(update={"warmup_models": True})
    app = create_app(settings, web.container)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        web.container.artifact_store.cleanup_expired.assert_called_once()
        for model in web.container.models:
            model.warm_up.assert_called_once()


def test_logs_redact_personal_filename_and_keep_worker_context(web, make_pdf):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonRedactingFormatter())
    target = logging.getLogger("app.application.process_document")
    old_level = target.level
    target.setLevel(logging.INFO)
    target.addHandler(handler)
    try:
        response = web.client.post(
            "/api/v1/documents/upload",
            headers={
                "X-Correlation-ID": "req-redacted1",
                "X-API-Key": "private-key-test",
            },
            files={"files": ("PERSONA_PRUEBA_123456789.pdf", make_pdf().read_bytes())},
        )
    finally:
        target.removeHandler(handler)
        target.setLevel(old_level)
    assert response.status_code == 200
    output = stream.getvalue()
    assert "PERSONA_PRUEBA" not in output
    assert "123456789" not in output
    assert "private-key-test" not in output
    records = [json.loads(line) for line in output.splitlines()]
    assert records
    assert all(r["correlation_id"] == "req-redacted1" for r in records)
    assert all(re.fullmatch("doc-[a-f0-9]{10}", r["document_id"]) for r in records)


def test_artifact_route_uses_store_and_disables_caching(web, tmp_path):
    path = tmp_path / "test.png"
    _, png = cv2.imencode(".png", np.zeros((10, 10, 4), np.uint8))
    path.write_bytes(png)
    web.container.artifact_store.resolve.side_effect = None
    web.container.artifact_store.resolve.return_value = path
    response = web.client.get("/api/v1/artifacts/doc/run/test.png")
    assert response.status_code == 200
    assert response.content == path.read_bytes()
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"
    web.container.artifact_store.resolve.assert_called_once_with("doc", "run", "test.png")


def test_missing_artifact_returns_safe_404(web):
    response = web.client.get("/api/v1/artifacts/doc/run/missing.png")
    assert response.status_code == 404
    assert response.json() == {"detail": "Artefacto no encontrado", "message_code": "NOT_FOUND"}


def test_unexpected_error_has_generic_json_cors_and_correlation(web):
    web.container.drive.download_pdf.side_effect = RuntimeError("C:/secret/PII password=secret")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonRedactingFormatter())
    target = logging.getLogger("app.interfaces.api.app_factory")
    target.addHandler(handler)
    try:
        with TestClient(web.app, raise_server_exceptions=False) as client:
            response = client.get(
                "/api/v1/documents/drive/valid-file-id",
                headers={
                    "X-Correlation-ID": "req-failure1",
                    "Origin": "http://localhost:3000",
                },
            )
    finally:
        target.removeHandler(handler)
    assert response.status_code == 500
    assert response.json() == {
        "detail": "Error interno del servidor.",
        "message_code": "INTERNAL_ERROR",
    }
    assert response.headers["X-Correlation-ID"] == "req-failure1"
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
    record = json.loads(stream.getvalue())
    assert record["correlation_id"] == "req-failure1"
    assert record["message"] == "request_failed"
    assert "secret" not in stream.getvalue()
