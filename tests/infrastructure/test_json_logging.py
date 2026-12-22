import io
import json
import logging

import httpx
import pytest

from app.infrastructure.logging import (
    JsonRedactingFormatter,
    configure_logging,
    get_correlation_id,
    loggable_document_id,
    reset_correlation_id,
    set_correlation_id,
)


def _emit(message: str, *, level: int = logging.INFO, exc_info=None, **extra) -> dict:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonRedactingFormatter())
    logger = logging.getLogger("tests.json_logging")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    logger.log(level, message, exc_info=exc_info, extra=extra)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


def test_line_is_json_with_base_fields():
    payload = _emit("pipeline_done", status="SIGNATURE_FOUND", processing_time_ms=420)

    assert payload["level"] == "INFO"
    assert payload["logger"] == "tests.json_logging"
    assert payload["message"] == "pipeline_done"
    assert payload["status"] == "SIGNATURE_FOUND"
    assert payload["processing_time_ms"] == 420
    assert payload["correlation_id"] is None
    assert payload["timestamp"].endswith("+00:00")


def test_correlation_id_is_included_and_reset():
    token = set_correlation_id("req-abcd1234")
    try:
        assert get_correlation_id() == "req-abcd1234"
        assert _emit("evento")["correlation_id"] == "req-abcd1234"
    finally:
        reset_correlation_id(token)
    assert get_correlation_id() is None


def test_only_allowed_extra_fields_are_kept():
    payload = _emit(
        "evento",
        run_id="abcd1234",
        stage_ms={"detect": 12},
        patient_name="Maria Perez",
        cedula="1030644845",
        password="x",
    )

    assert payload["run_id"] == "abcd1234"
    assert payload["stage_ms"] == {"detect": 12}
    assert "patient_name" not in payload
    assert "cedula" not in payload
    assert "password" not in payload
    assert "Maria" not in json.dumps(payload)


def test_document_id_dispensation_number_is_kept_and_other_values_are_hashed():
    assert _emit("evento", document_id="D14261007021")["document_id"] == "D14261007021"

    hashed = _emit("evento", document_id="MARIA_PEREZ_1030644845")["document_id"]
    assert hashed.startswith("doc-")
    assert len(hashed) == len("doc-") + 10
    assert "MARIA" not in hashed
    assert hashed == loggable_document_id("MARIA_PEREZ_1030644845")


def test_application_anonymized_id_is_not_hashed_again():
    from app.application.identifiers import document_id_from_filename

    api_id = document_id_from_filename("MARIA_PEREZ_1030644845.pdf")
    assert api_id.startswith("doc-")
    assert _emit("evento", document_id=api_id)["document_id"] == api_id


def test_message_redacts_digits_secrets_and_base64():
    blob = "A" * 120
    payload = _emit(
        f"cedula 1030644845 api_key=abc123 PWD=secreto; password=hunter2 data {blob} fin 12345"
    )
    message = payload["message"]

    assert "1030644845" not in message
    assert "abc123" not in message
    assert "secreto" not in message
    assert "hunter2" not in message
    assert blob not in message
    assert "12345" in message  # solo 5 digitos: no se oculta


def test_exception_logs_type_and_frames_but_not_message():
    try:
        raise ValueError("Paciente Maria Perez, cedula 1030644845")
    except ValueError:
        import sys

        payload = _emit("fallo", level=logging.ERROR, exc_info=sys.exc_info())

    assert payload["error_type"] == "ValueError"
    assert any("test_json_logging.py:" in frame for frame in payload["frames"])
    assert "Maria" not in json.dumps(payload)
    assert "1030644845" not in json.dumps(payload)


@pytest.fixture
def restore_logging():
    """Devuelve el logging global al estado previo (configure_logging lo modifica)."""
    root = logging.getLogger()
    names = ("httpx", "httpcore", "ultralytics")
    saved = {
        "handlers": list(root.handlers),
        "level": root.level,
        "loggers": {
            n: (logging.getLogger(n).level, list(logging.getLogger(n).handlers),
                logging.getLogger(n).propagate)
            for n in names
        },
    }
    yield
    root.handlers = saved["handlers"]
    root.setLevel(saved["level"])
    for name, (level, handlers, propagate) in saved["loggers"].items():
        target = logging.getLogger(name)
        target.setLevel(level)
        target.handlers = handlers
        target.propagate = propagate
    logging.getLogger("uvicorn.access").disabled = False
    logging.getLogger("uvicorn.access").propagate = True


def test_httpx_does_not_log_the_drive_file_id_to_the_root_log(monkeypatch, restore_logging):
    """A-2: httpx registra en INFO la URL completa; con configure_logging no debe salir."""
    from app.infrastructure.erp import drive_client
    from app.infrastructure.erp.drive_client import GoogleDrivePdfClient

    file_id = "1NqeMqBkCd2Gkr1WKf468d3kV2faeFePU"
    real_client = httpx.Client
    monkeypatch.setattr(
        drive_client.httpx,
        "Client",
        lambda **kw: real_client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"%PDF-1.4 x")),
            **kw,
        ),
    )

    configure_logging("INFO")
    stream = io.StringIO()
    capture = logging.StreamHandler(stream)
    capture.setFormatter(JsonRedactingFormatter())
    logging.getLogger().addHandler(capture)

    assert GoogleDrivePdfClient().download_pdf(file_id, 1000).startswith(b"%PDF-")

    output = stream.getvalue()
    assert "drive_download_done" in output  # el log propio sigue funcionando
    assert file_id not in output
    assert "drive.google.com" not in output
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING


def test_httpx_leaks_the_file_id_without_configure_logging(monkeypatch, restore_logging, caplog):
    """Control del test anterior: sin la configuracion, el id si saldria (httpx en INFO)."""
    logging.getLogger("httpx").setLevel(logging.NOTSET)
    with caplog.at_level(logging.INFO):
        client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
        client.get("https://drive.google.com/uc?export=download&id=SECRETFILEID123")
    assert "SECRETFILEID123" in caplog.text


def test_configure_logging_routes_ultralytics_to_the_json_root(restore_logging):
    """B-10: el logger de ultralytics (propagate=False, handler propio) pasa al JSON raiz."""
    ultra = logging.getLogger("ultralytics")
    ultra.addHandler(logging.StreamHandler(io.StringIO()))
    ultra.propagate = False

    configure_logging("INFO")
    assert ultra.handlers == []
    assert ultra.propagate is True

    stream = io.StringIO()
    capture = logging.StreamHandler(stream)
    capture.setFormatter(JsonRedactingFormatter())
    logging.getLogger().addHandler(capture)
    ultra.setLevel(logging.INFO)
    ultra.info("Ultralytics test message")

    payload = json.loads(stream.getvalue().splitlines()[-1])
    assert payload["logger"] == "ultralytics"
    assert payload["message"] == "Ultralytics test message"


def test_configure_logging_disables_uvicorn_access_and_is_idempotent():
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    try:
        configure_logging("WARNING")
        configure_logging("WARNING")

        marked = [h for h in root.handlers if getattr(h, "_segmentacion_json_handler", False)]
        assert len(marked) == 1
        assert isinstance(marked[0].formatter, JsonRedactingFormatter)
        assert root.level == logging.WARNING
        access = logging.getLogger("uvicorn.access")
        assert access.disabled is True
        assert access.propagate is False
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        logging.getLogger("uvicorn.access").disabled = False
        logging.getLogger("uvicorn.access").propagate = True
