import base64

import cv2
import numpy as np
import pytest

from app.domain.enums import DocumentType
from app.domain.errors import (
    IntegrationError,
    InvalidInputError,
    ModelUnavailableError,
    PayloadTooLargeError,
)
from app.domain.models import ClassificationOutcome, DocumentValidation

BASE = "/api/v1/documents"


def _collect_paths(routes):
    paths = set()
    for route in routes:
        if getattr(route, "path", None):
            paths.add(route.path)
        for name in ("router", "original_router"):
            nested = getattr(route, name, None)
            if nested is not None:
                paths.update(_collect_paths(nested.routes))
    return paths


def test_registers_versioned_routes_and_no_legacy_aliases(web):
    expected = {
        "/",
        "/health",
        "/ready",
        "/api/v1/erp/adjuntos",
        "/api/v1/erp/facturas",
        "/api/v1/erp/dispensaciones/{dis_det_nro}/completa",
        "/api/v1/erp/dispensaciones/firma",
        f"{BASE}/drive/{{file_id}}",
        f"{BASE}/analyze",
        f"{BASE}/upload",
        "/ws/detect",
        "/api/v1/artifacts/{document_id}/{run_id}/{filename}",
    }
    paths = _collect_paths(web.app.routes)
    assert expected.issubset(paths)
    assert not paths.intersection({"/analyze", "/analyze-document", "/upload", "/predictions"})
    assert (expected - {"/ws/detect"}).issubset(web.app.openapi()["paths"])


def test_root_serves_original_console(web):
    response = web.client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "disDetNroInput" in response.text
    assert "D92261000140" in response.text
    assert 'id="apiKeyInput"' not in response.text
    assert "/static/dev-ui.js?v=10" in response.text


@pytest.mark.parametrize(
    "path,status,message",
    [
        ("assets/nonexistent_document_12345.pdf", 404, "Archivo PDF no encontrado"),
        ("../../Windows/System32/drivers/etc/hosts", 400, "Acceso denegado"),
        ("requirements.txt", 400, "Solo se permiten archivos PDF, PNG, JPEG o TIFF"),
        ("  ", 400, "Ruta de archivo no proporcionada"),
    ],
)
def test_analyze_path_validation(web, path, status, message):
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": path})
    assert response.status_code == status
    assert message in response.json()["detail"]


def test_analyze_default_scans_all_pages_and_supports_index(web, make_pdf):
    path = make_pdf(("ONE", "TWO"))
    result = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(path)})
    assert result.status_code == 200
    assert result.json()["pages_analyzed"] == 2
    result = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(path), "page_index": 1})
    assert result.status_code == 200
    assert result.json()["page_index"] == 1
    assert result.json()["pages_analyzed"] == 1
    result = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(path), "page_index": 2})
    assert result.status_code == 422


def test_analyze_processing_error_returns_generic_500(web, make_pdf):
    web.pipeline.renderer.render_page.side_effect = RuntimeError("C:/secret/patient.pdf")
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(make_pdf())})
    assert response.status_code == 500
    assert response.json() == {
        "detail": {"error": "Error interno procesando el documento.", "status": "PROCESSING_ERROR"},
        "message_code": "PROCESSING_ERROR",
    }


@pytest.mark.parametrize(
    "filename,content,message,code",
    [
        (
            "notes.txt",
            b"plain text",
            "Solo se aceptan archivos PDF, PNG, JPEG o TIFF",
            "INVALID_FILE_TYPE",
        ),
        (
            "fake_image.png",
            b"\x89PNG\r\n\x1a\nfakeimagecontent",
            "no corresponde a una imagen válida",
            "INVALID_DOCUMENT",
        ),
        (
            "malicious.pdf",
            b"NOT_A_REAL_PDF_HEADER_CONTENT",
            "no corresponde a un documento PDF válido",
            "INVALID_DOCUMENT",
        ),
    ],
)
def test_upload_invalid_file_is_per_item_error(web, filename, content, message, code):
    response = web.client.post(f"{BASE}/upload", files=[("files", (filename, content))])
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 1
    assert results[0]["status"] == "ERROR"
    assert results[0]["message_code"] == code
    assert message in results[0]["error"]


def test_upload_blocks_too_many_files(web):
    response = web.client.post(
        f"{BASE}/upload",
        files=[
            ("files", (f"doc_{i}.pdf", b"%PDF-1.4 sample", "application/pdf")) for i in range(12)
        ],
    )
    assert response.status_code == 400
    assert "Excedido el número máximo de archivos permitidos" in response.json()["detail"]


def test_upload_blocks_oversize_file(app_builder):
    web = app_builder(settings_changes={"max_upload_size_bytes": 16})
    response = web.client.post(
        f"{BASE}/upload", files={"files": ("test.pdf", b"%PDF-" + b"x" * 20)}
    )
    assert response.status_code == 200
    assert response.json()["results"][0]["status"] == "ERROR"
    assert "tamaño máximo" in response.json()["results"][0]["error"]
    web.pipeline.renderer.render_page.assert_not_called()


def test_upload_scans_multipage_unknown_pdf(web, make_pdf):
    web.pipeline.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        DocumentValidation(DocumentType.UNKNOWN, False, 0.99, 0, None, "classified_as_unknown"),
        image,
    )
    path = make_pdf(("FORMULA MEDICA PAG 1", "FORMULA MEDICA PAG 2"))
    response = web.client.post(
        f"{BASE}/upload",
        files=[
            ("files", ("two_page_formula.pdf", path.read_bytes(), "application/pdf")),
        ],
    )
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["status"] == "DOCUMENT_REJECTED"
    assert result["total_pages"] == 2
    assert result["pages_analyzed"] == 2
    assert result["bbox"] == {"x": 0, "y": 0, "width": 0, "height": 0}
    assert result["confidence"] == 0.0
    assert result["mask_url"] is result["segmented_image_url"] is result["debug_image_url"] is None


def test_upload_success_has_identifiers_safe_urls_and_temp_deleted(web, make_pdf, detection):
    web.pipeline.detector.detect.return_value = [detection()]
    path = make_pdf()
    response = web.client.post(
        f"{BASE}/upload",
        files={
            "files": ("D14261007021_DISPENSA.pdf", path.read_bytes(), "application/pdf"),
        },
    )
    assert response.status_code == 200
    data = response.json()["results"][0]
    assert data["document_id"] == "D14261007021"
    assert len(data["run_id"]) == 8
    assert data["status"] == "SIGNATURE_FOUND"
    assert data["correlation_id"] == response.headers["X-Correlation-ID"]
    assert data["class"] == "Firma"
    assert data["extracted_signatures"][0]["class"] == "Firma"
    assert isinstance(data["detections"][0]["bbox"], dict)
    assert data["segmented_image_url"].startswith("/api/v1/artifacts/D14261007021/")
    temp_path = web.pipeline.reader.page_count.call_args.args[0]
    assert temp_path != path
    assert not temp_path.exists()
    for key in ("mask", "segmented_image", "debug_image", "pdf_path", "native_info"):
        assert key not in data
    assert str(temp_path) not in response.text
    assert str(path) not in response.text


def test_temp_deleted_even_when_unexpected_error_and_next_upload_continues(
    web, make_pdf, monkeypatch
):
    paths = []
    real = web.pipeline.use_case.process

    def process(path, **kwargs):
        paths.append(path)
        if len(paths) == 1:
            raise RuntimeError("C:/secret/patient.pdf")
        return real(path, **kwargs)

    monkeypatch.setattr(web.pipeline.use_case, "process", process)
    content = make_pdf().read_bytes()
    response = web.client.post(
        f"{BASE}/upload",
        files=[
            ("files", ("first.pdf", content)),
            ("files", ("second.pdf", content)),
        ],
    )
    assert response.status_code == 200
    assert response.json()["results"][0]["status"] == "ERROR"
    assert response.json()["results"][1]["status"] != "ERROR"
    assert len(paths) == 2
    assert all(not path.exists() for path in paths)
    assert "C:/secret" not in response.text


@pytest.mark.parametrize(
    "error,status",
    [
        (InvalidInputError("Identificador inválido"), 422),
        (PayloadTooLargeError("Archivo demasiado grande"), 413),
        (IntegrationError("Google Drive no devolvió un PDF", service="drive"), 502),
        (ModelUnavailableError("Modelo no disponible"), 503),
    ],
)
def test_error_translation(web, error, status):
    web.container.drive.download_pdf.side_effect = error
    response = web.client.get(f"{BASE}/drive/1NqeMqBkCd2Gkr1WKf468d3kV2faeFePU")
    assert response.status_code == status
    assert response.json()["detail"] == error.detail


def test_drive_invalid_id_and_valid_pdf(web):
    assert web.client.get(f"{BASE}/drive/bad").status_code == 422
    response = web.client.get(f"{BASE}/drive/1NqeMqBkCd2Gkr1WKf468d3kV2faeFePU")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == b"%PDF-1.4 sample"


def test_validation_errors_do_not_echo_paths_or_signature(web):
    response = web.client.post(
        f"{BASE}/analyze",
        json={"pdf_path": "C:/private/patient.pdf", "output_dir": "C:/secret/output"},
    )
    assert response.status_code == 422
    assert "C:/" not in response.text
    assert all("input" not in error for error in response.json()["detail"])


def test_analyze_signature_response_matches_upload_schema(web, make_pdf, detection):
    web.pipeline.detector.detect.return_value = [detection()]
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(make_pdf())})
    assert response.status_code == 200
    data = response.json()
    assert data["class"] == "Firma"
    assert data["classifier_version"] == "fake_classifier"
    assert data["quality"]
    assert data["pdf_native"]
    assert data["pages_summary"]


def test_no_metadata_for_processing_error(web, tmp_path):
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"%PDF-corrupt")
    response = web.client.post(f"{BASE}/analyze", json={"pdf_path": str(path)})
    assert response.status_code == 500
    web.pipeline.store.save_metadata.assert_not_called()


def _sample_image_bytes(suffix: str) -> bytes:
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Firma", (120, 320), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.0, (20, 40, 160), 3)
    ok, buf = cv2.imencode(suffix, img)
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".tiff"])
def test_upload_accepts_native_images_and_emits_normalized_bbox_and_color(
    web, detection, suffix
):
    web.pipeline.detector.detect.return_value = [detection()]
    response = web.client.post(
        f"{BASE}/upload",
        files={"files": (f"sample{suffix}", _sample_image_bytes(suffix))},
    )
    assert response.status_code == 200
    data = response.json()["results"][0]
    assert data["status"] == "SIGNATURE_FOUND"
    assert data["bbox_normalized"] is not None
    assert all(0.0 <= v <= 1.0 for v in data["bbox_normalized"])
    assert data["signature_color"] is not None
    assert len(data["signature_color"]) == 3
    assert data["image_base64"] is None
    assert data["mask_base64"] is None


def test_inline_base64_and_generic_document_mode_on_upload_and_analyze(
    web, make_pdf, detection
):
    web.pipeline.detector.detect.return_value = [detection()]
    web.pipeline.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        DocumentValidation(DocumentType.UNKNOWN, False, 0.99, 0, None, "classified_as_unknown"),
        image,
    )
    pdf_path = make_pdf(("CONTRATO PRIVADO",))

    # Por defecto strict_acta rechaza UNKNOWN
    strict_res = web.client.post(
        f"{BASE}/analyze",
        json={"pdf_path": str(pdf_path)},
    )
    assert strict_res.status_code == 200
    assert strict_res.json()["status"] == "DOCUMENT_REJECTED"

    # En modo generic omite la compuerta del clasificador y devuelve base64 si se solicita
    gen_res = web.client.post(
        f"{BASE}/analyze",
        json={
            "pdf_path": str(pdf_path),
            "document_mode": "generic",
            "inline_base64": True,
        },
    )
    assert gen_res.status_code == 200
    gen = gen_res.json()
    assert gen["status"] == "SIGNATURE_FOUND"
    assert gen["document_mode"] == "generic"
    assert gen["document_type"] == "GENERIC"
    assert gen["route"] == "GENERIC_DOCUMENT_EXTRACTION"
    assert base64.b64decode(gen["image_base64"]).startswith(b"\x89PNG\r\n\x1a\n")
    assert base64.b64decode(gen["mask_base64"]).startswith(b"\x89PNG\r\n\x1a\n")

    up_res = web.client.post(
        f"{BASE}/upload?document_mode=generic&inline_base64=true",
        files={"files": ("contrato.png", _sample_image_bytes(".png"))},
    )
    assert up_res.status_code == 200
    up = up_res.json()["results"][0]
    assert up["status"] == "SIGNATURE_FOUND"
    assert up["document_type"] == "GENERIC"
    assert base64.b64decode(up["image_base64"]).startswith(b"\x89PNG\r\n\x1a\n")


def test_http_errors_include_stable_message_code(web):
    res_422 = web.client.post(f"{BASE}/analyze", json={})
    assert res_422.status_code == 422
    assert res_422.json()["message_code"] == "VALIDATION_ERROR"

    web.container.drive.download_pdf.side_effect = ModelUnavailableError("Modelo no disponible")
    res_503 = web.client.get(f"{BASE}/drive/1NqeMqBkCd2Gkr1WKf468d3kV2faeFePU")
    assert res_503.status_code == 503
    assert res_503.json()["message_code"] == "MODEL_UNAVAILABLE"
