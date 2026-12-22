import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from app.domain.errors import PdfReadError
from app.infrastructure.pdf import pymupdf_adapter
from app.infrastructure.pdf.pymupdf_adapter import PyMuPdfDocumentService
from app.infrastructure.pdf.signature_applicator import SignatureApplicator


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "two_pages.pdf"
    doc = pymupdf.open()
    doc.new_page(width=300, height=200).insert_text((20, 40), "Acta de Entrega")
    doc.new_page(width=300, height=200)
    doc.save(str(path))
    doc.close()
    return path


def test_page_count_and_read_page_of_valid_pdf(two_page_pdf: Path):
    service = PyMuPdfDocumentService()

    assert service.page_count(two_page_pdf) == 2

    info, text = service.read_page(two_page_pdf, 0)
    assert info.page_count == 2
    assert info.has_text is True
    assert "Acta de Entrega" in text
    assert info.image_count == 0

    blank_info, blank_text = service.read_page(two_page_pdf, 1)
    assert blank_info.has_text is False
    assert blank_text.strip() == ""


def test_render_page_returns_rgb_uint8_array(two_page_pdf: Path):
    image = PyMuPdfDocumentService().render_page(two_page_pdf, 0, dpi=144, max_dimension=2800)

    assert isinstance(image, np.ndarray)
    assert image.dtype == np.uint8
    assert image.shape == (400, 600, 3)
    assert image.min() >= 0


def test_render_page_bounds_the_larger_side(two_page_pdf: Path):
    image = PyMuPdfDocumentService().render_page(two_page_pdf, 0, dpi=300, max_dimension=500)

    assert max(image.shape[:2]) <= 501
    assert max(image.shape[:2]) >= 499


def test_corrupt_pdf_raises_pdf_read_error(tmp_path: Path):
    bad = tmp_path / "corrupt.pdf"
    bad.write_bytes(b"esto no es un pdf")
    service = PyMuPdfDocumentService()

    with pytest.raises(PdfReadError) as excinfo:
        service.page_count(bad)
    assert str(bad) not in excinfo.value.detail
    with pytest.raises(PdfReadError):
        service.read_page(bad, 0)
    with pytest.raises(PdfReadError):
        service.render_page(bad, 0, 200, 2800)


def test_missing_pdf_raises_pdf_read_error(tmp_path: Path):
    with pytest.raises(PdfReadError):
        PyMuPdfDocumentService().page_count(tmp_path / "missing.pdf")


def _track_concurrency(monkeypatch):
    """Envuelve `pymupdf.open` para medir cuantos documentos hay abiertos a la vez."""
    state = {"open": 0, "max": 0}
    guard = threading.Lock()
    real_open = pymupdf.open

    class TrackedDoc:
        def __init__(self, doc):
            self._doc = doc

        def close(self):
            with guard:
                state["open"] -= 1
            self._doc.close()

        def __getattr__(self, name):
            return getattr(self._doc, name)

        def __len__(self):
            return len(self._doc)

        def __getitem__(self, index):
            time.sleep(0.01)  # ensancha la ventana de solapamiento si no hubiera candado
            return self._doc[index]

    def tracked_open(*args, **kwargs):
        doc = real_open(*args, **kwargs)
        with guard:
            state["open"] += 1
            state["max"] = max(state["max"], state["open"])
        return TrackedDoc(doc)

    monkeypatch.setattr(pymupdf_adapter.pymupdf, "open", tracked_open)
    return state


def test_concurrent_calls_from_two_threads_never_overlap(two_page_pdf: Path, monkeypatch):
    """A-1: open..close de PyMuPDF se serializa entre hilos."""
    state = _track_concurrency(monkeypatch)
    service = PyMuPdfDocumentService()
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def work():
        try:
            barrier.wait()
            for _ in range(5):
                assert service.page_count(two_page_pdf) == 2
                service.read_page(two_page_pdf, 0)
                service.render_page(two_page_pdf, 1, 72, 500)
        except BaseException as exc:  # noqa: BLE001 - se reporta en el hilo principal
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors
    assert state["max"] == 1
    assert state["open"] == 0


def test_stamp_on_pdf_shares_the_pymupdf_lock(two_page_pdf: Path, tmp_path: Path):
    sig = np.zeros((20, 60, 4), dtype=np.uint8)
    sig[5:15, 5:55] = (0, 0, 128, 255)
    sig_path = tmp_path / "sig.png"
    cv2.imwrite(str(sig_path), sig)
    finished = threading.Event()

    def stamp():
        SignatureApplicator.stamp_on_pdf(two_page_pdf, sig_path, tmp_path / "out.pdf", 0)
        finished.set()

    with pymupdf_adapter.PYMUPDF_LOCK:
        thread = threading.Thread(target=stamp)
        thread.start()
        assert not finished.wait(timeout=0.5)  # bloqueado mientras otro hilo usa PyMuPDF
    assert finished.wait(timeout=30)
    thread.join(timeout=30)
    assert (tmp_path / "out.pdf").exists()


@pytest.mark.parametrize("page_index", [-1, 2, 99])
def test_page_index_out_of_range_raises(two_page_pdf: Path, page_index: int):
    service = PyMuPdfDocumentService()

    with pytest.raises(PdfReadError):
        service.read_page(two_page_pdf, page_index)
    with pytest.raises(PdfReadError):
        service.render_page(two_page_pdf, page_index, 200, 2800)


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".tiff"])
def test_native_image_formats_read_and_render(tmp_path: Path, suffix: str):
    path = tmp_path / f"sample{suffix}"
    bgr = np.full((120, 200, 3), 240, dtype=np.uint8)
    bgr[30:80, 40:160] = (180, 40, 20)
    assert cv2.imwrite(str(path), bgr)

    service = PyMuPdfDocumentService()
    assert service.page_count(path) == 1
    info, text = service.read_page(path, 0)
    assert info.page_count == 1
    assert info.image_count == 1
    assert info.has_text is False
    assert text == ""

    rgb = service.render_page(path, 0, dpi=200, max_dimension=2800)
    assert rgb.shape == (120, 200, 3)
    assert rgb[50, 100, 0] < 35 and rgb[50, 100, 2] > 160

    downscaled = service.render_page(path, 0, dpi=200, max_dimension=100)
    assert max(downscaled.shape[:2]) == 100


def test_corrupt_image_raises_pdf_read_error(tmp_path: Path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not-a-png")
    with pytest.raises(PdfReadError):
        PyMuPdfDocumentService().page_count(bad)
