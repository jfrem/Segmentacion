"""Lectura y rasterizado de PDFs con PyMuPDF.

Implementa `PdfReaderPort` y `PdfRendererPort`. Los errores se traducen a `PdfReadError`
con un detalle generico: nunca incluye la ruta ni el mensaje original.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from app.domain.enums import SUPPORTED_DOCUMENT_SUFFIXES, SUPPORTED_IMAGE_SUFFIXES
from app.domain.errors import PdfReadError
from app.domain.models import NativePageInfo

logger = logging.getLogger(__name__)

# MuPDF corre en modo monohilo: todo open..close se serializa con este candado, que
# comparte `SignatureApplicator.stamp_on_pdf`.
PYMUPDF_LOCK = threading.Lock()

__all__ = [
    "PYMUPDF_LOCK",
    "PyMuPdfDocumentService",
    "SUPPORTED_DOCUMENT_SUFFIXES",
    "SUPPORTED_IMAGE_SUFFIXES",
]

_OPEN_ERROR = "No se pudo abrir el PDF"
_IMAGE_OPEN_ERROR = "No se pudo abrir la imagen"
_PAGE_ERROR = "Indice de pagina fuera de rango"
_RENDER_ERROR = "No se pudo renderizar la pagina del PDF"


class PyMuPdfDocumentService:
    """Servicio de documentos PDF e imagenes (PNG, JPEG, TIFF): conteo, senales y rasterizado."""

    @staticmethod
    def _is_image(path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES

    @staticmethod
    def _load_image_pages(path: Path) -> list[np.ndarray]:
        ok, mats = cv2.imreadmulti(str(path), flags=cv2.IMREAD_COLOR)
        if not ok or not mats:
            logger.warning("image_open_failed")
            raise PdfReadError(_IMAGE_OPEN_ERROR)
        return mats

    @classmethod
    def _load_image_page(cls, path: Path, page_index: int) -> tuple[int, np.ndarray]:
        pages = cls._load_image_pages(path)
        if page_index < 0 or page_index >= len(pages):
            raise PdfReadError(_PAGE_ERROR)
        return len(pages), pages[page_index]

    @staticmethod
    def _open(pdf_path: Path) -> pymupdf.Document:
        try:
            return pymupdf.open(str(pdf_path))
        except Exception as exc:
            logger.warning("pdf_open_failed", extra={"error_type": type(exc).__name__})
            raise PdfReadError(_OPEN_ERROR) from exc

    def page_count(self, pdf_path: Path) -> int:
        if self._is_image(pdf_path):
            return len(self._load_image_pages(pdf_path))
        with PYMUPDF_LOCK:
            return self._page_count(pdf_path)

    def read_page(self, pdf_path: Path, page_index: int) -> tuple[NativePageInfo, str]:
        if self._is_image(pdf_path):
            total_pages, _ = self._load_image_page(pdf_path, page_index)
            return NativePageInfo(total_pages, 1, 0, False), ""
        with PYMUPDF_LOCK:
            return self._read_page(pdf_path, page_index)

    def render_page(
        self, pdf_path: Path, page_index: int, dpi: int, max_dimension: int
    ) -> np.ndarray:
        if self._is_image(pdf_path):
            _, page_bgr = self._load_image_page(pdf_path, page_index)
            rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            if max_dimension and max_dimension > 0 and max(height, width) > max_dimension:
                scale = max_dimension / float(max(height, width))
                new_w = max(1, int(round(width * scale)))
                new_h = max(1, int(round(height * scale)))
                return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            return rgb
        with PYMUPDF_LOCK:
            return self._render_page(pdf_path, page_index, dpi, max_dimension)

    def _page_count(self, pdf_path: Path) -> int:
        doc = self._open(pdf_path)
        try:
            count = len(doc)
        except Exception as exc:
            logger.warning("pdf_open_failed", extra={"error_type": type(exc).__name__})
            raise PdfReadError(_OPEN_ERROR) from exc
        finally:
            doc.close()
        if count < 1:
            raise PdfReadError("El PDF no tiene paginas")
        return count

    def _read_page(self, pdf_path: Path, page_index: int) -> tuple[NativePageInfo, str]:
        doc = self._open(pdf_path)
        try:
            page_count = len(doc)
            if page_index < 0 or page_index >= page_count:
                raise PdfReadError(_PAGE_ERROR)

            page = doc[page_index]
            images = page.get_images(full=True)
            drawings = page.get_drawings()
            text = page.get_text() or ""
            info = NativePageInfo(
                page_count=page_count,
                image_count=len(images),
                vector_object_count=len(drawings),
                has_text=len(text.strip()) > 0,
            )
            return info, text
        except PdfReadError:
            raise
        except Exception as exc:
            logger.warning("pdf_read_failed", extra={"error_type": type(exc).__name__})
            raise PdfReadError(_OPEN_ERROR) from exc
        finally:
            doc.close()

    def _render_page(
        self, pdf_path: Path, page_index: int, dpi: int, max_dimension: int
    ) -> np.ndarray:
        doc = self._open(pdf_path)
        try:
            if page_index < 0 or page_index >= len(doc):
                raise PdfReadError(_PAGE_ERROR)
            page = doc[page_index]

            # 72 es el DPI estandar de PDF.
            zoom = dpi / 72
            if max_dimension and max_dimension > 0:
                max_page_side = max(page.rect.width, page.rect.height)
                if max_page_side > 0 and (max_page_side * zoom) > max_dimension:
                    zoom = max_dimension / max_page_side
            matrix = pymupdf.Matrix(zoom, zoom)

            pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
            rows = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
            return rows[:, : pix.width * 3].reshape(pix.height, pix.width, 3).copy()
        except PdfReadError:
            raise
        except Exception as exc:
            logger.warning("pdf_render_failed", extra={"error_type": type(exc).__name__})
            raise PdfReadError(_RENDER_ERROR) from exc
        finally:
            doc.close()
