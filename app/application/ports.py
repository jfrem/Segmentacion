"""Puertos que la capa de aplicacion exige a la infraestructura. CONTRATO CONGELADO.

Convenciones: las imagenes son np.ndarray uint8 (H, W, 3) en orden RGB, los indices de pagina
empiezan en 0 y los errores esperados son los de app/domain/errors.py. Las implementaciones de
ML deben admitir llamadas concurrentes desde varios hilos.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from app.domain.enums import ModelState
from app.domain.models import (
    AuditRunMetadata,
    ClassificationOutcome,
    DetectionCandidate,
    InkCrop,
    NativePageInfo,
    OrientationOutcome,
    StoredSignature,
)

if TYPE_CHECKING:
    import numpy as np

type ErpRow = dict[str, Any]


class LoadableModelPort(Protocol):
    """Ciclo de vida comun de los tres modelos .pt."""

    @property
    def model_version(self) -> str:
        """Nombre del archivo de pesos sin extension, p. ej. 'signature_v3_seg'."""
        ...

    def state(self) -> ModelState:
        """Estado actual sin provocar la carga."""
        ...

    def warm_up(self) -> None:
        """Carga los pesos si hace falta; idempotente. Lanza ModelUnavailableError."""
        ...


class DocumentClassifierPort(LoadableModelPort, Protocol):
    def classify(
        self, image_rgb: np.ndarray, page_text: str = "", has_text: bool = False
    ) -> ClassificationOutcome:
        """Clasifica la pagina. Si el modelo no esta disponible, rechaza en vez de lanzar."""
        ...


class SignatureDetectorPort(LoadableModelPort, Protocol):
    def detect(
        self, image_rgb: np.ndarray, confidence: float | None = None
    ) -> list[DetectionCandidate]:
        """Detecta con el umbral dado o el configurado. Lanza ModelUnavailableError."""
        ...


class InkSeparatorPort(LoadableModelPort, Protocol):
    def is_available(self) -> bool:
        """True si existe el archivo de pesos."""
        ...

    def predict_handwriting_mask(
        self,
        roi_rgb: np.ndarray,
        alpha_local: np.ndarray,
        norm_dark: np.ndarray,
        high_thresh: float = 0.50,
        low_thresh: float = 0.28,
    ) -> tuple[np.ndarray | None, bool]:
        """Devuelve (alpha filtrado, True), o (None, False) si no hay resultado fiable."""
        ...


class OrientationNormalizerPort(Protocol):
    def normalize(
        self, image_rgb: np.ndarray, detector: SignatureDetectorPort
    ) -> OrientationOutcome:
        """Detecta, prueba giros si la pagina parece rotada y devuelve la mejor orientacion."""
        ...


class SignatureExtractorPort(Protocol):
    def extract(
        self,
        image_rgb: np.ndarray,
        detection: DetectionCandidate,
        *,
        allow_header_strip: bool,
    ) -> InkCrop:
        """Aisla los trazos de la deteccion sobre fondo transparente, sin validar ni guardar."""
        ...


class PdfReaderPort(Protocol):
    def page_count(self, pdf_path: Path) -> int:
        """Numero de paginas (>= 1). Lanza PdfReadError si es ilegible o tiene 0 paginas."""
        ...

    def read_page(self, pdf_path: Path, page_index: int) -> tuple[NativePageInfo, str]:
        """Senales nativas y texto embebido. Lanza PdfReadError."""
        ...


class PdfRendererPort(Protocol):
    def render_page(
        self, pdf_path: Path, page_index: int, dpi: int, max_dimension: int
    ) -> np.ndarray:
        """Rasteriza la pagina a RGB con el lado mayor acotado. Lanza PdfReadError."""
        ...


class ArtifactStorePort(Protocol):
    """Guarda bajo <document_id>/<run_id>/. Ambos ids llegan ya saneados; si no, ValueError."""

    def save_signature(
        self,
        document_id: str,
        run_id: str,
        page_index: int,
        detection_index: int,
        class_name: str,
        crop: InkCrop,
    ) -> StoredSignature:
        """Guarda mascara y PNG RGBA y los verifica en disco.

        detection_index empieza en 1. Lanza ArtifactWriteError sin dejar archivos parciales.
        """
        ...

    def save_debug_image(
        self,
        document_id: str,
        run_id: str,
        page_index: int,
        image_rgb: np.ndarray,
        detections: Sequence[DetectionCandidate],
    ) -> str | None:
        """Guarda el JPG anotado y devuelve su URL, o None si la exportacion esta desactivada."""
        ...

    def save_metadata(self, metadata: AuditRunMetadata) -> None:
        """Escribe metadata.json de la ejecucion."""
        ...

    def resolve(self, document_id: str, run_id: str, filename: str) -> Path:
        """Ruta de un artefacto existente. Lanza RecordNotFoundError si no existe o es insegura."""
        ...

    def cleanup_expired(self, now: float | None = None) -> int:
        """Borra archivos con mas edad que el TTL y carpetas vacias; devuelve cuantos archivos."""
        ...


class ErpRepositoryPort(Protocol):
    """Acceso a SQL Server. Las filas usan los nombres de columna del ERP y son serializables."""

    def get_adjuntos(self, dis_det_nro: str) -> list[ErpRow]:
        """Filas con DisId, DisDetId, AdjDisNom, AdjDisDoc y AdjDisDocUrl. IntegrationError.

        DisId puede llegar con relleno de espacios (columnas CHAR) o nulo, y DisDetId puede ser
        nulo: el repositorio no los normaliza. `QueryDispensacionUseCase.completa` agrupa por
        DisId sin espacios y omite (con aviso y `FacturasError`) las claves vacias.
        """
        ...

    def get_facturas(self, dis_id: str, dis_det_id: int) -> list[ErpRow]:
        """Facturas de un detalle de dispensacion, ordenadas por FacNro. IntegrationError.

        Recibe claves ya normalizadas y no vacias: quien llama no debe pasar DisId nulo o con
        relleno ni DisDetId nulo (una comparacion con NULL no devuelve filas, sin error).
        """
        ...

    def update_firma(
        self,
        dis_id: str,
        dis_det_id: int,
        dis_det_fac_fac_sec: str,
        firma_base64: str,
        firma_blob: bytes,
        usuario: str,
    ) -> int:
        """Actualiza la firma en una transaccion; devuelve filas afectadas. IntegrationError."""
        ...


class SoapDocumentPort(Protocol):
    def fetch_document_url(self, fac_nro: str, timeout: float | None = None) -> str | None:
        """RutaUrl del documento de la factura, o None si no hay. Lanza IntegrationError.

        `timeout` (segundos) es el presupuesto TOTAL de esta llamada; None usa el del cliente.
        """
        ...


class DriveDownloadPort(Protocol):
    def download_pdf(self, file_id: str, max_size: int) -> bytes:
        """Descarga un PDF publico y valida tamano y cabecera.

        Lanza InvalidInputError (id mal formado), PayloadTooLargeError o IntegrationError.
        """
        ...
