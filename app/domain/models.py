"""Modelos inmutables de dominio. CONTRATO CONGELADO.

Para "modificar" una instancia se usa `dataclasses.replace`. La serializacion JSON (p. ej.
`class_name` -> `class`) vive en `interfaces/api/schemas.py`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from app.domain import geometry
from app.domain.enums import (
    DetectionDecision,
    DocumentMode,
    DocumentSourceKind,
    DocumentType,
    ExtractionRejectionReason,
    LiveStatus,
    ProcessingStatus,
)

if TYPE_CHECKING:
    import numpy as np

type Polygon = tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Caja en pixeles de imagen. Es iterable como (x, y, width, height)."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width < 0 or self.height < 0:
            raise ValueError("BoundingBox requiere width >= 0 y height >= 0")

    def __iter__(self) -> Iterator[int]:
        return iter((self.x, self.y, self.width, self.height))

    @classmethod
    def from_xywh(cls, values: Iterable[float]) -> BoundingBox:
        x, y, width, height = values
        return cls(int(x), int(y), int(width), int(height))

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def area(self) -> int:
        return self.width * self.height

    def iou(self, other: BoundingBox) -> float:
        return geometry.compute_iou(self, other)

    def union(self, other: BoundingBox) -> BoundingBox:
        """Menor caja que contiene a ambas."""
        x = min(self.x, other.x)
        y = min(self.y, other.y)
        return BoundingBox(
            x, y, max(self.right, other.right) - x, max(self.bottom, other.bottom) - y
        )

    def translated(self, dx: int, dy: int) -> BoundingBox:
        return BoundingBox(self.x + dx, self.y + dy, self.width, self.height)

    def normalized(
        self, image_width: int, image_height: int
    ) -> tuple[float, float, float, float]:
        """Devuelve [left, top, right, bottom] normalizado en [0.0, 1.0]."""
        if image_width <= 0 or image_height <= 0 or self.width <= 0 or self.height <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        left = max(0.0, min(1.0, self.x / float(image_width)))
        top = max(0.0, min(1.0, self.y / float(image_height)))
        right = max(left, min(1.0, self.right / float(image_width)))
        bottom = max(top, min(1.0, self.bottom / float(image_height)))
        return (round(left, 6), round(top, 6), round(right, 6), round(bottom, 6))


@dataclass(frozen=True, slots=True)
class DetectionCandidate:
    """Deteccion del modelo, antes (RAW) o despues de pasar por una politica."""

    class_name: str
    confidence: float
    bbox: BoundingBox
    class_id: int | None = None
    polygon: Polygon | None = None
    final_score: float = 0.0
    decision: DetectionDecision = DetectionDecision.RAW
    suppression_reason: str | None = None
    suppressed_by: BoundingBox | None = None

    @property
    def class_key(self) -> str:
        """Clave normalizada para comparar con los conjuntos de domain/enums.py."""
        return self.class_name.strip().lower()


@dataclass(frozen=True, slots=True)
class DecisionOutcome:
    """Resultado de DecisionPolicy.evaluate.

    selected: aceptadas o por revisar, de mayor a menor final_score.
    suppressed: todo lo descartado, incluidas las fuera de region.
    out_of_region: solo candidatos Firma fuera del formulario, ya sin duplicados; es el
    subconjunto de suppressed que se reporta en rejected_extractions.
    """

    selected: tuple[DetectionCandidate, ...] = ()
    suppressed: tuple[DetectionCandidate, ...] = ()
    out_of_region: tuple[DetectionCandidate, ...] = ()


@dataclass(frozen=True, slots=True)
class DocumentValidation:
    document_type: DocumentType
    is_authorized: bool
    confidence: float
    orientation_angle: int
    text_hint: str | None
    reason: str
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PngValidation:
    is_valid: bool
    reason: str
    width: int = 0
    height: int = 0
    ink_pixels: int = 0
    ink_width: int = 0
    ink_height: int = 0
    transparent_ratio: float = 0.0
    max_alpha: int = 0


@dataclass(frozen=True, slots=True)
class NativePageInfo:
    """Senales nativas de una pagina PDF."""

    page_count: int
    image_count: int
    vector_object_count: int
    has_text: bool


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    resolution: str
    resolution_score: float
    raw_blur: float
    blur_score: float
    brightness_score: float
    lighting_score: float
    perspective_score: float
    quality_score: float
    is_low_quality: bool
    document_source: DocumentSourceKind


@dataclass(frozen=True, slots=True)
class ClassificationOutcome:
    """Validacion documental junto con la imagen RGB ya girada por orientation_angle."""

    validation: DocumentValidation
    image_rgb: np.ndarray


@dataclass(frozen=True, slots=True)
class OrientationOutcome:
    """Imagen RGB normalizada, sus detecciones y el giro horario aplicado (0/90/180/270)."""

    image_rgb: np.ndarray
    detections: tuple[DetectionCandidate, ...]
    angle: int


@dataclass(frozen=True, slots=True)
class InkCrop:
    """Recorte de trazos: rgba (H, W, 4) uint8 en orden RGBA y alpha (H, W) uint8."""

    rgba: np.ndarray
    alpha: np.ndarray


@dataclass(frozen=True, slots=True)
class StoredSignature:
    """URLs relativas publicas de una firma guardada; nunca rutas de disco."""

    mask_url: str
    segmented_image_url: str


@dataclass(frozen=True, slots=True)
class ExtractedSignature:
    class_name: str
    confidence: float
    final_score: float
    decision: DetectionDecision
    bbox: BoundingBox
    mask_url: str
    segmented_image_url: str
    png_validation: PngValidation
    is_primary: bool
    bbox_normalized: tuple[float, float, float, float] | None = None
    signature_color: tuple[int, int, int] | None = None
    image_base64: str | None = None
    mask_base64: str | None = None


@dataclass(frozen=True, slots=True)
class RejectedExtraction:
    class_name: str
    confidence: float
    bbox: BoundingBox
    rejection_reason: ExtractionRejectionReason
    png_validation: PngValidation | None = None


@dataclass(frozen=True, slots=True)
class PageSummary:
    page_index: int
    status: ProcessingStatus
    document_type: DocumentType | None
    confidence: float


@dataclass(frozen=True, slots=True)
class SignatureExtractionResult:
    """Resultado de una pagina o, si pages_summary no esta vacio, del PDF consolidado."""

    run_id: str
    correlation_id: str
    document_id: str
    pdf_sha256: str
    status: ProcessingStatus
    page_index: int = 0
    total_pages: int = 1
    pages_analyzed: int = 1
    document_mode: DocumentMode = DocumentMode.STRICT_ACTA
    document_type: DocumentType | None = None
    document_validation: DocumentValidation | None = None
    extracted_signatures: tuple[ExtractedSignature, ...] = ()
    rejected_extractions: tuple[RejectedExtraction, ...] = ()
    png_validation: PngValidation | None = None
    debug_image_url: str | None = None
    quality: QualityMetrics | None = None
    native_info: NativePageInfo | None = None
    detections: tuple[DetectionCandidate, ...] = ()
    suppressed_detections: tuple[DetectionCandidate, ...] = ()
    pages_summary: tuple[PageSummary, ...] = ()
    model_version: str | None = None
    classifier_version: str | None = None
    route: str | None = None
    processing_time_ms: int = 0
    error: str | None = None

    def __post_init__(self) -> None:
        primaries = sum(item.is_primary for item in self.extracted_signatures)
        if self.status is ProcessingStatus.SIGNATURE_FOUND:
            if primaries != 1:
                raise ValueError("SIGNATURE_FOUND exige exactamente una firma primaria")
        elif self.extracted_signatures:
            raise ValueError("Solo SIGNATURE_FOUND puede incluir extracted_signatures")

    @property
    def primary_signature(self) -> ExtractedSignature | None:
        return next((item for item in self.extracted_signatures if item.is_primary), None)


@dataclass(frozen=True, slots=True)
class AuditRunMetadata:
    """Contenido de metadata.json: solo datos tecnicos, sin informacion del paciente."""

    run_id: str
    correlation_id: str
    document_id: str
    pdf_sha256: str
    model_version: str | None
    classifier_version: str | None
    status: ProcessingStatus
    document_type: DocumentType | None
    processing_time_ms: int
    created_at_utc: datetime


@dataclass(frozen=True, slots=True)
class LivePolicySummary:
    acta_confidence: float
    firma_confidence: float
    min_quality_score: float
    stability_window: int
    stability_required: int
    stability_iou: float


@dataclass(frozen=True, slots=True)
class LiveFrameResult:
    live_status: LiveStatus
    quality: QualityMetrics
    live_policy: LivePolicySummary
    detections: tuple[DetectionCandidate, ...] = ()
    suppressed_detections: tuple[DetectionCandidate, ...] = ()
    pending_detections: tuple[DetectionCandidate, ...] = ()
