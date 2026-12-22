import cv2
import numpy as np

from app.domain.enums import DocumentSourceKind
from app.domain.models import NativePageInfo, QualityMetrics

_MIN_DIMENSION_PX = 1200.0
_TARGET_BLUR_VARIANCE = 500.0
_IDEAL_SCAN_BRIGHTNESS = 170.0
_TARGET_SCAN_CONTRAST = 45.0
_DIGITAL_MIN_CONTRAST = 10.0
_DIGITAL_BLANK_CONTRAST = 5.0
_MIN_QUALITY_SCORE = 0.45
_MIN_BRIGHTNESS = 35.0
_MAX_SCAN_BRIGHTNESS = 245.0
_SCAN_OVEREXPOSED_CONTRAST = 15.0
_SCAN_DARK_BORDER_LUMA = 15
_MIN_DOCUMENT_AREA_RATIO = 0.25


def classify_document_source(native_info: NativePageInfo | None) -> DocumentSourceKind:
    """Clasifica el origen del documento a partir de las señales nativas del PDF."""
    if not native_info:
        return DocumentSourceKind.SCANNED_OR_CAMERA
    if native_info.has_text or native_info.vector_object_count > 0:
        return DocumentSourceKind.DIGITAL_PDF
    return DocumentSourceKind.SCANNED_OR_CAMERA


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _document_tone_stats(gray: np.ndarray, source_kind: DocumentSourceKind) -> tuple[float, float]:
    """Calcula brillo y contraste ignorando marcos negros externos en escaneos."""
    if source_kind == DocumentSourceKind.SCANNED_OR_CAMERA:
        paper_pixels = gray[gray > _SCAN_DARK_BORDER_LUMA]
        if paper_pixels.size > (gray.size * _MIN_DOCUMENT_AREA_RATIO):
            return float(np.mean(paper_pixels)), float(np.std(paper_pixels))
    return float(np.mean(gray)), float(np.std(gray))


def _lighting_score(
    source_kind: DocumentSourceKind,
    brightness: float,
    contrast: float,
) -> float:
    if source_kind == DocumentSourceKind.DIGITAL_PDF:
        # El fondo blanco digital es esperado; se mide el contraste del contenido.
        return _clamp01(contrast / _DIGITAL_MIN_CONTRAST)

    mean_score = 1.0 - (abs(brightness - _IDEAL_SCAN_BRIGHTNESS) / _IDEAL_SCAN_BRIGHTNESS)
    contrast_score = _clamp01(contrast / _TARGET_SCAN_CONTRAST)
    return _clamp01((mean_score * 0.6) + (contrast_score * 0.4))


def _is_low_quality(
    source_kind: DocumentSourceKind,
    quality_score: float,
    brightness: float,
    contrast: float,
) -> bool:
    if quality_score < _MIN_QUALITY_SCORE or brightness < _MIN_BRIGHTNESS:
        return True
    if source_kind == DocumentSourceKind.DIGITAL_PDF:
        return contrast < _DIGITAL_BLANK_CONTRAST
    return brightness > _MAX_SCAN_BRIGHTNESS and contrast < _SCAN_OVEREXPOSED_CONTRAST


def _evaluate(image_rgb: np.ndarray, native_info: NativePageInfo | None = None) -> QualityMetrics:
    height, width = image_rgb.shape[:2]
    source_kind = classify_document_source(native_info)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness, contrast = _document_tone_stats(gray, source_kind)

    resolution_score = _clamp01(min(width, height) / _MIN_DIMENSION_PX)
    blur_score = _clamp01(blur / _TARGET_BLUR_VARIANCE)
    lighting_score = _lighting_score(source_kind, brightness, contrast)
    perspective_score = 1.0
    quality_score = (
        resolution_score * 0.25
        + blur_score * 0.35
        + perspective_score * 0.15
        + lighting_score * 0.25
    )

    return QualityMetrics(
        resolution=f"{width}x{height}",
        resolution_score=round(resolution_score, 4),
        raw_blur=round(blur, 2),
        blur_score=round(blur_score, 4),
        brightness_score=round(brightness, 2),
        lighting_score=round(lighting_score, 4),
        perspective_score=round(perspective_score, 4),
        quality_score=round(quality_score, 4),
        is_low_quality=_is_low_quality(source_kind, quality_score, brightness, contrast),
        document_source=source_kind,
    )


def evaluate_quality(
    image_rgb: np.ndarray, native_info: NativePageInfo | None = None
) -> QualityMetrics:
    return _evaluate(image_rgb, native_info)
