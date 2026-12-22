"""Clasificador documental YOLO: ACTA_ENTREGA, ACTA_MOMENTOS o UNKNOWN."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from app.domain.enums import DocumentType, ModelState
from app.domain.errors import ModelUnavailableError
from app.domain.models import ClassificationOutcome, DocumentValidation
from app.infrastructure.ml._yolo_loader import _YoloModelSlot

logger = logging.getLogger(__name__)

_PREDICT_LOCK = threading.Lock()

_ROTATIONS = (
    (90, cv2.ROTATE_90_CLOCKWISE),
    (180, cv2.ROTATE_180),
    (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
)

_ENTREGA_TEXT_MARKERS = ("acta de entrega", "arepdispensacion", "nombre quien recibe")
_MOMENTS_TEXT_MARKERS = (
    "acta de momentos",
    "momentodispensacion",
    "nombre de persona que recibe",
)
_UNKNOWN_TEXT_MARKERS = ("formula medica", "fórmula médica", "validador de derechos")
_REJECTED_TEXT_HINTS = frozenset({"unknown_text_marker", "conflicting_acta_markers"})

_CLASS_TO_DOCUMENT_TYPE = {
    "entrega": DocumentType.ACTA_ENTREGA,
    "acta_entrega": DocumentType.ACTA_ENTREGA,
    "moments": DocumentType.ACTA_MOMENTOS,
    "acta_momentos": DocumentType.ACTA_MOMENTOS,
    "unknown": DocumentType.UNKNOWN,
}

_TEXT_HINT_TO_TYPE = {
    "acta_de_entrega": DocumentType.ACTA_ENTREGA,
    "acta_de_momentos": DocumentType.ACTA_MOMENTOS,
}

type PredictFn = Callable[[np.ndarray], tuple[str, float, dict[str, float]]]


class _RotationRescue(NamedTuple):
    document_type: DocumentType
    confidence: float
    probabilities: dict[str, float]
    angle: int
    image_rgb: np.ndarray


def _rejected_result(
    reason: str,
    confidence: float = 0.0,
    orientation_angle: int = 0,
    text_hint: str | None = None,
    probabilities: dict[str, float] | None = None,
) -> DocumentValidation:
    return DocumentValidation(
        document_type=DocumentType.UNKNOWN,
        is_authorized=False,
        confidence=confidence,
        orientation_angle=orientation_angle,
        text_hint=text_hint,
        reason=reason,
        probabilities=probabilities or {},
    )


def detect_text_document_hint(page_text: str) -> str | None:
    """Identifica marcadores textuales deterministas en PDFs digitales."""
    normalized = " ".join((page_text or "").lower().split())
    if not normalized:
        return None

    has_entrega = any(marker in normalized for marker in _ENTREGA_TEXT_MARKERS)
    has_moments = any(marker in normalized for marker in _MOMENTS_TEXT_MARKERS)

    if has_entrega and has_moments:
        return "conflicting_acta_markers"
    if has_entrega:
        return "acta_de_entrega"
    if has_moments:
        return "acta_de_momentos"
    if any(marker in normalized for marker in _UNKNOWN_TEXT_MARKERS):
        return "unknown_text_marker"
    return None


class YoloDocumentClassifier:
    """Clasifica documentos antes de extraer firmas. Implementa `DocumentClassifierPort`."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        min_confidence: float = 0.75,
        rotation_rescue_confidence: float = 0.80,
        image_size: int = 512,
        predict_fn: PredictFn | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_confidence = min_confidence
        self.rotation_rescue_confidence = rotation_rescue_confidence
        self.imgsz = image_size
        self._predict_fn = predict_fn
        self._slot = _YoloModelSlot(
            self.model_path,
            service_name="doc_classifier",
            missing_error="Modelo clasificador de documentos no disponible",
            load_error="No se pudo cargar el modelo clasificador de documentos",
        )

    @property
    def model_version(self) -> str:
        return self._slot.model_version

    def state(self) -> ModelState:
        """Estado actual sin provocar la carga."""
        if self._predict_fn is not None:
            return ModelState.LOADED
        return self._slot.state()

    def warm_up(self) -> None:
        """Carga los pesos si hace falta. Lanza `ModelUnavailableError`."""
        if self._predict_fn is not None:
            return
        self._slot.load()

    def _predict_raw(self, image_rgb: np.ndarray) -> tuple[str, float, dict[str, float]] | None:
        if self._predict_fn is not None:
            return self._predict_fn(image_rgb)

        try:
            model = self._slot.load()
        except ModelUnavailableError:
            return None

        with _PREDICT_LOCK:
            results = model.predict(image_rgb, imgsz=self.imgsz, verbose=False)

        if not results or results[0].probs is None:
            return None

        probs = results[0].probs
        names = results[0].names
        top_label = str(names[int(probs.top1)]).strip().lower()
        prob_map = {str(names[i]).strip().lower(): float(probs.data[i]) for i in range(len(names))}
        return top_label, float(probs.top1conf), prob_map

    @staticmethod
    def _map_label(raw_label: str) -> DocumentType:
        return _CLASS_TO_DOCUMENT_TYPE.get(raw_label.strip().lower(), DocumentType.UNKNOWN)

    @staticmethod
    def _has_text_conflict(doc_type: DocumentType, text_hint: str | None) -> bool:
        expected_type = _TEXT_HINT_TO_TYPE.get(text_hint)
        return expected_type is not None and doc_type != expected_type

    def _try_rotation_rescue(self, image_rgb: np.ndarray) -> _RotationRescue | None:
        best: _RotationRescue | None = None
        for angle, rot_code in _ROTATIONS:
            rotated = cv2.rotate(image_rgb, rot_code)
            raw = self._predict_raw(rotated)
            if raw is None:
                continue
            raw_label, conf, prob_map = raw
            doc_type = self._map_label(raw_label)
            if doc_type.is_authorized_type and conf >= self.rotation_rescue_confidence:
                if best is None or conf > best.confidence:
                    best = _RotationRescue(doc_type, conf, prob_map, angle, rotated)
        return best

    def classify(
        self,
        image_rgb: np.ndarray,
        page_text: str = "",
        has_text: bool = False,
    ) -> ClassificationOutcome:
        text_hint = detect_text_document_hint(page_text)
        if text_hint in _REJECTED_TEXT_HINTS:
            validation = _rejected_result(
                f"rejected_by_{text_hint}", confidence=1.0, text_hint=text_hint
            )
            return ClassificationOutcome(validation, image_rgb)

        raw = self._predict_raw(image_rgb)
        if raw is None:
            logger.warning(
                "document_classifier_unavailable",
                extra={"service": "doc_classifier"},
            )
            validation = _rejected_result("document_classifier_unavailable", text_hint=text_hint)
            return ClassificationOutcome(validation, image_rgb)

        raw_label, conf, prob_map = raw
        doc_type = self._map_label(raw_label)
        chosen_angle, chosen_image = 0, image_rgb

        # Escaneos rotados (90/180/270) pueden clasificarse como unknown a 0 grados;
        # intentar rescate estricto.
        if not has_text and (not doc_type.is_authorized_type or conf < self.min_confidence):
            rescued = self._try_rotation_rescue(image_rgb)
            if rescued is not None:
                doc_type, conf, prob_map, chosen_angle, chosen_image = rescued

        if self._has_text_conflict(doc_type, text_hint):
            validation = _rejected_result(
                "text_visual_mismatch",
                confidence=conf,
                orientation_angle=chosen_angle,
                text_hint=text_hint,
                probabilities=prob_map,
            )
            return ClassificationOutcome(validation, image_rgb)

        if doc_type.is_authorized_type and conf >= self.min_confidence:
            validation = DocumentValidation(
                document_type=doc_type,
                is_authorized=True,
                confidence=conf,
                orientation_angle=chosen_angle,
                text_hint=text_hint,
                reason="authorized_document",
                probabilities=prob_map,
            )
            return ClassificationOutcome(validation, chosen_image)

        reason = (
            "classified_as_unknown"
            if doc_type == DocumentType.UNKNOWN
            else "below_confidence_threshold"
        )
        validation = _rejected_result(
            reason,
            confidence=conf,
            orientation_angle=chosen_angle,
            text_hint=text_hint,
            probabilities=prob_map,
        )
        return ClassificationOutcome(validation, image_rgb)
