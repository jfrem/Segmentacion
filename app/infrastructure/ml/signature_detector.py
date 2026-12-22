"""Detector YOLO de segmentacion para actas, firmas, sellos y manuscritos."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from app.domain.enums import ModelState
from app.domain.models import BoundingBox, DetectionCandidate, Polygon
from app.infrastructure.ml._yolo_loader import _YoloModelSlot

_PREDICT_LOCK = threading.Lock()


class YoloSignatureDetector:
    """Implementa `SignatureDetectorPort`. Los pesos se cargan en `warm_up` o al detectar."""

    def __init__(self, model_path: Path | str, *, confidence: float = 0.15) -> None:
        self.model_path = Path(model_path)
        self.confidence = confidence
        self._slot = _YoloModelSlot(
            self.model_path,
            service_name="signature_detector",
            missing_error="Modelo de deteccion de firmas no disponible",
            load_error="No se pudo cargar el modelo de deteccion de firmas",
            log_on_load=True,
        )

    @property
    def model_version(self) -> str:
        return self._slot.model_version

    def state(self) -> ModelState:
        """Estado actual sin provocar la carga."""
        return self._slot.state()

    def warm_up(self) -> None:
        """Carga los pesos si hace falta. Lanza `ModelUnavailableError`."""
        self._slot.load()

    def detect(
        self, image_rgb: np.ndarray, confidence: float | None = None
    ) -> list[DetectionCandidate]:
        """Detecta con bbox [x, y, w, h], clase y poligono de mascara."""
        model = self._slot.load()
        pred_conf = self.confidence if confidence is None else confidence
        with _PREDICT_LOCK:
            results = model.predict(image_rgb, conf=pred_conf, verbose=False)
        detections: list[DetectionCandidate] = []

        for r in results:
            boxes = r.boxes
            polygons = r.masks.xy if r.masks is not None else []

            for index, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w = x2 - x1
                h = y2 - y1
                cls_id = int(box.cls[0])
                polygon: Polygon | None = None

                if index < len(polygons):
                    points = np.asarray(polygons[index], dtype=np.float32).tolist()
                    polygon = tuple((float(px), float(py)) for px, py in points)

                detections.append(
                    DetectionCandidate(
                        class_name=model.names[cls_id],
                        confidence=float(box.conf[0]),
                        bbox=BoundingBox(int(x1), int(y1), int(w), int(h)),
                        class_id=cls_id,
                        polygon=polygon,
                    )
                )

        return detections
