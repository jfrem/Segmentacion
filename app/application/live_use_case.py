"""One live policy/tracker per WebSocket connection."""

import base64

import cv2
import numpy as np

from app.application.ports import SignatureDetectorPort
from app.domain.errors import InvalidInputError
from app.domain.live_policy import LiveDetectionPolicy
from app.domain.models import LiveFrameResult
from app.domain.quality_policy import evaluate_quality


class LiveFrameUseCase:
    def __init__(
        self,
        detector: SignatureDetectorPort,
        policy: LiveDetectionPolicy,
        *,
        confidence: float = 0.45,
    ) -> None:
        self.detector = detector
        self.policy = policy
        self.confidence = confidence

    def process(self, data: str) -> LiveFrameResult:
        try:
            payload = data.split(",", 1)[-1] if data.startswith("data:") else data
            raw = base64.b64decode(payload, validate=True)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("invalid image")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except (ValueError, cv2.error) as exc:
            raise InvalidInputError("Invalid image format") from exc
        quality = evaluate_quality(rgb)
        detections = self.detector.detect(rgb, confidence=self.confidence)
        return self.policy.process(detections, rgb.shape, quality)
