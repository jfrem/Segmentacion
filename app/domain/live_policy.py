"""Spatial validation and temporal stability for camera frames."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

from app.domain.decision_policy import DecisionPolicy, DecisionPolicyConfig
from app.domain.enums import FORM_CLASSES, SIGNATURE_CLASSES, DetectionDecision, LiveStatus
from app.domain.geometry import bbox_area, compute_iou, containment_ratio
from app.domain.models import DetectionCandidate, LiveFrameResult, LivePolicySummary, QualityMetrics


@dataclass(frozen=True, slots=True)
class LivePolicyConfig:
    acta_confidence: float = 0.80
    firma_confidence: float = 0.70
    min_quality_score: float = 0.55


class LiveStabilityTracker:
    def __init__(
        self, window_size: int = 5, required_hits: int = 3, iou_threshold: float = 0.35
    ) -> None:
        self.window_size = window_size
        self.required_hits = required_hits
        self.iou_threshold = iou_threshold
        self.frames = deque(maxlen=window_size)

    def reset(self) -> None:
        self.frames.clear()

    def _hit_count(self, detection):
        count = 0
        for frame in self.frames:
            for previous in frame:
                if previous.class_key != detection.class_key:
                    continue
                if compute_iou(previous.bbox, detection.bbox) >= self.iou_threshold:
                    count += 1
                    break
        return count

    def update(
        self, candidates: Sequence[DetectionCandidate]
    ) -> tuple[list[DetectionCandidate], list[DetectionCandidate]]:
        self.frames.append(list(candidates))
        stable = []
        pending = []
        for detection in candidates:
            if self._hit_count(detection) >= self.required_hits:
                stable.append(replace(detection, decision=DetectionDecision.ACCEPTED))
            else:
                pending.append(replace(detection, decision=DetectionDecision.PENDING_STABILITY))
        return (stable, pending)


class LiveDetectionPolicy:
    def __init__(
        self, tracker: LiveStabilityTracker | None = None, config: LivePolicyConfig | None = None
    ) -> None:
        self.tracker = tracker or LiveStabilityTracker()
        self.config = config or LivePolicyConfig()
        self.acta_confidence = self.config.acta_confidence
        self.firma_confidence = self.config.firma_confidence
        self.min_quality_score = self.config.min_quality_score
        self.scorer = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.0))

    def _build_candidate(self, detection, quality):
        return replace(
            detection,
            confidence=round(float(detection.confidence), 4),
            final_score=self.scorer.score_candidate(detection, quality.quality_score),
            decision=DetectionDecision.CANDIDATE,
        )

    @staticmethod
    def _frame_area(frame_shape):
        height, width = frame_shape[:2]
        return max(1, width * height)

    def _bbox_frame_area_ratio(self, bbox, frame_shape):
        return bbox_area(bbox) / self._frame_area(frame_shape)

    @staticmethod
    def _aspect_ratio(bbox):
        _, _, width, height = bbox
        if height <= 0:
            return 0.0
        return width / height

    @staticmethod
    def _edges_touched(bbox, frame_shape, margin=2):
        height, width = frame_shape[:2]
        x, y, box_w, box_h = bbox
        touched = 0
        if x <= margin:
            touched += 1
        if y <= margin:
            touched += 1
        if x + box_w >= width - margin:
            touched += 1
        if y + box_h >= height - margin:
            touched += 1
        return touched

    @staticmethod
    def _suppress(detection, reason):
        return replace(
            detection, decision=DetectionDecision.SUPPRESSED_CONTEXT, suppression_reason=reason
        )

    def _threshold_for(self, detection):
        class_key = detection.class_key
        if class_key in FORM_CLASSES:
            return self.acta_confidence
        if class_key in SIGNATURE_CLASSES:
            return self.firma_confidence
        return 1.0

    def _valid_acta(self, detection, frame_shape):
        area_ratio = self._bbox_frame_area_ratio(detection.bbox, frame_shape)
        aspect_ratio = self._aspect_ratio(detection.bbox)
        edges_touched = self._edges_touched(detection.bbox, frame_shape)
        if area_ratio < 0.18:
            return (False, "acta_area_too_small")
        if area_ratio > 0.95:
            return (False, "acta_area_too_large")
        if aspect_ratio < 0.45 or aspect_ratio > 2.6:
            return (False, "acta_aspect_ratio")
        if edges_touched >= 3:
            return (False, "acta_too_clipped")
        return (True, None)

    def _valid_firma(self, detection, acta, frame_shape):
        area_ratio = self._bbox_frame_area_ratio(detection.bbox, frame_shape)
        aspect_ratio = self._aspect_ratio(detection.bbox)
        containment = containment_ratio(detection.bbox, acta.bbox)
        _, _, _, firma_height = detection.bbox
        _, _, _, acta_height = acta.bbox
        if containment < 0.8:
            return (False, "firma_outside_acta")
        if area_ratio < 0.0015:
            return (False, "firma_area_too_small")
        if area_ratio > 0.12:
            return (False, "firma_area_too_large")
        if aspect_ratio < 1.4 or aspect_ratio > 8.5:
            return (False, "firma_aspect_ratio")
        if acta_height > 0 and firma_height > acta_height * 0.35:
            return (False, "firma_too_tall")
        return (True, None)

    def _live_status(self, detections, pending, candidates) -> LiveStatus:
        if any(det.class_key in SIGNATURE_CLASSES for det in detections):
            return LiveStatus.SIGNATURE_FOUND
        if any(det.class_key in FORM_CLASSES for det in detections):
            return LiveStatus.DOCUMENT_FOUND
        if pending or candidates:
            return LiveStatus.UNSTABLE
        return LiveStatus.NO_DOCUMENT

    def _policy_summary(self):
        return LivePolicySummary(
            acta_confidence=self.acta_confidence,
            firma_confidence=self.firma_confidence,
            min_quality_score=self.min_quality_score,
            stability_window=self.tracker.window_size,
            stability_required=self.tracker.required_hits,
            stability_iou=self.tracker.iou_threshold,
        )

    def _build_result(
        self,
        status: LiveStatus,
        quality: QualityMetrics,
        *,
        detections: Sequence[DetectionCandidate] = (),
        suppressed: Sequence[DetectionCandidate] = (),
        pending: Sequence[DetectionCandidate] = (),
    ) -> LiveFrameResult:
        return LiveFrameResult(
            live_status=status,
            detections=tuple(detections),
            suppressed_detections=tuple(suppressed),
            pending_detections=tuple(pending),
            quality=quality,
            live_policy=self._policy_summary(),
        )

    def process(
        self,
        detections: Sequence[DetectionCandidate],
        frame_shape: tuple[int, ...],
        quality: QualityMetrics,
    ) -> LiveFrameResult:
        quality_score = float(quality.quality_score)
        candidates = [self._build_candidate(detection, quality) for detection in detections]
        suppressed = []
        if quality_score < self.min_quality_score:
            self.tracker.reset()
            return self._build_result(
                LiveStatus.LOW_QUALITY_FRAME,
                quality,
                suppressed=[
                    self._suppress(detection, "low_quality_frame") for detection in candidates
                ],
            )
        thresholded = []
        for detection in candidates:
            if detection.confidence < self._threshold_for(detection):
                suppressed.append(self._suppress(detection, "below_live_threshold"))
            elif detection.class_key in FORM_CLASSES | SIGNATURE_CLASSES:
                thresholded.append(detection)
            else:
                suppressed.append(self._suppress(detection, "unsupported_class"))
        acta_candidates = []
        firma_candidates = []
        for detection in thresholded:
            class_key = detection.class_key
            if class_key in FORM_CLASSES:
                valid, reason = self._valid_acta(detection, frame_shape)
                if valid:
                    acta_candidates.append(detection)
                else:
                    suppressed.append(self._suppress(detection, reason))
            elif class_key in SIGNATURE_CLASSES:
                firma_candidates.append(detection)
        if not acta_candidates:
            self.tracker.reset()
            suppressed.extend(
                self._suppress(detection, "firma_without_acta") for detection in firma_candidates
            )
            return self._build_result(
                LiveStatus.NO_DOCUMENT,
                quality,
                suppressed=suppressed,
            )
        acta = max(acta_candidates, key=lambda det: det.final_score)
        for extra_acta in acta_candidates:
            if extra_acta is not acta:
                suppressed.append(self._suppress(extra_acta, "secondary_acta"))
        valid_firmas = []
        for detection in firma_candidates:
            valid, reason = self._valid_firma(detection, acta, frame_shape)
            if valid:
                valid_firmas.append(detection)
            else:
                suppressed.append(self._suppress(detection, reason))
        selected = [acta]
        if valid_firmas:
            firma = max(valid_firmas, key=lambda det: det.final_score)
            selected.append(firma)
            for extra_firma in valid_firmas:
                if extra_firma is not firma:
                    suppressed.append(self._suppress(extra_firma, "secondary_firma"))
        stable_detections, pending = self.tracker.update(selected)
        status = self._live_status(stable_detections, pending, selected)
        return self._build_result(
            status,
            quality,
            detections=stable_detections,
            suppressed=suppressed,
            pending=pending,
        )
