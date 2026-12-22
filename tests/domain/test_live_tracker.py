from app.domain.live_policy import LiveStabilityTracker
from app.domain.models import BoundingBox, DetectionCandidate


def _det(class_name, bbox):
    return DetectionCandidate(
        class_name=class_name, confidence=0.95, bbox=BoundingBox.from_xywh(bbox), final_score=0.95
    )


def test_detection_becomes_stable_after_required_hits():
    tracker = LiveStabilityTracker(window_size=5, required_hits=3, iou_threshold=0.35)
    detection = _det("Firma", [10, 10, 100, 40])
    stable, pending = tracker.update([detection])
    assert stable == []
    assert len(pending) == 1
    stable, pending = tracker.update([detection])
    assert stable == []
    assert len(pending) == 1
    stable, pending = tracker.update([detection])
    assert len(stable) == 1
    assert pending == []
    assert stable[0].decision == "ACCEPTED"


def test_different_locations_do_not_become_stable():
    tracker = LiveStabilityTracker(window_size=5, required_hits=3, iou_threshold=0.35)
    for bbox in ([10, 10, 100, 40], [200, 200, 100, 40], [400, 400, 100, 40]):
        stable, pending = tracker.update([_det("Firma", bbox)])
    assert stable == []
    assert len(pending) == 1
    assert pending[0].decision == "PENDING_STABILITY"


def test_reset_clears_previous_hits():
    tracker = LiveStabilityTracker(window_size=5, required_hits=3, iou_threshold=0.35)
    detection = _det("Firma", [10, 10, 100, 40])
    tracker.update([detection])
    tracker.update([detection])
    tracker.reset()
    stable, pending = tracker.update([detection])
    assert stable == []
    assert len(pending) == 1
