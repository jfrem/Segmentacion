from app.domain.enums import DocumentSourceKind
from app.domain.live_policy import LiveDetectionPolicy, LiveStabilityTracker
from app.domain.models import BoundingBox, DetectionCandidate, QualityMetrics


def _quality(score):
    return QualityMetrics(
        "1000x1000",
        1.0,
        500.0,
        1.0,
        170.0,
        1.0,
        1.0,
        score,
        False,
        DocumentSourceKind.SCANNED_OR_CAMERA,
    )


def _policy():
    return LiveDetectionPolicy(
        tracker=LiveStabilityTracker(window_size=1, required_hits=1, iou_threshold=0.35)
    )


def _det(class_name, confidence, bbox):
    return DetectionCandidate(
        class_name=class_name,
        class_id=1 if class_name == "Firma" else 0,
        confidence=confidence,
        bbox=BoundingBox.from_xywh(bbox),
        polygon=None,
    )


def test_firma_without_acta_is_suppressed():
    response = _policy().process(
        [_det("Firma", 0.95, [300, 650, 300, 80])], (1000, 1000, 3), _quality(1.0)
    )
    assert response.live_status == "NO_DOCUMENT"
    assert response.detections == ()
    assert response.suppressed_detections[0].suppression_reason == "firma_without_acta"


def test_small_acta_is_suppressed():
    response = _policy().process(
        [_det("Acta_Entrega", 0.95, [10, 10, 100, 100])], (1000, 1000, 3), _quality(1.0)
    )
    assert response.live_status == "NO_DOCUMENT"
    assert response.detections == ()
    assert response.suppressed_detections[0].suppression_reason == "acta_area_too_small"


def test_firma_outside_acta_is_suppressed():
    response = _policy().process(
        [_det("Acta_Entrega", 0.95, [100, 100, 700, 500]), _det("Firma", 0.95, [50, 50, 200, 50])],
        (1000, 1000, 3),
        _quality(1.0),
    )
    assert response.live_status == "DOCUMENT_FOUND"
    assert [detection.class_name for detection in response.detections] == ["Acta_Entrega"]
    assert response.suppressed_detections[0].suppression_reason == "firma_outside_acta"


def test_firma_inside_acta_is_accepted():
    response = _policy().process(
        [
            _det("Acta_Entrega", 0.95, [100, 100, 700, 500]),
            _det("Firma", 0.95, [250, 450, 280, 70]),
        ],
        (1000, 1000, 3),
        _quality(1.0),
    )
    assert response.live_status == "SIGNATURE_FOUND"
    assert [detection.class_name for detection in response.detections] == ["Acta_Entrega", "Firma"]
    assert response.suppressed_detections == ()


def test_signature_class_alias_is_treated_like_firma():
    """B-13: SIGNATURE_CLASSES incluye "signature"; antes solo se aceptaba "firma"."""
    response = _policy().process(
        [
            _det("Acta_Entrega", 0.95, [100, 100, 700, 500]),
            _det("Signature", 0.95, [250, 450, 280, 70]),
        ],
        (1000, 1000, 3),
        _quality(1.0),
    )
    assert response.live_status == "SIGNATURE_FOUND"
    assert [detection.class_name for detection in response.detections] == [
        "Acta_Entrega",
        "Signature",
    ]
    assert response.suppressed_detections == ()


def test_signature_alias_without_acta_is_suppressed_as_firma():
    response = _policy().process(
        [_det("Signature", 0.95, [300, 650, 300, 80])], (1000, 1000, 3), _quality(1.0)
    )
    assert response.suppressed_detections[0].suppression_reason == "firma_without_acta"


def test_low_quality_frame_suppresses_candidates():
    response = _policy().process(
        [_det("Acta_Entrega", 0.95, [100, 100, 700, 500])], (1000, 1000, 3), _quality(0.4)
    )
    assert response.live_status == "LOW_QUALITY_FRAME"
    assert response.detections == ()
    assert response.suppressed_detections[0].suppression_reason == "low_quality_frame"


def test_no_document_frame_resets_stability():
    tracker = LiveStabilityTracker(window_size=5, required_hits=3, iou_threshold=0.35)
    policy = LiveDetectionPolicy(tracker=tracker)
    frame_shape = (1000, 1000, 3)
    quality = _quality(1.0)
    valid_document = [
        _det("Acta_Entrega", 0.95, [100, 100, 700, 500]),
        _det("Firma", 0.95, [250, 450, 280, 70]),
    ]
    policy.process(valid_document, frame_shape, quality)
    policy.process(valid_document, frame_shape, quality)
    policy.process([_det("Firma", 0.95, [250, 450, 280, 70])], frame_shape, quality)
    response = policy.process(valid_document, frame_shape, quality)
    assert response.live_status == "UNSTABLE"
    assert response.detections == ()
    assert len(response.pending_detections) == 2
