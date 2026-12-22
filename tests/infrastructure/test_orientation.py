import numpy as np

from app.domain.models import BoundingBox, DetectionCandidate
from app.infrastructure.vision.orientation import OrientationNormalizer


def _det(class_name: str, bbox: list[int], confidence: float) -> DetectionCandidate:
    return DetectionCandidate(class_name, confidence, BoundingBox(*bbox))


def test_is_sideways_detects_vertical_signature():
    detector = OrientationNormalizer()
    # Firma con bbox alto y estrecho (h > w), tipica de un documento escaneado a 90 o 270 grados
    detections = [_det("Firma", [500, 300, 60, 220], 0.85)]
    assert detector.is_sideways(detections, (1000, 700, 3)) is True


def test_is_sideways_returns_false_for_normal_horizontal_signature():
    detector = OrientationNormalizer()
    detections = [_det("Firma", [300, 700, 280, 80], 0.85)]
    assert detector.is_sideways(detections, (1000, 700, 3)) is False


def test_is_upside_down_detects_signature_in_top_quadrant():
    detector = OrientationNormalizer()
    detections = [
        _det("Acta_Entrega", [50, 50, 900, 1400], 0.95),
        _det("Firma", [200, 150, 300, 90], 0.80),
    ]
    assert detector.is_upside_down(detections, (1500, 1000, 3)) is True


def test_is_upside_down_returns_false_for_bottom_signature():
    detector = OrientationNormalizer()
    detections = [
        _det("Acta_Entrega", [50, 50, 900, 1400], 0.95),
        _det("Firma", [200, 1100, 300, 90], 0.80),
    ]
    assert detector.is_upside_down(detections, (1500, 1000, 3)) is False


def test_evaluate_detections_quality_prefers_upright_270_over_inverted_90():
    detector = OrientationNormalizer()
    image_shape = (2164, 2800, 3)

    # 90 (de cabeza): Sello en mitad inferior pero Firma debil contenida dentro del sello
    dets_90 = [
        _det("Acta_Entrega", [176, 445, 2337, 1571], 0.975),
        _det("Sello", [927, 1570, 504, 163], 0.532),
        _det("Datos_Manuscritos", [1097, 1571, 328, 64], 0.185),
        _det("Firma", [984, 1604, 435, 60], 0.152),
    ]
    # 270 (derecho): Firma real y manuscrito inferior
    dets_270 = [
        _det("Acta_Entrega", [324, 208, 2337, 1506], 0.988),
        _det("Datos_Manuscritos", [1097, 1325, 757, 149], 0.336),
        _det("Firma", [1121, 1320, 750, 152], 0.302),
        _det("Datos_Manuscritos", [1131, 1331, 432, 133], 0.175),
    ]

    score_90 = detector._evaluate_detections_quality(dets_90, image_shape)
    score_270 = detector._evaluate_detections_quality(dets_270, image_shape)
    assert score_270 > score_90


def test_evaluate_detections_quality_does_not_reward_vertical_strip_signature():
    detector = OrientationNormalizer()
    # rot=0: solo Acta_Entrega; rot=270: tira vertical impresa clasificada como Firma (76x785)
    dets_0 = [_det("Acta_Entrega", [21, 101, 1678, 2098], 0.879)]
    dets_270 = [
        _det("Acta_Entrega", [13, 0, 2186, 1700], 0.963),
        _det("Firma", [920, 458, 76, 785], 0.202),
    ]

    score_0 = detector._evaluate_detections_quality(dets_0, (2200, 1700, 3))
    score_270 = detector._evaluate_detections_quality(dets_270, (1700, 2200, 3))
    assert score_0 > score_270


def test_normalize_keeps_upright_acta_when_rotations_find_no_signature():
    class StubDetector:
        def detect(self, img, confidence=None):
            ih, iw = img.shape[:2]
            if ih > iw:
                # 0 grados: foto vertical con Acta_Entrega al centro
                return [_det("Acta_Entrega", [120, 120, 440, 620], 0.86)]
            # 90/270: dos falsos positivos de Acta_Entrega pero sin firma ni sello
            return [
                _det("Acta_Entrega", [100, 50, 600, 480], 0.74),
                _det("Acta_Entrega", [0, 0, 200, 400], 0.24),
            ]

    detector = OrientationNormalizer()
    img = np.zeros((900, 680, 3), dtype=np.uint8)
    outcome = detector.normalize(img, StubDetector())
    assert outcome.angle == 0
    assert outcome.image_rgb.shape == (900, 680, 3)
    assert len(outcome.detections) == 1


def test_firma_dedup_uses_shared_iou_not_legacy_typo():
    """Decision del plan: IoU de `geometry.compute_iou`.

    El legado calculaba `iy2 = min(ay + bh, by + bh)` (alto de b aplicado a a), lo que inflaba el
    IoU cuando b es mas alto que a. Aqui el IoU real es ~0.15 (< 0.40): las dos firmas son
    distintas y ambas puntuan. Con la formula legada (~0.88) la segunda se descartaba.
    """
    from app.domain import geometry

    a = _det("Firma", [0, 0, 200, 50], 0.80)
    b = _det("Firma", [0, 30, 200, 100], 0.70)
    assert geometry.compute_iou(a.bbox, b.bbox) < 0.40

    detector = OrientationNormalizer()
    shape = (1000, 700, 3)
    score_one = detector._evaluate_detections_quality([a], shape)
    score_two = detector._evaluate_detections_quality([a, b], shape)
    assert score_two > score_one


def test_firma_dedup_drops_overlapping_duplicate():
    detector = OrientationNormalizer()
    shape = (1000, 700, 3)
    a = _det("Firma", [0, 0, 200, 100], 0.80)
    dup = _det("Firma", [0, 30, 200, 100], 0.70)  # IoU real ~0.54: duplicado
    score_pair = detector._evaluate_detections_quality([a, dup], shape)
    assert score_pair == detector._evaluate_detections_quality([a], shape)
