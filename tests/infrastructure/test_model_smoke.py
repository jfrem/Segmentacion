from pathlib import Path

import numpy as np
import pytest

from app.domain.enums import ModelState
from app.infrastructure.ml.doc_classifier import YoloDocumentClassifier
from app.infrastructure.ml.ink_separator import UNetInkSeparator
from app.infrastructure.ml.signature_detector import YoloSignatureDetector

MODELS = Path(__file__).resolve().parents[2] / "models"

pytestmark = pytest.mark.skipif(
    not (MODELS / "signature_v3_seg.pt").exists(), reason="modelos .pt no disponibles"
)


def test_signature_detector_loads_and_handles_blank_image():
    detector = YoloSignatureDetector(MODELS / "signature_v3_seg.pt")
    assert detector.model_version == "signature_v3_seg"
    assert detector.state() in (ModelState.NOT_LOADED, ModelState.LOADED)

    detector.warm_up()
    assert detector.state() is ModelState.LOADED

    blank = np.full((640, 640, 3), 255, dtype=np.uint8)
    assert detector.detect(blank) == []


def test_document_classifier_loads_and_rejects_blank_image():
    classifier = YoloDocumentClassifier(MODELS / "doc_classifier_v1.pt")
    assert classifier.model_version == "doc_classifier_v1"

    classifier.warm_up()
    assert classifier.state() is ModelState.LOADED

    blank = np.full((640, 640, 3), 255, dtype=np.uint8)
    outcome = classifier.classify(blank, has_text=True)
    assert outcome.validation.is_authorized is False
    assert outcome.image_rgb.shape == blank.shape


def test_ink_separator_loads_and_returns_no_result_for_blank_roi():
    separator = UNetInkSeparator(MODELS / "ink_separator_unet.pt")
    assert separator.model_version == "ink_separator_unet"
    assert separator.is_available()

    separator.warm_up()
    assert separator.state() is ModelState.LOADED

    roi = np.full((64, 96, 3), 255, dtype=np.uint8)
    alpha = np.zeros((64, 96), dtype=np.uint8)
    norm_dark = np.zeros((64, 96), dtype=np.float32)
    result, ok = separator.predict_handwriting_mask(roi, alpha, norm_dark)
    assert result is None
    assert ok is False
