from pathlib import Path

import numpy as np

from app.domain.enums import DocumentType, ModelState
from app.domain.errors import ModelUnavailableError
from app.infrastructure.ml.doc_classifier import (
    YoloDocumentClassifier,
    detect_text_document_hint,
)

_MISSING = Path("models") / "nonexistent_classifier.pt"


def _classifier(predict_fn, **kwargs) -> YoloDocumentClassifier:
    return YoloDocumentClassifier(_MISSING, predict_fn=predict_fn, **kwargs)


def test_detect_text_document_hint_identifies_authorized_and_unknown_markers():
    assert (
        detect_text_document_hint("DISCOLMETS Acta de Entrega Nombre quien recibe:")
        == "acta_de_entrega"
    )
    assert (
        detect_text_document_hint("Acta de Momentos\nNombre de Persona que Recibe")
        == "acta_de_momentos"
    )
    assert detect_text_document_hint("pFxReporteMomentoDispensacion Pág. 1") == "acta_de_momentos"
    assert detect_text_document_hint("FORMULA MEDICA POS\nPaciente") == "unknown_text_marker"
    assert (
        detect_text_document_hint("Acta de Entrega y Acta de Momentos")
        == "conflicting_acta_markers"
    )
    assert detect_text_document_hint("   ") is None


def test_classifier_authorizes_entrega_and_moments_above_threshold():
    img = np.zeros((100, 80, 3), dtype=np.uint8)
    clf_entrega = _classifier(
        lambda _: ("entrega", 0.96, {"entrega": 0.96, "moments": 0.02, "unknown": 0.02})
    )
    res_e = clf_entrega.classify(img, page_text="Acta de Entrega", has_text=True).validation
    assert res_e.document_type == DocumentType.ACTA_ENTREGA
    assert res_e.is_authorized is True

    clf_moments = _classifier(
        lambda _: ("moments", 0.98, {"entrega": 0.01, "moments": 0.98, "unknown": 0.01})
    )
    res_m = clf_moments.classify(img, page_text="Acta de Momentos", has_text=True).validation
    assert res_m.document_type == DocumentType.ACTA_MOMENTOS
    assert res_m.is_authorized is True


def test_classifier_rejects_unknown_low_confidence_and_text_mismatch():
    img = np.zeros((100, 80, 3), dtype=np.uint8)

    clf_unknown = _classifier(
        lambda _: ("unknown", 0.94, {"entrega": 0.03, "moments": 0.03, "unknown": 0.94})
    )
    res_u = clf_unknown.classify(img).validation
    assert res_u.document_type == DocumentType.UNKNOWN
    assert res_u.is_authorized is False
    assert res_u.reason == "classified_as_unknown"

    clf_low = _classifier(
        lambda _: ("entrega", 0.62, {"entrega": 0.62, "moments": 0.05, "unknown": 0.33}),
        min_confidence=0.75,
    )
    res_l = clf_low.classify(img, has_text=True).validation
    assert res_l.document_type == DocumentType.UNKNOWN
    assert res_l.is_authorized is False
    assert res_l.reason == "below_confidence_threshold"

    clf_conflict = _classifier(
        lambda _: ("entrega", 0.95, {"entrega": 0.95, "moments": 0.03, "unknown": 0.02})
    )
    res_c = clf_conflict.classify(img, page_text="Acta de Momentos", has_text=True).validation
    assert res_c.document_type == DocumentType.UNKNOWN
    assert res_c.is_authorized is False
    assert res_c.reason == "text_visual_mismatch"


def test_classifier_rescues_rotated_scan_when_90_degrees_matches_strongly():
    # Imagen mas ancha que alta que tras rotar 90 grados pasa a ser mas alta que ancha
    wide_img = np.zeros((80, 120, 3), dtype=np.uint8)

    def predict_by_aspect(arr: np.ndarray):
        h, w = arr.shape[:2]
        if h > w:
            return ("entrega", 0.94, {"entrega": 0.94, "moments": 0.02, "unknown": 0.04})
        return ("unknown", 0.61, {"entrega": 0.35, "moments": 0.04, "unknown": 0.61})

    clf = _classifier(predict_by_aspect)
    outcome = clf.classify(wide_img, has_text=False)

    assert outcome.validation.document_type == DocumentType.ACTA_ENTREGA
    assert outcome.validation.is_authorized is True
    assert outcome.validation.orientation_angle in (90, 270)
    assert outcome.image_rgb.shape[:2] == (120, 80)


def test_classifier_fails_closed_when_model_missing(tmp_path: Path):
    clf = YoloDocumentClassifier(tmp_path / "nonexistent.pt")
    res = clf.classify(np.zeros((50, 50, 3), dtype=np.uint8)).validation
    assert res.document_type == DocumentType.UNKNOWN
    assert res.is_authorized is False
    assert res.reason == "document_classifier_unavailable"


def test_state_and_warm_up_without_weights(tmp_path: Path):
    clf = YoloDocumentClassifier(tmp_path / "missing_model.pt")
    assert clf.model_version == "missing_model"
    assert clf.state() is ModelState.MISSING
    try:
        clf.warm_up()
    except ModelUnavailableError:
        pass
    else:
        raise AssertionError("warm_up debia lanzar ModelUnavailableError")


def test_state_is_loaded_with_predict_fn():
    clf = _classifier(lambda _: ("entrega", 0.9, {"entrega": 0.9}))
    assert clf.state() is ModelState.LOADED
    clf.warm_up()
