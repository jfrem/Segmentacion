import hashlib
import logging
import re
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from app.application.process_document import (
    _align_document_class_labels,
    _CachedFirstDetect,
    _detect_on_acta_crop,
    _operational_status,
    _rescue_classification_on_form_crop,
    _rotate_clockwise,
    _select_best_page_result,
    _should_attempt_form_crop_rescue,
    _union_detections,
    _without_selected_overlap,
)
from app.domain.decision_policy import DecisionPolicy
from app.domain.enums import (
    DetectionDecision,
    DocumentType,
    ExtractionRejectionReason,
    ProcessingStatus,
)
from app.domain.errors import ArtifactWriteError, InvalidInputError, ModelUnavailableError
from app.domain.models import (
    BoundingBox,
    ClassificationOutcome,
    DecisionOutcome,
    DocumentValidation,
    ExtractedSignature,
    NativePageInfo,
    OrientationOutcome,
    PngValidation,
    SignatureExtractionResult,
)
from app.domain.quality_policy import evaluate_quality


def test_unauthorized_pdf_never_detects_or_writes(make_pdf, pipeline_factory):
    path = make_pdf(("FORMULA MEDICA\nPaciente: Prueba",), "formula.pdf")
    bundle = pipeline_factory()
    validation = DocumentValidation(
        DocumentType.UNKNOWN, False, 0.99, 0, None, "classified_as_unknown"
    )
    bundle.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        validation, image
    )
    result = bundle.use_case.process(path, document_id="formula", correlation_id="req-test0001")
    assert result.status == "DOCUMENT_REJECTED"
    assert result.document_type == "UNKNOWN"
    assert result.document_validation.is_authorized is False
    assert result.extracted_signatures == ()
    assert result.primary_signature is None
    assert result.debug_image_url is None
    assert result.route == "DOCUMENT_VALIDATION_REJECTED"
    bundle.detector.detect.assert_not_called()
    bundle.extractor.extract.assert_not_called()
    assert bundle.store.mock_calls == []
    assert len(result.pages_summary) == 1


def test_all_pages_rejected(make_pdf, pipeline_factory):
    path = make_pdf(("FORMULA MEDICA PAG 1", "VALIDADOR DE DERECHOS PAG 2"))
    bundle = pipeline_factory()
    bundle.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        DocumentValidation(DocumentType.UNKNOWN, False, 0.99, 0, None, "classified_as_unknown"),
        image,
    )
    result = bundle.use_case.process(path, document_id="test", correlation_id="req-test0001")
    assert result.status == "DOCUMENT_REJECTED"
    assert result.total_pages == 2
    assert result.pages_analyzed == 2
    assert len(result.pages_summary) == 2
    assert bundle.store.mock_calls == []


def test_select_best_page_result_prioritizes_signatures(make_pdf, pipeline_factory, detection):
    bundle = pipeline_factory()
    bundle.detector.detect.return_value = [detection(confidence=0.72)]
    high = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    low = replace(high, extracted_signatures=(replace(high.primary_signature, confidence=0.35),))
    rejected = SignatureExtractionResult(
        "run", "request", "doc", "hash", ProcessingStatus.DOCUMENT_REJECTED
    )
    empty = replace(rejected, status=ProcessingStatus.NO_SIGNATURE, page_index=1)
    assert _select_best_page_result([rejected, empty, low, high]) is high
    assert _select_best_page_result([rejected, empty]) is empty
    assert _select_best_page_result([rejected]) is rejected
    failed = replace(rejected, status=ProcessingStatus.PROCESSING_ERROR)
    # A crashed page may hold the signature: it is never reported as a clean "no signature".
    assert _select_best_page_result([failed, empty]) is failed
    assert _select_best_page_result([rejected, failed]) is failed
    assert _select_best_page_result([failed, high]) is high


def test_select_best_page_result_prefers_most_informative_status_without_signature():
    base = SignatureExtractionResult(
        "run", "request", "doc", "hash", ProcessingStatus.NO_SIGNATURE, page_index=0
    )
    uncertain = replace(base, status=ProcessingStatus.UNCERTAIN, page_index=1)
    rejected = replace(base, status=ProcessingStatus.EXTRACTION_REJECTED, page_index=2)
    low_quality = replace(base, status=ProcessingStatus.LOW_QUALITY_DOCUMENT, page_index=3)
    assert _select_best_page_result([base, rejected]) is rejected
    assert _select_best_page_result([base, uncertain, rejected]) is rejected
    assert _select_best_page_result([base, low_quality, uncertain]) is uncertain
    assert _select_best_page_result([base, low_quality]) is low_quality
    assert _select_best_page_result([base, replace(base, page_index=1)]).page_index == 0


def test_acta_crop_rescues_page_coordinates(detection):
    detector = Mock()

    def detect(crop):
        assert crop.shape[:2] == (400, 360)
        return [
            detection(
                confidence=0.62,
                bbox=(40, 260, 180, 50),
                polygon=((40.0, 260.0), (220.0, 260.0), (220.0, 310.0), (40.0, 310.0)),
            )
        ]

    detector.detect.side_effect = detect
    image = np.full((600, 500, 3), 255, np.uint8)
    raw = [detection("Acta_Entrega", 0.85, (50, 80, 360, 400))]
    current = _detect_on_acta_crop(image, raw, detector)
    outcome = DecisionPolicy().evaluate(current, 0.85)
    signatures = [d for d in outcome.selected if d.class_name == "Firma"]
    assert len(signatures) == 1
    assert list(signatures[0].bbox) == [90, 340, 180, 50]
    assert signatures[0].polygon[0] == (90.0, 340.0)


@pytest.mark.parametrize(
    "box,confidence", [((0, 0, 199, 300), 0.85), ((0, 0, 300, 199), 0.85), ((0, 0, 300, 300), 0.49)]
)
def test_crop_retry_ignores_small_or_untrusted_acta(detection, box, confidence):
    detector = Mock()
    image = np.zeros((600, 500, 3), np.uint8)
    assert (
        _detect_on_acta_crop(image, [detection("Acta_Entrega", confidence, box)], detector) is None
    )
    detector.detect.assert_not_called()


def test_crop_without_signature_is_ignored(detection):
    detector = Mock()
    detector.detect.return_value = []
    assert (
        _detect_on_acta_crop(
            np.zeros((600, 500, 3), np.uint8),
            [detection("Acta_Entrega", 0.9, (0, 0, 400, 400))],
            detector,
        )
        is None
    )


def test_relabel_moments_preserves_other_classes(detection):
    raw = [detection("Acta_Entrega", 0.97), detection("Firma", 0.93), detection("Sello", 0.88)]
    moments = _align_document_class_labels(raw, DocumentType.ACTA_MOMENTOS)
    assert [d.class_name for d in moments] == ["Acta_Momentos", "Firma", "Sello"]
    entrega = _align_document_class_labels(raw[:2], DocumentType.ACTA_ENTREGA)
    assert [d.class_name for d in entrega] == ["Acta_Entrega", "Firma"]
    assert raw[0].class_name == "Acta_Entrega"


def test_page_error_does_not_abort_and_is_logged_once(make_pdf, pipeline_factory, caplog):
    bundle = pipeline_factory()
    image = bundle.renderer.render_page.return_value
    bundle.renderer.render_page.side_effect = [RuntimeError("sensitive patient"), image]
    with caplog.at_level(logging.ERROR):
        result = bundle.use_case.process(
            make_pdf(("ONE", "TWO")), document_id="test", correlation_id="req-test0001"
        )
    # The other page is still analyzed (isolation), but with no signature found the crashed
    # page forbids answering a clean NO_SIGNATURE: the document reports the error.
    assert result.status == "PROCESSING_ERROR"
    assert result.pages_summary[0].status == "PROCESSING_ERROR"
    assert result.pages_summary[1].status != "PROCESSING_ERROR"
    errors = [r for r in caplog.records if r.message == "document_processing_failed"]
    assert len(errors) == 1
    assert "sensitive patient" not in repr(result)


def test_twelve_pages_only_analyze_ten_and_one_metadata(make_pdf, pipeline_factory):
    bundle = pipeline_factory()
    result = bundle.use_case.process(
        make_pdf(tuple(str(i) for i in range(12))),
        document_id="test",
        correlation_id="req-test0001",
    )
    assert result.total_pages == 12
    assert result.pages_analyzed == 10
    assert len(result.pages_summary) == 10
    assert bundle.renderer.render_page.call_count == 10
    bundle.store.save_metadata.assert_called_once()
    assert {c.args[1] for c in bundle.store.save_debug_image.call_args_list} == {result.run_id}


def test_support_reevaluates_rescued_current_detections(make_pdf, pipeline_factory, detection):
    bundle = pipeline_factory()
    acta = detection("Acta_Entrega", 0.85, (50, 80, 360, 400))
    rescued = detection("Firma", 0.62, (40, 260, 180, 50))
    bundle.detector.detect.side_effect = [[acta], [rescued], []]
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.status == "SIGNATURE_FOUND"
    assert list(result.primary_signature.bbox) == [90, 340, 180, 50]
    assert bundle.detector.detect.call_args.kwargs == {"confidence": 0.10}


@pytest.mark.parametrize(
    "classifier_angle,normalizer_angle,expected", [(90, 180, 270), (270, 90, 0)]
)
def test_combines_both_orientation_angles(
    make_pdf,
    pipeline_factory,
    classifier_angle,
    normalizer_angle,
    expected,
):
    bundle = pipeline_factory()
    bundle.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        DocumentValidation(DocumentType.ACTA_ENTREGA, True, 0.98, classifier_angle, None, "ok"),
        image,
    )
    bundle.orientation.normalize.side_effect = lambda image, detector: OrientationOutcome(
        image, (), normalizer_angle
    )
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.document_validation.orientation_angle == expected


def test_page_index_and_hash_and_independent_runs(make_pdf, pipeline_factory):
    path = make_pdf(("ONE", "TWO"))
    bundle = pipeline_factory()
    first = bundle.use_case.process(
        path, document_id="test", correlation_id="req-test0001", page_index=1
    )
    second = bundle.use_case.process(path, document_id="test", correlation_id="req-test0002")
    assert first.page_index == 1
    assert first.total_pages == 2
    assert first.pages_analyzed == 1
    assert first.pdf_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert re.fullmatch("[0-9a-f]{8}", first.run_id)
    assert first.run_id != second.run_id
    assert first.correlation_id == "req-test0001"
    for index in (-1, 2):
        with pytest.raises(InvalidInputError):
            bundle.use_case.process(
                path, document_id="test", correlation_id="req-test0001", page_index=index
            )


def test_invalid_document_identifier(make_pdf, pipeline_factory):
    with pytest.raises(InvalidInputError):
        pipeline_factory().use_case.process(
            make_pdf(), document_id="../bad", correlation_id="req-test0001"
        )


def test_unreadable_pdf_has_safe_error_and_summary(tmp_path, pipeline_factory):
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"%PDF-corrupt")
    bundle = pipeline_factory()
    result = bundle.use_case.process(path, document_id="test", correlation_id="req-test0001")
    assert result.status == "PROCESSING_ERROR"
    assert result.error == "Error interno procesando el documento."
    assert result.pages_summary
    bundle.store.save_metadata.assert_not_called()


def test_metadata_failure_keeps_the_result_and_logs(make_pdf, pipeline_factory, detection, caplog):
    bundle = pipeline_factory()
    bundle.detector.detect.return_value = [detection(confidence=0.72)]
    bundle.store.save_metadata.side_effect = ArtifactWriteError("No se pudo guardar el artefacto")
    with caplog.at_level(logging.ERROR):
        result = bundle.use_case.process(
            make_pdf(), document_id="test", correlation_id="req-test0001"
        )
    assert result.status == "SIGNATURE_FOUND"
    assert result.extracted_signatures
    assert result.pages_summary
    assert [r for r in caplog.records if r.message == "metadata_write_failed"]


def test_debug_image_failure_keeps_the_page(make_pdf, pipeline_factory, detection, caplog):
    bundle = pipeline_factory()
    bundle.detector.detect.return_value = [detection(confidence=0.72)]
    bundle.store.save_debug_image.side_effect = ArtifactWriteError("disco lleno")
    with caplog.at_level(logging.ERROR):
        result = bundle.use_case.process(
            make_pdf(), document_id="test", correlation_id="req-test0001"
        )
    assert result.status == "SIGNATURE_FOUND"
    assert result.debug_image_url is None
    assert result.extracted_signatures
    assert [r for r in caplog.records if r.message == "debug_image_write_failed"]


def test_classifier_unavailable_is_model_unavailable_not_rejection(make_pdf, pipeline_factory):
    bundle = pipeline_factory()
    bundle.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        DocumentValidation(
            DocumentType.UNKNOWN, False, 0.0, 0, None, "document_classifier_unavailable"
        ),
        image,
    )
    with pytest.raises(ModelUnavailableError):
        bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    bundle.detector.detect.assert_not_called()
    bundle.store.save_metadata.assert_not_called()


def _page_result(status, class_name, confidence, page_index):
    signature = ExtractedSignature(
        class_name,
        confidence,
        confidence,
        DetectionDecision.ACCEPTED,
        BoundingBox(0, 0, 10, 10),
        "m",
        "s",
        PngValidation(True, "ok"),
        True,
    )
    return SignatureExtractionResult(
        "run", "req", "doc", "hash", status, page_index=page_index,
        extracted_signatures=(signature,),
    )


def test_multipage_signature_beats_higher_confidence_stamp():
    stamp = _page_result(ProcessingStatus.SIGNATURE_FOUND, "Sello", 0.95, 0)
    signature = _page_result(ProcessingStatus.SIGNATURE_FOUND, "Firma", 0.60, 1)
    assert _select_best_page_result([stamp, signature]) is signature
    assert _select_best_page_result([signature, stamp]) is signature
    other = _page_result(ProcessingStatus.SIGNATURE_FOUND, "Firma", 0.80, 2)
    assert _select_best_page_result([stamp, signature, other]) is other
    other_stamp = _page_result(ProcessingStatus.SIGNATURE_FOUND, "Sello", 0.99, 3)
    assert _select_best_page_result([stamp, other_stamp]) is other_stamp


def test_union_detections_merges_near_identical_boxes(detection):
    first = detection(bbox=(100, 1600, 500, 120))
    shifted = detection(bbox=(102, 1601, 500, 120))
    other_class = detection("Sello", bbox=(102, 1601, 500, 120))
    far = detection(bbox=(900, 100, 100, 50))
    merged = _union_detections((first,), (shifted, other_class, far))
    assert merged == (first, other_class, far)


def test_out_of_region_overlapping_selected_signature_is_dropped(detection):
    selected = detection(bbox=(100, 1600, 500, 120))
    overlapping = detection(bbox=(103, 1598, 498, 122))
    elsewhere = detection(bbox=(900, 100, 100, 50))
    kept = _without_selected_overlap((overlapping, elsewhere), (selected,))
    assert kept == (elsewhere,)
    assert _without_selected_overlap((overlapping,), ()) == (overlapping,)


def test_rescued_signature_is_not_also_reported_out_of_region(
    make_pdf, pipeline_factory, detection
):
    bundle = pipeline_factory(decision=Mock())
    real = detection(bbox=(100, 300, 280, 100))
    near_duplicate = detection(bbox=(102, 301, 280, 100))
    bundle.use_case.decision.evaluate.return_value = DecisionOutcome(
        (real,), (near_duplicate,), (near_duplicate,)
    )
    bundle.detector.detect.return_value = [real]
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.status == "SIGNATURE_FOUND"
    assert len(result.extracted_signatures) == 1
    assert not [
        r for r in result.rejected_extractions
        if r.rejection_reason is ExtractionRejectionReason.OUT_OF_FORM_REGION
    ]


def test_model_unavailable_remains_typed(make_pdf, pipeline_factory):
    bundle = pipeline_factory()
    bundle.detector.detect.side_effect = ModelUnavailableError("Modelo no disponible")
    with pytest.raises(ModelUnavailableError):
        bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")


def test_model_failure_on_one_page_does_not_discard_other_page(
    make_pdf,
    pipeline_factory,
    detection,
):
    bundle = pipeline_factory()
    bundle.detector.detect.side_effect = [
        ModelUnavailableError("Modelo no disponible"),
        [detection()],
    ]
    result = bundle.use_case.process(
        make_pdf(("ONE", "TWO")), document_id="test", correlation_id="req-test0001"
    )
    assert result.status == "SIGNATURE_FOUND"
    assert result.page_index == 1
    assert result.pages_summary[0].status == "PROCESSING_ERROR"


@pytest.mark.parametrize(
    "kind,expected", [(DocumentType.ACTA_ENTREGA, False), (DocumentType.ACTA_MOMENTOS, True)]
)
def test_header_strip_only_for_moments(make_pdf, pipeline_factory, detection, kind, expected):
    bundle = pipeline_factory()
    bundle.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        DocumentValidation(kind, True, 0.98, 0, None, "ok"), image
    )
    bundle.detector.detect.return_value = [detection()]
    bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert bundle.extractor.extract.call_args.kwargs["allow_header_strip"] is expected


@pytest.mark.parametrize(
    "selected,low,expected",
    [
        ((), False, "NO_SIGNATURE"),
        ((), True, "LOW_QUALITY_DOCUMENT"),
        (("Datos_Manuscritos",), True, "UNCERTAIN"),
        (("Firma",), True, "EXTRACTION_REJECTED"),
    ],
)
def test_status_precedence(detection, selected, low, expected):
    quality = replace(evaluate_quality(np.full((80, 80, 3), 255, np.uint8)), is_low_quality=low)
    candidates = [detection(name) for name in selected]
    assert _operational_status(candidates, quality, False) == expected
    assert _operational_status(candidates, quality, True) == "SIGNATURE_FOUND"


def test_weak_signature_also_triggers_support(make_pdf, pipeline_factory, detection):
    bundle = pipeline_factory(decision=Mock())
    weak = detection(confidence=0.20)
    bundle.use_case.decision.evaluate.return_value = DecisionOutcome((weak,))
    bundle.detector.detect.return_value = [weak]
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.status == "SIGNATURE_FOUND"
    assert bundle.detector.detect.call_args.kwargs == {"confidence": 0.10}


def test_scanned_borderline_classification_rescued_by_form_crop(
    make_pdf, pipeline_factory, detection
):
    bundle = pipeline_factory()
    bundle.reader.read_page.side_effect = None
    bundle.reader.read_page.return_value = (NativePageInfo(1, 1, 0, has_text=False), "")
    bundle.renderer.render_page.return_value = np.full((1000, 800, 3), 255, np.uint8)

    def classify(image, **kw):
        if image.shape[:2] == (1000, 800):
            return ClassificationOutcome(
                DocumentValidation(
                    DocumentType.UNKNOWN, False, 0.73, 0, None, "below_confidence_threshold"
                ),
                image,
            )
        assert image.shape[:2] == (600, 600)
        return ClassificationOutcome(
            DocumentValidation(
                DocumentType.ACTA_ENTREGA, True, 0.98, 0, None, "authorized_document"
            ),
            image,
        )

    bundle.classifier.classify.side_effect = classify
    bundle.detector.detect.return_value = [
        detection("Acta_Entrega", 0.88, (100, 200, 600, 600)),
        detection("Firma", 0.84, (200, 600, 260, 95)),
    ]

    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")

    assert result.status == ProcessingStatus.SIGNATURE_FOUND
    assert result.document_type == DocumentType.ACTA_ENTREGA
    assert result.document_validation.confidence == 0.98
    assert bundle.detector.detect.call_count == 1


@pytest.mark.parametrize(
    "box,form_conf,crop_authorized",
    [
        ((100, 200, 600, 600), 0.70, True),
        ((100, 200, 199, 300), 0.90, True),
        ((0, 0, 780, 960), 0.90, True),
        ((100, 200, 600, 600), 0.90, False),
    ],
)
def test_form_crop_rescue_skips_full_page_small_untrusted_and_unauthorized_crops(
    detection, box, form_conf, crop_authorized
):
    image = np.full((1000, 800, 3), 255, np.uint8)
    detector = Mock()
    detector.detect.return_value = [detection("Acta_Entrega", form_conf, box)]
    classifier = Mock()
    classifier.classify.return_value = ClassificationOutcome(
        DocumentValidation(
            DocumentType.ACTA_ENTREGA if crop_authorized else DocumentType.UNKNOWN,
            crop_authorized,
            0.98 if crop_authorized else 0.40,
            0,
            None,
            "authorized_document" if crop_authorized else "classified_as_unknown",
        ),
        image,
    )

    assert (
        _rescue_classification_on_form_crop(image, detector, classifier) is None
    )


def test_rotate_clockwise_handles_all_angles():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[0, 0] = [10, 20, 30]

    assert _rotate_clockwise(image, 0) is image

    rot90 = _rotate_clockwise(image, 90)
    assert rot90.shape == (6, 4, 3)
    assert tuple(rot90[0, 3]) == (10, 20, 30)

    rot180 = _rotate_clockwise(image, 180)
    assert rot180.shape == (4, 6, 3)
    assert tuple(rot180[3, 5]) == (10, 20, 30)

    rot270 = _rotate_clockwise(image, 270)
    assert rot270.shape == (6, 4, 3)
    assert tuple(rot270[5, 0]) == (10, 20, 30)


def _scanned_rejected_bundle(pipeline_factory, reason, probabilities):
    bundle = pipeline_factory()
    bundle.reader.read_page.side_effect = None
    bundle.reader.read_page.return_value = (NativePageInfo(1, 1, 0, has_text=False), "")
    bundle.renderer.render_page.return_value = np.full((1000, 800, 3), 255, np.uint8)

    def classify(image, **kw):
        if image.shape[:2] == (1000, 800):
            return ClassificationOutcome(
                DocumentValidation(
                    DocumentType.UNKNOWN, False, 0.73, 0, None, reason, probabilities
                ),
                image,
            )
        return ClassificationOutcome(
            DocumentValidation(
                DocumentType.ACTA_ENTREGA, True, 0.98, 0, None, "authorized_document"
            ),
            image,
        )

    bundle.classifier.classify.side_effect = classify
    return bundle


def test_confident_unknown_scanned_page_does_not_trigger_form_crop_rescue(
    make_pdf, pipeline_factory
):
    bundle = _scanned_rejected_bundle(
        pipeline_factory, "classified_as_unknown", {"unknown": 0.99}
    )

    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")

    assert result.status == ProcessingStatus.DOCUMENT_REJECTED
    bundle.detector.detect.assert_not_called()


@pytest.mark.parametrize(
    "reason,probabilities",
    [
        ("classified_as_unknown", {"unknown": 0.60, "acta_entrega": 0.40}),
        ("below_confidence_threshold", {"unknown": 0.99}),
    ],
)
def test_scanned_rejection_still_triggers_form_crop_rescue(
    make_pdf, pipeline_factory, detection, reason, probabilities
):
    bundle = _scanned_rejected_bundle(pipeline_factory, reason, probabilities)
    bundle.detector.detect.return_value = [
        detection("Acta_Entrega", 0.88, (100, 200, 600, 600)),
        detection("Firma", 0.84, (200, 600, 260, 95)),
    ]

    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")

    bundle.detector.detect.assert_called()
    assert result.status == ProcessingStatus.SIGNATURE_FOUND
    assert result.document_type == DocumentType.ACTA_ENTREGA


@pytest.mark.parametrize(
    "authorized,has_text,reason,probabilities,expected",
    [
        (True, False, "authorized_document", {}, False),
        (False, True, "below_confidence_threshold", {}, False),
        (False, False, "rejected_by_unknown_text_marker", {}, False),
        (False, False, "below_confidence_threshold", {"unknown": 0.99}, True),
        (False, False, "classified_as_unknown", {"unknown": 0.99}, False),
        (False, False, "classified_as_unknown", {"unknown": 0.85}, False),
        (False, False, "classified_as_unknown", {"unknown": 0.60}, True),
        (False, False, "classified_as_unknown", {}, True),
    ],
)
def test_should_attempt_form_crop_rescue(authorized, has_text, reason, probabilities, expected):
    validation = DocumentValidation(
        DocumentType.UNKNOWN, authorized, 0.7, 0, None, reason, probabilities
    )

    assert _should_attempt_form_crop_rescue(validation, has_text) is expected


def test_text_rejected_scanned_page_does_not_trigger_form_crop_rescue(make_pdf, pipeline_factory):
    bundle = pipeline_factory()
    bundle.reader.read_page.side_effect = None
    bundle.reader.read_page.return_value = (NativePageInfo(1, 1, 0, has_text=False), "")
    bundle.classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
        DocumentValidation(
            DocumentType.UNKNOWN,
            False,
            1.0,
            0,
            "unknown_text_marker",
            "rejected_by_unknown_text_marker",
        ),
        image,
    )

    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")

    assert result.status == ProcessingStatus.DOCUMENT_REJECTED
    bundle.detector.detect.assert_not_called()


def test_cached_first_detect_delegates_on_rotated_or_custom_confidence(detection):
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    other = np.zeros((100, 100, 3), dtype=np.uint8)
    cached_list = [detection("Acta_Entrega", 0.9)]
    delegate = Mock()
    delegate.detect.return_value = [detection("Firma", 0.8)]

    proxy = _CachedFirstDetect(delegate, image, cached_list)

    assert proxy.model_version == delegate.model_version
    assert proxy.state() == delegate.state.return_value
    proxy.warm_up()
    delegate.warm_up.assert_called_once_with()
    assert proxy.detect(other) == delegate.detect.return_value
    assert proxy.detect(image, confidence=0.10) == delegate.detect.return_value
    assert proxy.detect(image) == cached_list
    assert proxy.detect(image) == delegate.detect.return_value
    assert delegate.detect.call_count == 3
