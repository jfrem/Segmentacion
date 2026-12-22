from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from app.domain.errors import ArtifactWriteError
from app.domain.models import DecisionOutcome, InkCrop


def test_invalid_png_export_rejected(make_pdf, pipeline_factory, detection):
    bundle = pipeline_factory()
    bundle.detector.detect.return_value = [detection(confidence=0.88, bbox=(120, 600, 280, 100))]
    rgba = np.zeros((80, 220, 4), np.uint8)
    bundle.extractor.extract.return_value = InkCrop(rgba, rgba[:, :, 3])
    result = bundle.use_case.process(
        make_pdf(("ACTA DE ENTREGA DE MEDICAMENTOS",)),
        document_id="blank_sig",
        correlation_id="req-test0001",
    )
    assert result.status == "EXTRACTION_REJECTED"
    assert result.extracted_signatures == ()
    assert result.primary_signature is None
    assert len(result.rejected_extractions) == 1
    assert result.rejected_extractions[0].png_validation.is_valid is False
    assert result.png_validation.is_valid is False
    assert result.png_validation.reason == "empty_or_faint_ink"
    bundle.store.save_signature.assert_not_called()


def test_all_outside_form_are_rejected(make_pdf, pipeline_factory, detection):
    bundle = pipeline_factory()
    acta = detection("Acta_Entrega", 0.95, (60, 250, 1580, 1040))
    external = detection("Firma", 0.60, (140, 1390, 640, 230))
    bundle.detector.detect.side_effect = [[acta, external], []]
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.status == "EXTRACTION_REJECTED"
    assert result.png_validation is None
    assert len(result.rejected_extractions) == 1
    assert result.rejected_extractions[0].rejection_reason == "out_of_form_region"
    bundle.extractor.extract.assert_not_called()
    bundle.store.save_signature.assert_not_called()


def test_png_write_failure_is_rejection(make_pdf, pipeline_factory, detection):
    bundle = pipeline_factory()
    bundle.detector.detect.return_value = [detection()]
    bundle.store.save_signature.side_effect = ArtifactWriteError("No se pudo guardar el artefacto")
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.status == "EXTRACTION_REJECTED"
    assert result.rejected_extractions[0].rejection_reason == "png_validation"
    assert result.png_validation.reason == "png_write_failed"


def test_png_rejections_before_outside_and_union_of_retry(make_pdf, pipeline_factory, detection):
    policy = Mock()
    acta = detection("Acta_Entrega", 0.95, (0, 0, 400, 400))
    outside = detection("Firma", 0.6, (800, 800, 200, 100))
    second_outside = detection("Firma", 0.5, (900, 900, 200, 100))
    signature = detection("Firma", 0.9, (40, 250, 200, 100))
    policy.evaluate.side_effect = [
        DecisionOutcome((acta,), (outside,), (outside,)),
        DecisionOutcome((signature,), (outside, second_outside), (outside, second_outside)),
    ]
    bundle = pipeline_factory(decision=policy)
    bundle.detector.detect.side_effect = [[acta, outside], [signature]]
    rgba = np.zeros((80, 220, 4), np.uint8)
    bundle.extractor.extract.return_value = InkCrop(rgba, rgba[:, :, 3])
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert [r.rejection_reason for r in result.rejected_extractions] == [
        "png_validation",
        "out_of_form_region",
        "out_of_form_region",
    ]
    assert result.png_validation is result.rejected_extractions[0].png_validation


def test_primary_uses_first_valid_firma_then_stamp(
    make_pdf, pipeline_factory, detection, valid_crop
):
    policy = Mock()
    policy.evaluate.return_value = DecisionOutcome(
        (
            detection("Sello", 0.99, (0, 0, 200, 100)),
            detection("Firma", 0.9, (250, 300, 200, 100)),
            detection("Firma", 0.8, (0, 300, 200, 100)),
        )
    )
    bundle = pipeline_factory(decision=policy)
    rgba = np.zeros((80, 220, 4), np.uint8)
    bundle.extractor.extract.side_effect = [InkCrop(rgba, rgba[:, :, 3]), valid_crop, valid_crop]
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.status == "SIGNATURE_FOUND"
    assert result.primary_signature.class_name == "Firma"
    assert result.primary_signature.confidence == 0.8
    assert [r.class_name for r in result.extracted_signatures] == ["Firma", "Sello"]
    assert sum(r.is_primary for r in result.extracted_signatures) == 1
    assert result.png_validation.is_valid
    assert len(result.rejected_extractions) == 1


def test_support_rejections_remain_in_union(make_pdf, pipeline_factory, detection):
    policy = Mock()
    compact = detection(bbox=(30, 200, 180, 50))
    outside = detection(bbox=(800, 800, 180, 100))
    policy.evaluate.side_effect = [
        DecisionOutcome((compact,), (outside,), (outside,)),
        DecisionOutcome((replace(compact, confidence=0.99),)),
    ]
    bundle = pipeline_factory(decision=policy)
    result = bundle.use_case.process(make_pdf(), document_id="test", correlation_id="req-test0001")
    assert result.status == "SIGNATURE_FOUND"
    assert len(result.rejected_extractions) == 1
