from dataclasses import FrozenInstanceError, replace

import pytest

from app.domain.enums import DetectionDecision, ProcessingStatus
from app.domain.models import (
    BoundingBox,
    DetectionCandidate,
    ExtractedSignature,
    PngValidation,
    SignatureExtractionResult,
)


@pytest.mark.parametrize("box", [(0, 0, -1, 2), (0, 0, 1, -2)])
def test_negative_dimensions_rejected(box):
    with pytest.raises(ValueError):
        BoundingBox(*box)


def test_candidates_and_boxes_are_immutable():
    candidate = DetectionCandidate("Firma", 0.9, BoundingBox(0, 0, 100, 40))
    with pytest.raises(FrozenInstanceError):
        candidate.confidence = 0.2
    with pytest.raises(FrozenInstanceError):
        candidate.bbox.x = 1
    assert replace(candidate, confidence=0.2).bbox is candidate.bbox


def signature(primary=True):
    return ExtractedSignature(
        "Firma",
        0.9,
        0.9,
        DetectionDecision.ACCEPTED,
        BoundingBox(0, 0, 100, 40),
        "/mask",
        "/segmented",
        PngValidation(True, "ok"),
        primary,
    )


@pytest.mark.parametrize("signatures", [(), (signature(False),), (signature(), signature())])
def test_found_requires_exactly_one_primary(signatures):
    with pytest.raises(ValueError):
        SignatureExtractionResult(
            "run",
            "corr",
            "doc",
            "hash",
            ProcessingStatus.SIGNATURE_FOUND,
            extracted_signatures=signatures,
        )


def test_signature_result_invariants_and_primary():
    sig = signature()
    result = SignatureExtractionResult(
        "run", "corr", "doc", "hash", ProcessingStatus.SIGNATURE_FOUND, extracted_signatures=(sig,)
    )
    assert result.primary_signature is sig
    with pytest.raises(ValueError):
        replace(result, status=ProcessingStatus.NO_SIGNATURE)
    assert (
        replace(
            result, status=ProcessingStatus.NO_SIGNATURE, extracted_signatures=()
        ).primary_signature
        is None
    )


def test_bounding_box_normalized_clamps_and_handles_zero_dimensions():
    box = BoundingBox(100, 50, 300, 150)
    assert box.normalized(1000, 500) == (0.1, 0.1, 0.4, 0.4)
    assert BoundingBox(900, 400, 200, 200).normalized(1000, 500) == (0.9, 0.8, 1.0, 1.0)
    assert BoundingBox(0, 0, 0, 10).normalized(1000, 500) == (0.0, 0.0, 0.0, 0.0)
    assert box.normalized(0, 500) == (0.0, 0.0, 0.0, 0.0)
