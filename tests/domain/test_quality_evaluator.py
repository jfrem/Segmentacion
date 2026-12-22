import numpy as np
from PIL import Image

from app.domain.enums import DocumentSourceKind
from app.domain.models import NativePageInfo
from app.domain.quality_policy import classify_document_source, evaluate_quality


def _image_with_text_bars(width=1400, height=1800, bg_value=255, ink_value=0):
    arr = np.full((height, width, 3), bg_value, dtype=np.uint8)
    for y in range(200, 1100, 180):
        arr[y : y + 6, 200 : width - 200] = ink_value
    return Image.fromarray(arr, mode="RGB")


def test_classify_document_source_handles_valid_and_unknown_inputs():
    assert classify_document_source(None) == DocumentSourceKind.SCANNED_OR_CAMERA
    assert (
        classify_document_source(
            NativePageInfo(page_count=1, image_count=0, vector_object_count=0, has_text=False)
        )
        == DocumentSourceKind.SCANNED_OR_CAMERA
    )
    assert (
        classify_document_source(
            NativePageInfo(has_text=False, vector_object_count=0, image_count=1, page_count=1)
        )
        == DocumentSourceKind.SCANNED_OR_CAMERA
    )
    assert (
        classify_document_source(
            NativePageInfo(has_text=True, vector_object_count=0, page_count=1, image_count=0)
        )
        == DocumentSourceKind.DIGITAL_PDF
    )
    assert (
        classify_document_source(
            NativePageInfo(has_text=False, vector_object_count=12, page_count=1, image_count=0)
        )
        == DocumentSourceKind.DIGITAL_PDF
    )


def test_digital_pdf_with_white_background_is_not_flagged_low_quality():
    img = _image_with_text_bars(bg_value=255, ink_value=10)
    metrics = evaluate_quality(
        np.array(img),
        native_info=NativePageInfo(
            has_text=True, vector_object_count=20, page_count=1, image_count=0
        ),
    )
    assert metrics.document_source == "digital_pdf"
    assert metrics.brightness_score > 245
    assert metrics.lighting_score == 1.0
    assert metrics.is_low_quality is False


def test_digital_pdf_blank_page_is_flagged_low_quality():
    blank_img = Image.fromarray(np.full((1400, 1400, 3), 255, dtype=np.uint8), mode="RGB")
    metrics = evaluate_quality(
        np.array(blank_img),
        native_info=NativePageInfo(
            has_text=True, vector_object_count=1, page_count=1, image_count=0
        ),
    )
    assert metrics.document_source == "digital_pdf"
    assert metrics.lighting_score == 0.0
    assert metrics.is_low_quality is True


def test_scanned_overexposed_image_still_flagged_low_quality():
    overexposed = _image_with_text_bars(bg_value=252, ink_value=240)
    metrics = evaluate_quality(
        np.array(overexposed),
        native_info=NativePageInfo(
            has_text=False, vector_object_count=0, page_count=1, image_count=0
        ),
    )
    assert metrics.document_source == "scanned_or_camera"
    assert metrics.brightness_score > 245
    assert metrics.is_low_quality is True


def test_scanned_clean_white_paper_with_clear_ink_is_not_flagged_low_quality():
    clean_scan = _image_with_text_bars(bg_value=255, ink_value=20)
    metrics = evaluate_quality(
        np.array(clean_scan),
        native_info=NativePageInfo(
            has_text=False, vector_object_count=0, page_count=1, image_count=1
        ),
    )
    assert metrics.document_source == "scanned_or_camera"
    assert metrics.brightness_score > 245
    assert metrics.quality_score >= 0.80
    assert metrics.is_low_quality is False


def test_scanned_page_with_wide_black_border_measures_paper_brightness():
    arr = np.zeros((1600, 1400, 3), dtype=np.uint8)
    arr[200:1400, 200:1200] = 185
    for y in range(300, 1300, 100):
        arr[y : y + 12, 300:1100] = 20
    img = Image.fromarray(arr, mode="RGB")
    metrics = evaluate_quality(np.array(img))
    assert metrics.document_source == "scanned_or_camera"
    assert 150 <= metrics.brightness_score <= 195
    assert metrics.is_low_quality is False


def test_dark_camera_frame_is_flagged_low_quality():
    dark = Image.fromarray(np.full((1200, 1200, 3), 10, dtype=np.uint8), mode="RGB")
    metrics = evaluate_quality(np.array(dark))
    assert metrics.brightness_score < 35
    assert metrics.is_low_quality is True
