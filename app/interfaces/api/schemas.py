"""HTTP contracts and explicit serializers for domain results."""

from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import DocumentMode, DocumentType, ProcessingStatus
from app.domain.models import (
    BoundingBox,
    DocumentValidation,
    LiveFrameResult,
    NativePageInfo,
    PageSummary,
    PngValidation,
    QualityMetrics,
    SignatureExtractionResult,
)

MAX_SIGNATURE_BASE64_CHARS = 4_000_000


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pdf_path: str = Field(max_length=1024)
    page_index: int | None = Field(default=None, ge=0)
    document_mode: DocumentMode = DocumentMode.STRICT_ACTA
    inline_base64: bool = False


class ActualizarFirmaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    DisId: str = Field(min_length=1, max_length=80)
    DisDetId: int = Field(ge=1)
    DisDetFacFacSec: str = Field(min_length=1, max_length=80)
    DisDetFirLong: str = Field(min_length=1, max_length=MAX_SIGNATURE_BASE64_CHARS)
    DisDetFirUsuCre: str = Field(default="UserIA", min_length=1, max_length=100)


class DetectionResponse(BaseModel):
    class_name: str = Field(alias="class")
    confidence: float
    final_score: float
    decision: str
    bbox: BoundingBox
    suppression_reason: str | None = None
    suppressed_by: BoundingBox | None = None


class ExtractedResponse(BaseModel):
    class_name: str = Field(alias="class")
    confidence: float
    final_score: float
    decision: str
    bbox: BoundingBox
    mask_url: str
    segmented_image_url: str
    png_validation: PngValidation
    is_primary: bool
    bbox_normalized: list[float] | None = None
    signature_color: list[int] | None = None
    image_base64: str | None = None
    mask_base64: str | None = None


class RejectedResponse(BaseModel):
    class_name: str = Field(alias="class")
    confidence: float
    bbox: BoundingBox
    rejection_reason: str
    png_validation: PngValidation | None


class AnalysisResponse(BaseModel):
    run_id: str
    correlation_id: str
    document_id: str
    pdf_sha256: str
    status: ProcessingStatus
    document_mode: DocumentMode = DocumentMode.STRICT_ACTA
    document_type: DocumentType | None
    document_validation: DocumentValidation | None
    confidence: float
    quality_score: float
    bbox: BoundingBox
    bbox_normalized: list[float] | None = None
    signature_color: list[int] | None = None
    class_name: str | None = Field(alias="class")
    mask_url: str | None
    segmented_image_url: str | None
    image_base64: str | None = None
    mask_base64: str | None = None
    debug_image_url: str | None
    extracted_signatures: list[ExtractedResponse]
    rejected_extractions: list[RejectedResponse]
    png_validation: PngValidation | None
    quality: QualityMetrics | None
    pdf_native: NativePageInfo | None
    detections: list[DetectionResponse]
    suppressed_detections: list[DetectionResponse]
    pages_summary: list[PageSummary]
    model_version: str | None
    classifier_version: str | None
    route: str | None
    processing_time_ms: int
    page_index: int
    total_pages: int
    pages_analyzed: int
    error: str | None


def _rename_classes(value: Any) -> Any:
    if isinstance(value, dict):
        return {"class" if k == "class_name" else k: _rename_classes(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_rename_classes(v) for v in value]
    return value


def serialize_result(result: SignatureExtractionResult) -> dict[str, Any]:
    data = _rename_classes(asdict(result))
    data["pdf_native"] = data.pop("native_info")
    primary = result.primary_signature
    data.update(
        {
            "confidence": primary.confidence if primary else 0.0,
            "quality_score": result.quality.quality_score if result.quality else 0.0,
            "bbox": asdict(primary.bbox if primary else BoundingBox(0, 0, 0, 0)),
            "bbox_normalized": list(primary.bbox_normalized)
            if primary and primary.bbox_normalized is not None
            else None,
            "signature_color": list(primary.signature_color)
            if primary and primary.signature_color is not None
            else None,
            "class": primary.class_name if primary else None,
            "mask_url": primary.mask_url if primary else None,
            "segmented_image_url": primary.segmented_image_url if primary else None,
            "image_base64": primary.image_base64 if primary else None,
            "mask_base64": primary.mask_base64 if primary else None,
        }
    )
    return AnalysisResponse.model_validate(data).model_dump(mode="json", by_alias=True)


def serialize_live(result: LiveFrameResult) -> dict[str, Any]:
    data = _rename_classes(asdict(result))
    for field in ("detections", "suppressed_detections", "pending_detections"):
        for detection in data[field]:
            detection["bbox"] = list(detection["bbox"].values())
            if detection.get("suppressed_by") is not None:
                detection["suppressed_by"] = list(detection["suppressed_by"].values())
    return data
