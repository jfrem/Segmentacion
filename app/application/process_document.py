"""Document orchestration through ports; page failures remain isolated."""

import hashlib
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.application.identifiers import new_run_id
from app.application.ports import (
    ArtifactStorePort,
    DocumentClassifierPort,
    OrientationNormalizerPort,
    PdfReaderPort,
    PdfRendererPort,
    SignatureDetectorPort,
    SignatureExtractorPort,
)
from app.domain.decision_policy import DecisionPolicy, order_for_export
from app.domain.enums import (
    FORM_CLASSES,
    HANDWRITTEN_CLASSES,
    SIGNATURE_AND_STAMP_CLASSES,
    SIGNATURE_CLASSES,
    DocumentMode,
    DocumentType,
    ExtractionRejectionReason,
    ProcessingStatus,
)
from app.domain.errors import AppError, ArtifactWriteError, InvalidInputError, ModelUnavailableError
from app.domain.geometry import compute_iou, containment_ratio
from app.domain.models import (
    AuditRunMetadata,
    ClassificationOutcome,
    DetectionCandidate,
    DocumentValidation,
    ExtractedSignature,
    PageSummary,
    QualityMetrics,
    RejectedExtraction,
    SignatureExtractionResult,
)
from app.domain.png_policy import compute_signature_color, encode_png_base64, validate_rgba
from app.domain.quality_policy import evaluate_quality

logger = logging.getLogger(__name__)
_DOCUMENT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,80}")
_ERROR = "Error interno procesando el documento."
_CLASSIFIER_UNAVAILABLE = "document_classifier_unavailable"
_CROP_RESCUE_MAX_UNKNOWN_PROB = 0.85
_CROP_RESCUE_MIN_FORM_CONF = 0.75
_CROP_RESCUE_MAX_AREA_RATIO = 0.85
_ACTA_RETRY_MIN_FORM_CONF = 0.50
_SUPPORT_RETRY_MAX_HEIGHT_PX = 85
_SUPPORT_RETRY_MAX_CONFIDENCE = 0.25
_MIN_FORM_CROP_SIDE = 200
_SAME_BOX_IOU = 0.5
_SAME_BOX_CONTAINMENT = 0.8
# Lower is more informative when no page has a signature (multi-page result selection).
_STATUS_INFORMATIVENESS = {
    ProcessingStatus.EXTRACTION_REJECTED: 0,
    ProcessingStatus.UNCERTAIN: 1,
    ProcessingStatus.LOW_QUALITY_DOCUMENT: 2,
    ProcessingStatus.NO_SIGNATURE: 3,
}


def _align_document_class_labels(
    detections: Sequence[DetectionCandidate], document_type: DocumentType
) -> tuple[DetectionCandidate, ...]:
    return tuple(
        replace(d, class_name="Acta_Momentos")
        if document_type is DocumentType.ACTA_MOMENTOS and d.class_key == "acta_entrega"
        else d
        for d in detections
    )


def _rotate_clockwise(image_rgb: np.ndarray, angle: int) -> np.ndarray:
    turns = {90: -1, 180: 2, 270: 1}.get(angle)
    if turns is None:
        return image_rgb
    return np.ascontiguousarray(np.rot90(image_rgb, turns))


def _best_form_crop(
    image_rgb: np.ndarray,
    detections: Sequence[DetectionCandidate],
    *,
    min_confidence: float,
) -> tuple[list[DetectionCandidate], tuple[int, int, int, int]] | None:
    forms = [
        d for d in detections if d.class_key in FORM_CLASSES and d.confidence >= min_confidence
    ]
    if not forms:
        return None
    box = max(forms, key=lambda d: d.confidence).bbox
    height, width = image_rgb.shape[:2]
    x0, y0 = max(0, box.x), max(0, box.y)
    x1, y1 = min(width, box.right), min(height, box.bottom)
    if x1 - x0 < _MIN_FORM_CROP_SIDE or y1 - y0 < _MIN_FORM_CROP_SIDE:
        return None
    return forms, (x0, y0, x1, y1)


def _should_attempt_form_crop_rescue(validation: DocumentValidation, has_text: bool) -> bool:
    if validation.is_authorized or has_text:
        return False
    if validation.reason == "below_confidence_threshold":
        return True
    if validation.reason != "classified_as_unknown":
        return False
    probs = validation.probabilities
    return not probs or probs.get("unknown", 0.0) < _CROP_RESCUE_MAX_UNKNOWN_PROB


class _CachedFirstDetect:
    """Reutiliza una sola vez detecciones ya calculadas sobre la misma imagen."""

    def __init__(
        self,
        detector: SignatureDetectorPort,
        image_rgb: np.ndarray,
        detections: list[DetectionCandidate],
    ) -> None:
        self._detector = detector
        self._image = image_rgb
        self._detections: list[DetectionCandidate] | None = detections

    @property
    def model_version(self) -> str:
        return self._detector.model_version

    def state(self):
        return self._detector.state()

    def warm_up(self) -> None:
        self._detector.warm_up()

    def detect(
        self, image_rgb: np.ndarray, confidence: float | None = None
    ) -> list[DetectionCandidate]:
        if self._detections is not None and image_rgb is self._image and confidence is None:
            cached, self._detections = self._detections, None
            return cached
        return self._detector.detect(image_rgb, confidence=confidence)


def _rescue_classification_on_form_crop(
    image_rgb: np.ndarray,
    detector: SignatureDetectorPort,
    classifier: DocumentClassifierPort,
) -> tuple[ClassificationOutcome, list[DetectionCandidate]] | None:
    """Re-clasifica el recorte del formulario en fotos/escaneos con margenes amplios."""
    detections = detector.detect(image_rgb)
    form_crop = _best_form_crop(
        image_rgb, detections, min_confidence=_CROP_RESCUE_MIN_FORM_CONF
    )
    if form_crop is None:
        return None
    _, (x0, y0, x1, y1) = form_crop
    height, width = image_rgb.shape[:2]
    if ((x1 - x0) * (y1 - y0)) / float(max(1, width * height)) >= _CROP_RESCUE_MAX_AREA_RATIO:
        return None
    rescued = classifier.classify(image_rgb[y0:y1, x0:x1], has_text=False)
    if not rescued.validation.is_authorized:
        return None
    outcome = ClassificationOutcome(
        rescued.validation,
        _rotate_clockwise(image_rgb, rescued.validation.orientation_angle),
    )
    return outcome, detections


def _detect_on_acta_crop(
    image_rgb: np.ndarray,
    detections: Sequence[DetectionCandidate],
    detector: SignatureDetectorPort,
) -> tuple[DetectionCandidate, ...] | None:
    form_crop = _best_form_crop(
        image_rgb, detections, min_confidence=_ACTA_RETRY_MIN_FORM_CONF
    )
    if form_crop is None:
        return None
    actas, (x0, y0, x1, y1) = form_crop
    cropped = detector.detect(image_rgb[y0:y1, x0:x1])
    if not any(d.class_key in SIGNATURE_AND_STAMP_CLASSES for d in cropped):
        return None
    shifted = [
        replace(
            d,
            bbox=d.bbox.translated(x0, y0),
            polygon=tuple((x + x0, y + y0) for x, y in d.polygon) if d.polygon else None,
        )
        for d in cropped
        if d.class_key not in FORM_CLASSES
    ]
    return tuple(actas + shifted)


def _operational_status(
    selected: Sequence[DetectionCandidate],
    quality: QualityMetrics,
    has_valid_signature: bool,
    out_of_region: Sequence[DetectionCandidate] = (),
) -> ProcessingStatus:
    if has_valid_signature:
        return ProcessingStatus.SIGNATURE_FOUND
    if out_of_region or any(d.class_key in SIGNATURE_AND_STAMP_CLASSES for d in selected):
        return ProcessingStatus.EXTRACTION_REJECTED
    if any(d.class_key in HANDWRITTEN_CLASSES for d in selected):
        return ProcessingStatus.UNCERTAIN
    if quality.is_low_quality:
        return ProcessingStatus.LOW_QUALITY_DOCUMENT
    return ProcessingStatus.NO_SIGNATURE


def _select_best_page_result(
    results: Sequence[SignatureExtractionResult],
) -> SignatureExtractionResult:
    found = [r for r in results if r.status is ProcessingStatus.SIGNATURE_FOUND]
    if found:
        # RN-04 (D-25): a Firma primary beats a Sello primary; confidence breaks ties.
        return max(
            found,
            key=lambda r: (
                r.primary_signature.class_name.strip().lower() in SIGNATURE_CLASSES,
                r.primary_signature.confidence,
            ),
        )
    # A page that crashed may have held the signature: never report a clean "no signature".
    errored = next((r for r in results if r.status is ProcessingStatus.PROCESSING_ERROR), None)
    if errored is not None:
        return errored
    authorized = [r for r in results if r.status is not ProcessingStatus.DOCUMENT_REJECTED]
    if authorized:
        # Most informative status first (a detection beats nothing); the first page wins ties.
        unknown = len(_STATUS_INFORMATIVENESS)
        return min(authorized, key=lambda r: _STATUS_INFORMATIVENESS.get(r.status, unknown))
    return results[0]


def _same_region(a: DetectionCandidate, b: DetectionCandidate) -> bool:
    return (
        compute_iou(a.bbox, b.bbox) >= _SAME_BOX_IOU
        or containment_ratio(a.bbox, b.bbox) >= _SAME_BOX_CONTAINMENT
        or containment_ratio(b.bbox, a.bbox) >= _SAME_BOX_CONTAINMENT
    )


def _union_detections(*groups: Sequence[DetectionCandidate]) -> tuple[DetectionCandidate, ...]:
    result: list[DetectionCandidate] = []
    for group in groups:
        for candidate in group:
            if not any(
                d.class_key == candidate.class_key and _same_region(d, candidate) for d in result
            ):
                result.append(candidate)
    return tuple(result)


def _without_selected_overlap(
    outside: Sequence[DetectionCandidate], selected: Sequence[DetectionCandidate]
) -> tuple[DetectionCandidate, ...]:
    chosen = [d for d in selected if d.class_key in SIGNATURE_AND_STAMP_CLASSES]
    return tuple(d for d in outside if not any(_same_region(d, s) for s in chosen))


class ProcessDocumentUseCase:
    def __init__(
        self,
        reader: PdfReaderPort,
        renderer: PdfRendererPort,
        classifier: DocumentClassifierPort,
        detector: SignatureDetectorPort,
        orientation: OrientationNormalizerPort,
        extractor: SignatureExtractorPort,
        store: ArtifactStorePort,
        decision: DecisionPolicy | None = None,
        *,
        max_pdf_pages: int = 10,
        pdf_dpi: int = 200,
        pdf_max_dimension: int = 2800,
        support_detection_confidence: float = 0.10,
    ) -> None:
        self.reader = reader
        self.renderer = renderer
        self.classifier = classifier
        self.detector = detector
        self.orientation = orientation
        self.extractor = extractor
        self.store = store
        self.decision = decision or DecisionPolicy()
        self.max_pdf_pages = max(1, max_pdf_pages)
        self.pdf_dpi = pdf_dpi
        self.pdf_max_dimension = pdf_max_dimension
        self.support_detection_confidence = support_detection_confidence

    def process(
        self,
        pdf_path: Path,
        *,
        document_id: str,
        correlation_id: str,
        page_index: int | None = None,
        document_mode: DocumentMode = DocumentMode.STRICT_ACTA,
        inline_base64: bool = False,
    ) -> SignatureExtractionResult:
        if not _DOCUMENT_ID_PATTERN.fullmatch(document_id):
            raise InvalidInputError("Identificador de documento no válido.")
        started = time.perf_counter()
        base = SignatureExtractionResult(
            run_id=new_run_id(),
            correlation_id=correlation_id,
            document_id=document_id,
            pdf_sha256="",
            status=ProcessingStatus.PROCESSING_ERROR,
            document_mode=document_mode,
            model_version=self.detector.model_version,
            classifier_version=self.classifier.model_version,
        )
        results: list[SignatureExtractionResult] = []
        unavailable_models: list[ModelUnavailableError] = []
        try:
            with Path(pdf_path).open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            count = self.reader.page_count(pdf_path)
            base = replace(base, pdf_sha256=digest, total_pages=count)
            if page_index is not None and not 0 <= page_index < count:
                raise InvalidInputError("Índice de página fuera de rango.")
            indices = (
                [page_index] if page_index is not None else range(min(count, self.max_pdf_pages))
            )
            for index in indices:
                page_base = replace(base, page_index=index)
                try:
                    results.append(
                        self._process_page(
                            pdf_path,
                            page_base,
                            inline_base64=inline_base64,
                        )
                    )
                except ModelUnavailableError as exc:
                    unavailable_models.append(exc)
                    results.append(replace(page_base, error=_ERROR))
                except Exception as exc:
                    self._log_failure(exc, page_base)
                    results.append(replace(page_base, error=_ERROR))
            best = _select_best_page_result(results)
            if best.status is ProcessingStatus.PROCESSING_ERROR and unavailable_models:
                raise unavailable_models[0]
            best = replace(
                best,
                pages_analyzed=len(results),
                pages_summary=self._build_pages_summary(results),
                processing_time_ms=int((time.perf_counter() - started) * 1000),
            )
            if best.status not in {
                ProcessingStatus.DOCUMENT_REJECTED,
                ProcessingStatus.PROCESSING_ERROR,
            }:
                self._save_audit_metadata(best)
        except (InvalidInputError, ModelUnavailableError):
            raise
        except Exception as exc:
            self._log_failure(exc, base)
            best = replace(
                base,
                error=_ERROR,
                processing_time_ms=int((time.perf_counter() - started) * 1000),
                pages_analyzed=len(results),
                pages_summary=self._build_pages_summary(results, fallback_base=base),
            )
        self._log_document_processed(best)
        return best

    @staticmethod
    def _build_pages_summary(
        results: Sequence[SignatureExtractionResult],
        fallback_base: SignatureExtractionResult | None = None,
    ) -> tuple[PageSummary, ...]:
        if not results and fallback_base is not None:
            return (PageSummary(fallback_base.page_index, fallback_base.status, None, 0.0),)
        return tuple(
            PageSummary(
                r.page_index,
                r.status,
                r.document_type,
                r.primary_signature.confidence if r.primary_signature else 0.0,
            )
            for r in results
        )

    def _save_audit_metadata(self, best: SignatureExtractionResult) -> None:
        try:
            self.store.save_metadata(
                AuditRunMetadata(
                    run_id=best.run_id,
                    correlation_id=best.correlation_id,
                    document_id=best.document_id,
                    pdf_sha256=best.pdf_sha256,
                    model_version=best.model_version,
                    classifier_version=best.classifier_version,
                    status=best.status,
                    document_type=best.document_type,
                    processing_time_ms=best.processing_time_ms,
                    created_at_utc=datetime.now(UTC),
                )
            )
        except ArtifactWriteError:
            # Signatures are already stored: keep the result; metadata is absent.
            logger.error(
                "metadata_write_failed",
                extra={"run_id": best.run_id, "document_id": best.document_id},
            )

    @staticmethod
    def _log_document_processed(best: SignatureExtractionResult) -> None:
        logger.info(
            "document_processed",
            extra={
                "document_id": best.document_id,
                "run_id": best.run_id,
                "status": best.status,
                "document_type": best.document_type,
                "processing_time_ms": best.processing_time_ms,
                "total_pages": best.total_pages,
                "pages_analyzed": best.pages_analyzed,
                "classifier_conf": best.document_validation.confidence
                if best.document_validation
                else 0,
                "signature_conf": best.primary_signature.confidence
                if best.primary_signature
                else 0,
                "out_of_region_count": sum(
                    r.rejection_reason is ExtractionRejectionReason.OUT_OF_FORM_REGION
                    for r in best.rejected_extractions
                ),
            },
        )

    @staticmethod
    def _log_failure(exc: Exception, base: SignatureExtractionResult) -> None:
        # Expected errors have already been translated/logged by their adapter.
        if not isinstance(exc, AppError):
            logger.exception(
                "document_processing_failed",
                extra={
                    "run_id": base.run_id,
                    "document_id": base.document_id,
                    "page_index": base.page_index,
                    "error_type": type(exc).__name__,
                },
            )

    @staticmethod
    def _log_page_processed(
        base: SignatureExtractionResult, status: ProcessingStatus, stage_ms: dict[str, int]
    ) -> None:
        logger.info(
            "page_processed",
            extra={
                "run_id": base.run_id,
                "document_id": base.document_id,
                "page_index": base.page_index,
                "status": status,
                "stage_ms": stage_ms,
            },
        )

    def _classify_page(
        self,
        image: np.ndarray,
        has_text: bool,
        page_text: str,
        *,
        is_generic: bool,
    ) -> tuple[ClassificationOutcome, SignatureDetectorPort]:
        if is_generic:
            validation = DocumentValidation(
                DocumentType.GENERIC, True, 1.0, 0, None, "generic_mode"
            )
            return ClassificationOutcome(validation, image), self.detector

        classified = self.classifier.classify(image, page_text=page_text, has_text=has_text)
        orient_detector: SignatureDetectorPort = self.detector
        if _should_attempt_form_crop_rescue(classified.validation, has_text):
            rescued = _rescue_classification_on_form_crop(image, self.detector, self.classifier)
            if rescued is not None:
                classified, cached_detections = rescued
                if classified.validation.orientation_angle == 0:
                    orient_detector = _CachedFirstDetect(self.detector, image, cached_detections)
        return classified, orient_detector

    def _evaluate_page_detections(
        self,
        image: np.ndarray,
        current: Sequence[DetectionCandidate],
        quality: QualityMetrics,
        validation: DocumentValidation,
        *,
        is_generic: bool,
    ) -> tuple[
        tuple[DetectionCandidate, ...],
        tuple[DetectionCandidate, ...],
        tuple[DetectionCandidate, ...],
    ]:
        outcome = self.decision.evaluate(
            current, quality.quality_score, restrict_to_form=not is_generic
        )
        outside = outcome.out_of_region
        if not is_generic and not order_for_export(outcome.selected):
            retry = _detect_on_acta_crop(image, current, self.detector)
            if retry is not None:
                current = retry
                outcome = self.decision.evaluate(current, quality.quality_score)
                outside = _union_detections(outside, outcome.out_of_region)
        primary = next((d for d in outcome.selected if d.class_key in SIGNATURE_CLASSES), None)
        if primary and (
            primary.bbox.height < _SUPPORT_RETRY_MAX_HEIGHT_PX
            or primary.confidence < _SUPPORT_RETRY_MAX_CONFIDENCE
        ):
            support = self.detector.detect(image, confidence=self.support_detection_confidence)
            outcome = self.decision.evaluate(
                current, quality.quality_score, support, restrict_to_form=not is_generic
            )
            outside = _union_detections(outside, outcome.out_of_region)
        outside = _without_selected_overlap(outside, outcome.selected)
        selected = _align_document_class_labels(outcome.selected, validation.document_type)
        suppressed = _align_document_class_labels(
            _union_detections(outcome.suppressed, outside), validation.document_type
        )
        return selected, suppressed, outside

    def _save_debug_image_best_effort(
        self,
        base: SignatureExtractionResult,
        image: np.ndarray,
        selected: Sequence[DetectionCandidate],
    ) -> str | None:
        try:
            return self.store.save_debug_image(
                base.document_id, base.run_id, base.page_index, image, selected
            )
        except ArtifactWriteError:
            logger.error(
                "debug_image_write_failed",
                extra={
                    "run_id": base.run_id,
                    "document_id": base.document_id,
                    "page_index": base.page_index,
                },
            )
            return None

    def _process_page(
        self,
        pdf_path: Path,
        base: SignatureExtractionResult,
        *,
        inline_base64: bool = False,
    ) -> SignatureExtractionResult:
        stage_started = time.perf_counter()
        stage_ms: dict[str, int] = {}

        def record_stage(name: str) -> None:
            nonlocal stage_started
            now = time.perf_counter()
            stage_ms[name] = int((now - stage_started) * 1000)
            stage_started = now

        native, text = self.reader.read_page(pdf_path, base.page_index)
        image = self.renderer.render_page(
            pdf_path, base.page_index, self.pdf_dpi, self.pdf_max_dimension
        )
        record_stage("pdf_read_render")

        is_generic = base.document_mode is DocumentMode.GENERIC
        classified, orient_detector = self._classify_page(
            image, native.has_text, text, is_generic=is_generic
        )
        validation = classified.validation
        record_stage("classification")

        base = replace(
            base,
            native_info=native,
            document_validation=validation,
            document_type=validation.document_type,
        )
        if not validation.is_authorized and validation.reason == _CLASSIFIER_UNAVAILABLE:
            raise ModelUnavailableError("Clasificador de documentos no disponible.")
        if not validation.is_authorized:
            self._log_page_processed(base, ProcessingStatus.DOCUMENT_REJECTED, stage_ms)
            return replace(
                base,
                status=ProcessingStatus.DOCUMENT_REJECTED,
                route="DOCUMENT_VALIDATION_REJECTED",
                error="Documento no autorizado.",
            )

        quality = evaluate_quality(classified.image_rgb, native)
        oriented = self.orientation.normalize(classified.image_rgb, orient_detector)
        record_stage("quality_orientation")

        image, current = oriented.image_rgb, oriented.detections
        validation = replace(
            validation, orientation_angle=(validation.orientation_angle + oriented.angle) % 360
        )
        selected, suppressed, outside = self._evaluate_page_detections(
            image, current, quality, validation, is_generic=is_generic
        )
        record_stage("decision_retry_support")

        extracted, rejected = self._export(image, selected, base, inline_base64=inline_base64)
        record_stage("extraction_export")

        png = (
            extracted[0].png_validation
            if extracted
            else (rejected[0].png_validation if rejected else None)
        )
        rejected.extend(
            RejectedExtraction(
                d.class_name, d.confidence, d.bbox, ExtractionRejectionReason.OUT_OF_FORM_REGION
            )
            for d in outside
        )
        debug = self._save_debug_image_best_effort(base, image, selected)
        record_stage("debug_export")

        status = _operational_status(selected, quality, bool(extracted), outside)
        self._log_page_processed(base, status, stage_ms)
        route = (
            "GENERIC_DOCUMENT_EXTRACTION" if is_generic else "PDF_NATIVE_ANALYSIS_THEN_RASTER"
        )
        return replace(
            base,
            status=status,
            document_validation=validation,
            quality=quality,
            extracted_signatures=tuple(extracted),
            rejected_extractions=tuple(rejected),
            png_validation=png,
            debug_image_url=debug,
            detections=selected,
            suppressed_detections=suppressed,
            route=route,
        )

    def _export(self, image, selected, base, *, inline_base64: bool = False):
        extracted: list[ExtractedSignature] = []
        rejected: list[RejectedExtraction] = []
        img_h, img_w = image.shape[:2]
        for index, detection in enumerate(order_for_export(selected), 1):
            crop = self.extractor.extract(
                image,
                detection,
                allow_header_strip=base.document_type is DocumentType.ACTA_MOMENTOS,
            )
            validation = validate_rgba(crop.rgba, crop.alpha)
            stored = None
            if validation.is_valid:
                try:
                    stored = self.store.save_signature(
                        base.document_id,
                        base.run_id,
                        base.page_index,
                        index,
                        detection.class_name,
                        crop,
                    )
                except ArtifactWriteError:
                    validation = replace(validation, is_valid=False, reason="png_write_failed")
            if stored is None:
                rejected.append(
                    RejectedExtraction(
                        detection.class_name,
                        detection.confidence,
                        detection.bbox,
                        ExtractionRejectionReason.PNG_VALIDATION,
                        validation,
                    )
                )
            else:
                img_b64, mask_b64 = (
                    encode_png_base64(crop.rgba, crop.alpha) if inline_base64 else (None, None)
                )
                extracted.append(
                    ExtractedSignature(
                        detection.class_name,
                        detection.confidence,
                        detection.final_score,
                        detection.decision,
                        detection.bbox,
                        stored.mask_url,
                        stored.segmented_image_url,
                        validation,
                        is_primary=not extracted,
                        bbox_normalized=detection.bbox.normalized(img_w, img_h),
                        signature_color=compute_signature_color(crop.rgba, crop.alpha),
                        image_base64=img_b64,
                        mask_base64=mask_b64,
                    )
                )
        return extracted, rejected
