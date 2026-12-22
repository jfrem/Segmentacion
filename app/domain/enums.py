"""Enumeraciones cerradas y vocabulario de clases del dominio. CONTRATO CONGELADO."""

from enum import StrEnum


class DocumentType(StrEnum):
    ACTA_ENTREGA = "ACTA_ENTREGA"
    ACTA_MOMENTOS = "ACTA_MOMENTOS"
    GENERIC = "GENERIC"
    UNKNOWN = "UNKNOWN"

    @property
    def is_authorized_type(self) -> bool:
        return self is not DocumentType.UNKNOWN


class DocumentMode(StrEnum):
    STRICT_ACTA = "strict_acta"
    GENERIC = "generic"


class ErrorCode(StrEnum):
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_FILE_TYPE = "INVALID_FILE_TYPE"
    INVALID_DOCUMENT = "INVALID_DOCUMENT"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    UNAUTHORIZED = "UNAUTHORIZED"
    NOT_FOUND = "NOT_FOUND"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    INTEGRATION_ERROR = "INTEGRATION_ERROR"
    INTEGRATION_CONFIG_ERROR = "INTEGRATION_CONFIG_ERROR"
    PROCESSING_ERROR = "PROCESSING_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ProcessingStatus(StrEnum):
    SIGNATURE_FOUND = "SIGNATURE_FOUND"
    NO_SIGNATURE = "NO_SIGNATURE"
    DOCUMENT_REJECTED = "DOCUMENT_REJECTED"
    EXTRACTION_REJECTED = "EXTRACTION_REJECTED"
    LOW_QUALITY_DOCUMENT = "LOW_QUALITY_DOCUMENT"
    UNCERTAIN = "UNCERTAIN"
    PROCESSING_ERROR = "PROCESSING_ERROR"
    UNSUPPORTED_DOCUMENT = "UNSUPPORTED_DOCUMENT"


class ExtractionRejectionReason(StrEnum):
    PNG_VALIDATION = "png_validation"
    OUT_OF_FORM_REGION = "out_of_form_region"


class DocumentSourceKind(StrEnum):
    DIGITAL_PDF = "digital_pdf"
    SCANNED_OR_CAMERA = "scanned_or_camera"


class DetectionDecision(StrEnum):
    RAW = "RAW"
    ACCEPTED = "ACCEPTED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    SUPPRESSED_DUPLICATE = "SUPPRESSED_DUPLICATE"
    SUPPRESSED_OUT_OF_FORM_REGION = "SUPPRESSED_OUT_OF_FORM_REGION"
    CANDIDATE = "CANDIDATE"
    SUPPRESSED_CONTEXT = "SUPPRESSED_CONTEXT"
    PENDING_STABILITY = "PENDING_STABILITY"


class LiveStatus(StrEnum):
    SIGNATURE_FOUND = "SIGNATURE_FOUND"
    DOCUMENT_FOUND = "DOCUMENT_FOUND"
    UNSTABLE = "UNSTABLE"
    LOW_QUALITY_FRAME = "LOW_QUALITY_FRAME"
    NO_DOCUMENT = "NO_DOCUMENT"


class ModelState(StrEnum):
    LOADED = "loaded"
    NOT_LOADED = "not_loaded"
    MISSING = "missing"
    ERROR = "error"


# Claves normalizadas (strip + lower) de las clases del modelo de segmentacion.
FORM_CLASSES = frozenset({"acta_entrega", "acta_momentos"})
SIGNATURE_CLASSES = frozenset({"firma", "signature"})
STAMP_CLASSES = frozenset({"sello", "stamp"})
SIGNATURE_AND_STAMP_CLASSES = SIGNATURE_CLASSES | STAMP_CLASSES
HANDWRITTEN_CLASSES = frozenset({"datos_manuscritos", "manuscrito", "handwritten"})

SUPPORTED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff"})
SUPPORTED_DOCUMENT_SUFFIXES = frozenset({".pdf"}) | SUPPORTED_IMAGE_SUFFIXES
