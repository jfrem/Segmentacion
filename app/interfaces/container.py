"""Composition root: the only module assembling concrete infrastructure."""

import logging
import os
from collections.abc import Callable
from contextvars import Token
from dataclasses import dataclass
from functools import partial
from typing import Any

from app.application.concurrency import InferenceExecutor
from app.application.identifiers import document_id_from_filename
from app.application.live_use_case import LiveFrameUseCase
from app.application.ports import (
    ArtifactStorePort,
    DriveDownloadPort,
    ErpRepositoryPort,
    LoadableModelPort,
    SoapDocumentPort,
)
from app.application.process_document import ProcessDocumentUseCase
from app.domain.decision_policy import DecisionPolicy, DecisionPolicyConfig
from app.domain.enums import ModelState
from app.domain.errors import ModelUnavailableError
from app.domain.live_policy import LiveDetectionPolicy, LivePolicyConfig, LiveStabilityTracker
from app.infrastructure.erp.drive_client import GoogleDrivePdfClient
from app.infrastructure.erp.soap_client import SoapDocumentClient
from app.infrastructure.erp.sqlserver_repo import (
    SqlServerConfig,
    SqlServerErpRepository,
    open_connection,
)
from app.infrastructure.logging import (
    configure_logging,
    reset_correlation_id,
    set_correlation_id,
)
from app.infrastructure.ml.doc_classifier import YoloDocumentClassifier
from app.infrastructure.ml.ink_separator import UNetInkSeparator
from app.infrastructure.ml.signature_detector import YoloSignatureDetector
from app.infrastructure.pdf.pymupdf_adapter import PyMuPdfDocumentService
from app.infrastructure.storage.artifact_store import LocalArtifactStore
from app.infrastructure.vision.mask_processor import MaskProcessor
from app.infrastructure.vision.orientation import OrientationNormalizer
from app.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Container:
    process_document: ProcessDocumentUseCase
    executor: InferenceExecutor
    artifact_store: ArtifactStorePort
    models: tuple[LoadableModelPort, ...]
    drive: DriveDownloadPort
    soap: SoapDocumentPort
    open_connection: Callable[[], Any]
    repository_factory: Callable[[Any], ErpRepositoryPort]
    live_factory: Callable[[], LiveFrameUseCase]
    document_id_for: Callable[[str], str] = document_id_from_filename
    configure_logging: Callable[[str], None] = configure_logging
    set_correlation_id: Callable[[str], Token] = set_correlation_id
    reset_correlation_id: Callable[[Token], None] = reset_correlation_id

    def _keys(self) -> list[str]:
        """Unique per model: two weights named ``best.pt`` must not collapse into one key."""
        seen: dict[str, int] = {}
        keys = []
        for model in self.models:
            name = str(model.model_version)
            seen[name] = seen.get(name, 0) + 1
            keys.append(name if seen[name] == 1 else f"{name}#{seen[name]}")
        return keys

    def model_states(self) -> dict[str, str]:
        """Current state of every model without loading anything."""
        return {
            key: model.state().value for key, model in zip(self._keys(), self.models, strict=True)
        }

    def warm_up(self) -> dict[str, str]:
        states = {}
        for key, model in zip(self._keys(), self.models, strict=True):
            try:
                model.warm_up()
                states[key] = model.state().value
            except ModelUnavailableError:
                state = model.state()
                states[key] = ModelState.ERROR.value if state is ModelState.LOADED else state.value
        return states


def build_container(settings: Settings) -> Container:
    secret = settings.id_hash_secret.get_secret_value()
    id_key = secret.encode("utf-8") if secret else os.urandom(32)
    if not secret:
        logger.warning("id_hash_secret_not_set")  # ids doc-<hash> change per restart and worker
    pdf = PyMuPdfDocumentService()
    classifier = YoloDocumentClassifier(
        settings.doc_classifier_model_path,
        min_confidence=settings.doc_classifier_min_confidence,
        rotation_rescue_confidence=settings.doc_classifier_rotation_rescue_confidence,
        image_size=settings.doc_classifier_image_size,
    )
    detector = YoloSignatureDetector(
        settings.signature_model_path, confidence=settings.detection_confidence
    )
    ink = UNetInkSeparator(settings.ink_separator_model_path)
    store = LocalArtifactStore(
        settings.output_dir,
        ttl_seconds=settings.predictions_ttl_seconds,
        export_debug_image=settings.export_debug_image,
    )
    decision = DecisionPolicy(
        DecisionPolicyConfig(
            confidence_threshold=settings.detection_confidence,
            decision_score_threshold=settings.decision_score_threshold,
            duplicate_iou_threshold=settings.duplicate_iou_threshold,
            duplicate_containment_threshold=settings.duplicate_containment_threshold,
            form_min_confidence=settings.form_min_confidence,
            form_min_containment=settings.form_min_containment,
            form_margin_ratio=settings.form_margin_ratio,
            form_lower_band=settings.form_lower_band,
        )
    )
    process = ProcessDocumentUseCase(
        pdf,
        pdf,
        classifier,
        detector,
        OrientationNormalizer(),
        MaskProcessor(ink, max_export_dimension=settings.signature_max_export_dimension),
        store,
        decision,
        max_pdf_pages=settings.max_pdf_pages,
        pdf_dpi=settings.pdf_dpi,
        pdf_max_dimension=settings.pdf_max_dimension,
        support_detection_confidence=settings.support_detection_confidence,
    )
    sql_config = SqlServerConfig(
        server=settings.db_server,
        database=settings.db_database,
        user=settings.db_user,
        password=settings.db_password.get_secret_value(),
        port=settings.db_port,
        driver=settings.db_driver,
        encrypt=settings.db_encrypt,
        trust_server_certificate=settings.db_trust_server_certificate,
        timeout=settings.db_timeout,
    )

    def live_factory() -> LiveFrameUseCase:
        return LiveFrameUseCase(
            detector,
            LiveDetectionPolicy(
                tracker=LiveStabilityTracker(
                    settings.live_stability_window,
                    settings.live_stability_required,
                    settings.live_stability_iou_threshold,
                ),
                config=LivePolicyConfig(
                    settings.live_acta_confidence,
                    settings.live_firma_confidence,
                    settings.live_min_quality_score,
                ),
            ),
            confidence=settings.webcam_detection_confidence,
        )

    return Container(
        process_document=process,
        executor=InferenceExecutor(settings.max_concurrent_inferences),
        artifact_store=store,
        models=(classifier, detector, ink),
        drive=GoogleDrivePdfClient(),
        soap=SoapDocumentClient(settings.erp_soap_url),
        open_connection=partial(open_connection, sql_config),
        repository_factory=SqlServerErpRepository,
        live_factory=live_factory,
        document_id_for=partial(document_id_from_filename, key=id_key),
    )
