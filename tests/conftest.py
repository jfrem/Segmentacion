"""Synthetic PDFs and replaceable ports; no environment, network or real ERP."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.application.concurrency import InferenceExecutor
from app.application.live_use_case import LiveFrameUseCase
from app.application.process_document import ProcessDocumentUseCase
from app.domain.enums import DocumentType, ModelState
from app.domain.errors import InvalidInputError, RecordNotFoundError
from app.domain.live_policy import LiveDetectionPolicy
from app.domain.models import (
    BoundingBox,
    ClassificationOutcome,
    DetectionCandidate,
    DocumentValidation,
    InkCrop,
    NativePageInfo,
    OrientationOutcome,
    StoredSignature,
)
from app.interfaces.api.app_factory import create_app
from app.interfaces.container import Container
from app.settings import Settings


@pytest.fixture
def make_pdf(tmp_path):
    def make(texts=("ACTA DE ENTREGA",), filename="synthetic.pdf"):
        path = tmp_path / filename
        with pymupdf.open() as document:
            for text in texts:
                document.new_page().insert_text((72, 72), text)
            document.save(path)
        return path

    return make


@pytest.fixture
def detection():
    def make(name="Firma", confidence=0.88, bbox=(120, 300, 280, 100), polygon=None):
        return DetectionCandidate(name, confidence, BoundingBox(*bbox), polygon=polygon)

    return make


@pytest.fixture
def valid_crop():
    alpha = np.zeros((80, 240), dtype=np.uint8)
    cv2.putText(alpha, "Test", (20, 52), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.2, 255, 2)
    rgba = np.zeros((80, 240, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    return InkCrop(rgba, alpha)


@pytest.fixture
def pipeline_factory(valid_crop):
    def make(**overrides):
        reader = Mock()

        def count(path):
            with pymupdf.open(path) as document:
                return len(document)

        def read(path, index):
            with pymupdf.open(path) as document:
                text = document[index].get_text()
                return NativePageInfo(len(document), 0, 1, bool(text)), text

        reader.page_count.side_effect = count
        reader.read_page.side_effect = read
        image = np.full((600, 500, 3), 255, np.uint8)
        cv2.putText(image, "SYNTHETIC", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        renderer = Mock()
        renderer.render_page.return_value = image
        classifier = Mock(model_version="fake_classifier")
        classifier.classify.side_effect = lambda image, **kw: ClassificationOutcome(
            DocumentValidation(
                DocumentType.ACTA_ENTREGA, True, 0.98, 0, None, "authorized_document"
            ),
            image,
        )
        detector = Mock(model_version="fake_detector")
        detector.detect.return_value = []
        orientation = Mock()
        orientation.normalize.side_effect = lambda image, detector: OrientationOutcome(
            image, tuple(detector.detect(image)), 0
        )
        extractor = Mock()
        extractor.extract.return_value = valid_crop
        store = Mock()
        store.save_signature.side_effect = lambda doc, run, page, index, cls, crop: StoredSignature(
            f"/api/v1/artifacts/{doc}/{run}/{page}_{index}_mask.png",
            f"/api/v1/artifacts/{doc}/{run}/{page}_{index}_segmented.png",
        )
        store.save_debug_image.return_value = None
        store.cleanup_expired.return_value = 0
        store.resolve.side_effect = RecordNotFoundError("Artefacto no encontrado")
        ports = dict(
            reader=reader,
            renderer=renderer,
            classifier=classifier,
            detector=detector,
            orientation=orientation,
            extractor=extractor,
            store=store,
        )
        ports.update(overrides)
        return SimpleNamespace(**ports, use_case=ProcessDocumentUseCase(**ports))

    return make


@pytest.fixture
def app_builder(pipeline_factory):
    clients = []
    containers = []

    def make(*, pipeline=None, settings_changes=None, container_changes=None):
        pipeline = pipeline or pipeline_factory()
        settings = Settings(
            _env_file=None,
            **{
                "warmup_models": False,
                "auth_enabled": False,
                "api_keys": [],
                "db_server": "",
                "db_database": "",
                "db_user": "",
                "db_password": "",
                **(settings_changes or {}),
            },
        )
        models = tuple(Mock(model_version=name) for name in ("classifier", "detector", "ink"))
        for model in models:
            model.state.return_value = ModelState.LOADED
        drive = Mock()

        def download(file_id, max_size):
            if len(file_id) < 10:
                raise InvalidInputError("Identificador de Drive no válido.")
            return b"%PDF-1.4 sample"

        drive.download_pdf.side_effect = download
        soap = Mock()
        soap.fetch_document_url.return_value = "https://example.test/document.pdf"
        repository = Mock()
        repository.get_adjuntos.return_value = []
        repository.get_facturas.return_value = []
        repository.update_firma.return_value = 1
        connection = Mock()
        container = Container(
            process_document=pipeline.use_case,
            executor=InferenceExecutor(2),
            artifact_store=pipeline.store,
            models=models,
            drive=drive,
            soap=soap,
            open_connection=Mock(return_value=connection),
            repository_factory=Mock(return_value=repository),
            live_factory=lambda: LiveFrameUseCase(pipeline.detector, LiveDetectionPolicy()),
        )
        if container_changes:
            container = replace(container, **container_changes)
        app = create_app(settings, container)
        client = TestClient(app)
        clients.append(client)
        containers.append(container)
        return SimpleNamespace(
            client=client,
            app=app,
            pipeline=pipeline,
            container=container,
            repository=repository,
            connection=connection,
            settings=settings,
        )

    yield make
    for client in clients:
        client.close()
    for container in containers:
        container.executor.shutdown()


@pytest.fixture
def web(app_builder):
    return app_builder()
