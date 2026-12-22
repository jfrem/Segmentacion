import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.domain.enums import ProcessingStatus
from app.domain.errors import ArtifactWriteError, RecordNotFoundError
from app.domain.models import AuditRunMetadata, BoundingBox, DetectionCandidate, InkCrop
from app.infrastructure.storage.artifact_store import LocalArtifactStore
from app.infrastructure.vision.mask_processor import MaskProcessor


def _crop(height: int = 80, width: int = 200) -> InkCrop:
    alpha = np.zeros((height, width), dtype=np.uint8)
    cv2.putText(alpha, "Firma OK", (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
    rgba = np.full((height, width, 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = alpha
    return InkCrop(rgba=rgba, alpha=alpha)


def _save(store: LocalArtifactStore, run_id: str = "abcd1234", document_id: str = "D14261007021"):
    return store.save_signature(document_id, run_id, 0, 1, "Firma", _crop())


def test_layout_and_urls(tmp_path: Path):
    store = LocalArtifactStore(tmp_path / "out")
    stored = _save(store)

    base = "/api/v1/artifacts/D14261007021/abcd1234"
    assert stored.mask_url == f"{base}/D14261007021_page_1_1_firma_mask.png"
    assert stored.segmented_image_url == f"{base}/D14261007021_page_1_1_firma_segmented.png"

    run_dir = tmp_path / "out" / "D14261007021" / "abcd1234"
    assert (run_dir / "D14261007021_page_1_1_firma_mask.png").is_file()
    segmented = cv2.imread(
        str(run_dir / "D14261007021_page_1_1_firma_segmented.png"), cv2.IMREAD_UNCHANGED
    )
    assert segmented.shape == (80, 200, 4)


def test_directory_is_created_only_on_save(tmp_path: Path):
    out = tmp_path / "out"
    store = LocalArtifactStore(out)
    assert not out.exists()
    assert store.save_debug_image("D1", "run00001", 0, np.zeros((10, 10, 3), np.uint8), []) is None
    assert not out.exists()
    _save(store)
    assert out.exists()


def test_runs_are_isolated(tmp_path: Path):
    store = LocalArtifactStore(tmp_path)
    first = _save(store, run_id="run00001")
    second = _save(store, run_id="run00002")

    assert first.mask_url != second.mask_url
    assert (tmp_path / "D14261007021" / "run00001").is_dir()
    assert (tmp_path / "D14261007021" / "run00002").is_dir()
    assert store.resolve("D14261007021", "run00001", Path(first.mask_url).name).is_file()
    # El nombre de archivo es determinista (spec 9.3): es el mismo en ambos runs, y cada run
    # resuelve su propia copia. Lo que no debe pasar es resolver un archivo en un run que no
    # lo tiene.
    name = Path(first.mask_url).name
    assert store.resolve("D14261007021", "run00001", name) != store.resolve(
        "D14261007021", "run00002", name
    )
    (tmp_path / "D14261007021" / "run00002" / name).unlink()
    with pytest.raises(RecordNotFoundError):
        store.resolve("D14261007021", "run00002", name)
    with pytest.raises(RecordNotFoundError):
        store.resolve("D14261007021", "run00003", name)


def test_debug_image_disabled_by_default_and_written_when_enabled(tmp_path: Path):
    image = np.full((120, 200, 3), 255, dtype=np.uint8)
    detections = [DetectionCandidate("Firma", 0.9, BoundingBox(10, 10, 100, 50))]

    off = LocalArtifactStore(tmp_path / "off")
    assert off.save_debug_image("D1", "run00001", 0, image, detections) is None
    assert not (tmp_path / "off").exists()

    on = LocalArtifactStore(tmp_path / "on", export_debug_image=True)
    url = on.save_debug_image("D1", "run00001", 1, image, detections)
    assert url == "/api/v1/artifacts/D1/run00001/D1_page_2_detection.jpg"
    assert (tmp_path / "on" / "D1" / "run00001" / "D1_page_2_detection.jpg").is_file()


def test_metadata_is_written_but_never_served(tmp_path: Path):
    store = LocalArtifactStore(tmp_path)
    metadata = AuditRunMetadata(
        run_id="run00001",
        correlation_id="req-12345678",
        document_id="D1",
        pdf_sha256="0" * 64,
        model_version="signature_v3_seg",
        classifier_version="doc_classifier_v1",
        status=ProcessingStatus.NO_SIGNATURE,
        document_type=None,
        processing_time_ms=12,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    store.save_metadata(metadata)

    path = tmp_path / "D1" / "run00001" / "metadata.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["status"] == "NO_SIGNATURE"
    assert data["created_at_utc"].startswith("2026-01-01")
    with pytest.raises(RecordNotFoundError):
        store.resolve("D1", "run00001", "metadata.json")


@pytest.mark.parametrize(
    ("document_id", "run_id", "filename"),
    [
        ("..", "run00001", "a.png"),
        ("D1", "..", "a.png"),
        ("D1", "run00001", "../a.png"),
        ("D1", "run00001", "..\\a.png"),
        ("D1/x", "run00001", "a.png"),
        ("D1", "run00001", "a.txt"),
        ("D1", "run00001", "a.png "),
        ("", "run00001", "a.png"),
        ("D1", "run00001", "missing.png"),
    ],
)
def test_resolve_rejects_unsafe_or_missing_paths(tmp_path: Path, document_id, run_id, filename):
    store = LocalArtifactStore(tmp_path)
    _save(store, run_id="run00001", document_id="D1")
    (tmp_path / "secret.png").write_bytes(b"x")

    with pytest.raises(RecordNotFoundError):
        store.resolve(document_id, run_id, filename)


def test_invalid_ids_raise_value_error(tmp_path: Path):
    store = LocalArtifactStore(tmp_path)
    with pytest.raises(ValueError):
        store.save_signature("../etc", "run00001", 0, 1, "Firma", _crop())
    with pytest.raises(ValueError):
        store.save_signature("D1", "a/b", 0, 1, "Firma", _crop())


def test_write_failure_leaves_no_files_and_raises(tmp_path: Path, monkeypatch):
    store = LocalArtifactStore(tmp_path)
    run_dir = tmp_path / "D14261007021" / "abcd1234"
    original = Path.write_bytes
    calls = {"n": 0}

    def flaky_write(self: Path, data: bytes) -> int:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disco lleno")
        return original(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky_write)
    with pytest.raises(ArtifactWriteError):
        _save(store)

    assert not list(run_dir.glob("*"))


def test_dimension_mismatch_on_disk_is_rejected_without_leftovers(tmp_path: Path, monkeypatch):
    store = LocalArtifactStore(tmp_path)
    monkeypatch.setattr(
        LocalArtifactStore, "_verify_rgba_file", staticmethod(lambda path, shape: False)
    )
    with pytest.raises(ArtifactWriteError):
        _save(store)
    assert not list((tmp_path / "D14261007021" / "abcd1234").glob("*"))


def test_extract_blank_crop_creates_no_folder(tmp_path: Path):
    out = tmp_path / "exports"
    store = LocalArtifactStore(out)
    blank_page = np.full((240, 480, 3), 255, dtype=np.uint8)
    det = DetectionCandidate("Firma", 0.9, BoundingBox(40, 40, 260, 100))

    crop = MaskProcessor().extract(blank_page, det, allow_header_strip=True)

    assert int(np.count_nonzero(crop.alpha > 25)) == 0
    assert not out.exists()
    assert store.cleanup_expired() == 0


def _age(path: Path, now: float, seconds: float) -> None:
    os.utime(path, (now - seconds, now - seconds))


def test_cleanup_expired_removes_stale_and_keeps_fresh(tmp_path: Path):
    store = LocalArtifactStore(tmp_path, ttl_seconds=3600)
    _save(store, run_id="oldrun01", document_id="D1")
    _save(store, run_id="newrun01", document_id="D1")
    old_dir = tmp_path / "D1" / "oldrun01"
    new_dir = tmp_path / "D1" / "newrun01"

    now = 1_700_000_000.0
    for file_path in old_dir.iterdir():
        _age(file_path, now, 7200)
    for file_path in new_dir.iterdir():
        _age(file_path, now, 120)

    removed = store.cleanup_expired(now=now)

    assert removed == 2
    assert not old_dir.exists()
    assert len(list(new_dir.iterdir())) == 2
    assert (tmp_path / "D1").exists()


def test_cleanup_prunes_empty_document_dir(tmp_path: Path):
    store = LocalArtifactStore(tmp_path, ttl_seconds=3600)
    _save(store, run_id="oldrun01", document_id="D1")
    now = 1_700_000_000.0
    for file_path in (tmp_path / "D1" / "oldrun01").iterdir():
        _age(file_path, now, 7200)

    assert store.cleanup_expired(now=now) == 2
    assert not (tmp_path / "D1").exists()
    assert tmp_path.exists()


def test_cleanup_ignores_files_outside_store_layout(tmp_path: Path):
    """M-2: solo `<doc>/<run>/<nombre del store>`; el resto no se toca aunque sea viejo."""
    store = LocalArtifactStore(tmp_path, ttl_seconds=3600)
    _save(store, run_id="oldrun01", document_id="D1")
    now = 1_700_000_000.0

    foreign = {
        tmp_path / "report.json": b"{}",  # profundidad 0
        tmp_path / "D1" / "notes.txt": b"x",  # profundidad 1
        tmp_path / "D1" / "oldrun01" / "keep.txt": b"x",  # nombre ajeno al store
        tmp_path / "D1" / "oldrun01" / "other_page_1_detection.jpg": b"x",  # otro documento
        tmp_path / "D1" / "oldrun01" / "sub" / "D1_page_1_detection.jpg": b"x",  # profundidad 3
        tmp_path / "other" / "deep" / "er" / "a.png": b"x",
        tmp_path / "x.env": b"SECRET=1",
    }
    for path, data in foreign.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        _age(path, now, 99999)
    for file_path in (tmp_path / "D1" / "oldrun01").glob("D1_*"):
        _age(file_path, now, 7200)

    assert store.cleanup_expired(now=now) == 2
    for path in foreign:
        assert path.exists(), path


def test_cleanup_removes_expired_metadata_and_debug_image(tmp_path: Path):
    store = LocalArtifactStore(tmp_path, ttl_seconds=3600, export_debug_image=True)
    run_dir = tmp_path / "D1" / "run00001"
    store.save_debug_image("D1", "run00001", 0, np.zeros((10, 10, 3), np.uint8), [])
    (run_dir / "metadata.json").write_text("{}", encoding="utf-8")
    now = 1_700_000_000.0
    for file_path in run_dir.iterdir():
        _age(file_path, now, 7200)

    assert store.cleanup_expired(now=now) == 2
    assert not (tmp_path / "D1").exists()


def test_store_rejects_project_root_and_ancestors():
    project_root = Path(__file__).resolve().parents[2]
    for unsafe in (project_root, project_root.parent, Path(project_root.anchor), Path(".")):
        with pytest.raises(ValueError):
            LocalArtifactStore(unsafe)
    # Una subcarpeta del proyecto (la configuracion por defecto) es valida.
    LocalArtifactStore(project_root / "predictions")


def test_resolve_hides_expired_files_even_before_cleanup(tmp_path: Path):
    store = LocalArtifactStore(tmp_path, ttl_seconds=3600)
    stored = _save(store, run_id="run00001", document_id="D1")
    name = Path(stored.mask_url).name
    assert store.resolve("D1", "run00001", name).is_file()

    old = time.time() - 7200
    os.utime(tmp_path / "D1" / "run00001" / name, (old, old))
    with pytest.raises(RecordNotFoundError):
        store.resolve("D1", "run00001", name)
    # El archivo sigue en disco: solo `cleanup_expired` lo borra.
    assert (tmp_path / "D1" / "run00001" / name).exists()


def test_resolve_ignores_age_when_ttl_disabled(tmp_path: Path):
    store = LocalArtifactStore(tmp_path, ttl_seconds=0)
    stored = _save(store, run_id="run00001", document_id="D1")
    name = Path(stored.mask_url).name
    old = time.time() - 10**7
    os.utime(tmp_path / "D1" / "run00001" / name, (old, old))
    assert store.resolve("D1", "run00001", name).is_file()


def test_cleanup_expired_noop_when_disabled(tmp_path: Path):
    target = tmp_path / "keep.png"
    target.write_bytes(b"keep")
    assert LocalArtifactStore(tmp_path, ttl_seconds=0).cleanup_expired() == 0
    assert target.exists()
