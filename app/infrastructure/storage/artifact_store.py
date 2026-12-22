"""Almacen local de artefactos bajo `<output_dir>/<document_id>/<run_id>/`."""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.domain.errors import ArtifactWriteError, RecordNotFoundError
from app.domain.models import AuditRunMetadata, DetectionCandidate, InkCrop, StoredSignature

logger = logging.getLogger(__name__)

_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_SERVED_SUFFIXES = frozenset({".png", ".jpg"})
_WRITE_ERROR = "No se pudo guardar el artefacto"


def _is_safe_segment(value: str) -> bool:
    return bool(_SEGMENT_PATTERN.match(value)) and set(value) != {"."} and ".." not in value


def _check_segment(value: str, label: str) -> str:
    if not isinstance(value, str) or not _is_safe_segment(value):
        raise ValueError(f"{label} invalido")
    return value


def _safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_METADATA_NAME = "metadata.json"


def _reject_unsafe_output_dir(output_dir: Path) -> None:
    """Rechaza la raiz del proyecto, sus ancestros y la raiz del disco.

    Con esos valores la limpieza TTL podria alcanzar codigo, modelos o configuracion.
    """
    resolved = output_dir.resolve()
    if resolved == resolved.parent or _PROJECT_ROOT.is_relative_to(resolved):
        raise ValueError("output_dir no puede ser la raiz del proyecto ni uno de sus ancestros")


def _generated_name_pattern(document_id: str) -> re.Pattern[str]:
    """Nombres que genera el store dentro de `<document_id>/<run_id>/`."""
    doc = re.escape(document_id)
    return re.compile(
        rf"^(?:{re.escape(_METADATA_NAME)}"
        rf"|{doc}_page_\d+_\d+_[a-z0-9_.-]+_(?:mask|segmented)\.png"
        rf"|{doc}_page_\d+_detection\.jpg)$"
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


class LocalArtifactStore:
    """Implementa `ArtifactStorePort` sobre el sistema de archivos local."""

    def __init__(
        self,
        output_dir: Path | str,
        *,
        url_prefix: str = "/api/v1/artifacts",
        ttl_seconds: int = 3600,
        export_debug_image: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        _reject_unsafe_output_dir(self.output_dir)
        self.url_prefix = url_prefix.rstrip("/")
        self.ttl_seconds = ttl_seconds
        self.export_debug_image = export_debug_image
        self._lock = threading.Lock()

    # -- rutas -----------------------------------------------------------------------------

    def _run_dir(self, document_id: str, run_id: str) -> Path:
        _check_segment(document_id, "document_id")
        _check_segment(run_id, "run_id")
        return self.output_dir / document_id / run_id

    def _url(self, document_id: str, run_id: str, filename: str) -> str:
        return f"{self.url_prefix}/{document_id}/{run_id}/{filename}"

    # -- escritura -------------------------------------------------------------------------

    def save_signature(
        self,
        document_id: str,
        run_id: str,
        page_index: int,
        detection_index: int,
        class_name: str,
        crop: InkCrop,
    ) -> StoredSignature:
        run_dir = self._run_dir(document_id, run_id)
        class_part = _safe_name(class_name).lower() or "object"
        prefix = f"{document_id}_page_{page_index + 1}_{detection_index}_{class_part}"
        mask_name = f"{prefix}_mask.png"
        segmented_name = f"{prefix}_segmented.png"
        mask_path = run_dir / mask_name
        segmented_path = run_dir / segmented_name

        with self._lock:
            try:
                ok_mask, mask_buf = cv2.imencode(".png", crop.alpha)
                ok_seg, seg_buf = cv2.imencode(".png", cv2.cvtColor(crop.rgba, cv2.COLOR_RGBA2BGRA))
                if not (ok_mask and ok_seg):
                    raise ArtifactWriteError(_WRITE_ERROR)

                run_dir.mkdir(parents=True, exist_ok=True)
                mask_path.write_bytes(mask_buf.tobytes())
                segmented_path.write_bytes(seg_buf.tobytes())

                if not self._verify_rgba_file(segmented_path, crop.rgba.shape[:2]):
                    raise ArtifactWriteError(_WRITE_ERROR)
            except (OSError, cv2.error, ArtifactWriteError) as exc:
                for path in (mask_path, segmented_path):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        logger.warning("artifact_cleanup_failed")
                logger.warning(
                    "artifact_write_failed", extra={"error_type": type(exc).__name__}
                )
                if isinstance(exc, ArtifactWriteError):
                    raise
                raise ArtifactWriteError(_WRITE_ERROR) from exc

        return StoredSignature(
            mask_url=self._url(document_id, run_id, mask_name),
            segmented_image_url=self._url(document_id, run_id, segmented_name),
        )

    @staticmethod
    def _verify_rgba_file(path: Path, expected_shape: tuple[int, int]) -> bool:
        """Relee el PNG del disco y comprueba 4 canales y dimensiones."""
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        loaded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if loaded is None or loaded.ndim != 3 or loaded.shape[2] != 4:
            return False
        return tuple(loaded.shape[:2]) == tuple(expected_shape)

    def save_debug_image(
        self,
        document_id: str,
        run_id: str,
        page_index: int,
        image_rgb: np.ndarray,
        detections: Sequence[DetectionCandidate],
    ) -> str | None:
        if not self.export_debug_image:
            return None
        run_dir = self._run_dir(document_id, run_id)
        filename = f"{document_id}_page_{page_index + 1}_detection.jpg"

        debug = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
        img_h, img_w = debug.shape[:2]
        for det in detections:
            bx, by, bw, bh = det.bbox
            x = max(0, bx)
            y = max(0, by)
            w = max(0, min(img_w, bx + max(0, bw)) - x)
            h = max(0, min(img_h, by + max(0, bh)) - y)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 180, 0), 4)
            cv2.putText(
                debug,
                label,
                (x, max(30, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 120, 0),
                3,
                cv2.LINE_AA,
            )

        with self._lock:
            try:
                ok, buf = cv2.imencode(".jpg", debug)
                if not ok:
                    raise ArtifactWriteError(_WRITE_ERROR)
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / filename).write_bytes(buf.tobytes())
            except (OSError, cv2.error) as exc:
                logger.warning(
                    "artifact_write_failed", extra={"error_type": type(exc).__name__}
                )
                raise ArtifactWriteError(_WRITE_ERROR) from exc
        return self._url(document_id, run_id, filename)

    def save_metadata(self, metadata: AuditRunMetadata) -> None:
        run_dir = self._run_dir(metadata.document_id, metadata.run_id)
        payload = json.dumps(
            dataclasses.asdict(metadata), ensure_ascii=False, indent=2, default=_json_default
        )
        with self._lock:
            try:
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / _METADATA_NAME).write_text(payload, encoding="utf-8")
            except OSError as exc:
                logger.warning(
                    "artifact_write_failed", extra={"error_type": type(exc).__name__}
                )
                raise ArtifactWriteError(_WRITE_ERROR) from exc

    # -- lectura ---------------------------------------------------------------------------

    def resolve(self, document_id: str, run_id: str, filename: str) -> Path:
        """Ruta de un artefacto servible. Lanza RecordNotFoundError si no existe o es insegura."""
        not_found = RecordNotFoundError("Artefacto no encontrado")
        for segment in (document_id, run_id, filename):
            if not isinstance(segment, str) or not _is_safe_segment(segment):
                raise not_found
        if Path(filename).suffix.lower() not in _SERVED_SUFFIXES:
            raise not_found

        root = self.output_dir.resolve()
        candidate = (self.output_dir / document_id / run_id / filename).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise not_found
        if self.ttl_seconds > 0:
            try:
                expired = candidate.stat().st_mtime < time.time() - float(self.ttl_seconds)
            except OSError:
                raise not_found from None
            if expired:  # vencido: no se sirve aunque la limpieza aun no lo haya borrado
                raise not_found
        return candidate

    # -- limpieza --------------------------------------------------------------------------

    def cleanup_expired(self, now: float | None = None) -> int:
        """Borra archivos mas viejos que el TTL y poda carpetas vacias."""
        if self.ttl_seconds <= 0:
            return 0
        root = self.output_dir
        cutoff = (time.time() if now is None else float(now)) - float(self.ttl_seconds)
        removed_files = 0

        def _warn(exc: OSError) -> None:
            logger.warning("artifact_cleanup_failed", extra={"error_type": type(exc).__name__})

        def _subdirs(parent: Path) -> list[Path]:
            try:
                return [
                    child
                    for child in parent.iterdir()
                    if child.is_dir()
                    and not child.is_symlink()
                    and _is_safe_segment(child.name)
                ]
            except OSError as exc:
                _warn(exc)
                return []

        def _prune_if_empty(directory: Path) -> None:
            try:
                if not any(directory.iterdir()):
                    directory.rmdir()
            except OSError as exc:
                _warn(exc)

        with self._lock:
            if not root.is_dir():
                return 0
            # Solo `<document_id>/<run_id>/<archivo del store>`: nada mas se toca.
            for doc_dir in _subdirs(root):
                for run_dir in _subdirs(doc_dir):
                    generated = _generated_name_pattern(doc_dir.name)
                    try:
                        entries = list(run_dir.iterdir())
                    except OSError as exc:
                        _warn(exc)
                        continue
                    for file_path in entries:
                        if file_path.is_symlink() or not generated.match(file_path.name):
                            continue
                        try:
                            if file_path.is_file() and file_path.stat().st_mtime < cutoff:
                                file_path.unlink()
                                removed_files += 1
                        except OSError as exc:
                            _warn(exc)
                    _prune_if_empty(run_dir)
                _prune_if_empty(doc_dir)

        return removed_files
