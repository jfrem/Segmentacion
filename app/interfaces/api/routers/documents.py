"""Local document analysis (PDF/images), bounded uploads and Drive downloads."""

import asyncio
import logging
import tempfile
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import Response

from app.domain.enums import (
    SUPPORTED_DOCUMENT_SUFFIXES,
    DocumentMode,
    ErrorCode,
    ProcessingStatus,
)
from app.domain.png_policy import is_decodable_image
from app.interfaces.api.deps import ContainerDep, SettingsDep
from app.interfaces.api.schemas import AnalysisRequest, AnalysisResponse, serialize_result
from app.interfaces.container import Container
from app.settings import PROJECT_ROOT, Settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])

_UNSUPPORTED_UPLOAD_MSG = "Solo se aceptan archivos PDF, PNG, JPEG o TIFF."
_IMAGE_MAGIC: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
}


def _upload_error_item(filename: str, error: str, code: ErrorCode) -> dict[str, str]:
    return {
        "filename": filename,
        "status": "ERROR",
        "message_code": code.value,
        "error": error,
    }


def _validate_document_bytes(filename: str, content: bytes) -> tuple[str | None, ErrorCode | None]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
        return _UNSUPPORTED_UPLOAD_MSG, ErrorCode.INVALID_FILE_TYPE
    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            return (
                "El contenido no corresponde a un documento PDF válido.",
                ErrorCode.INVALID_DOCUMENT,
            )
        return None, None
    signatures = _IMAGE_MAGIC.get(suffix, ())
    if not any(content.startswith(sig) for sig in signatures) or not is_decodable_image(
        suffix, content
    ):
        return (
            "El contenido no corresponde a una imagen válida.",
            ErrorCode.INVALID_DOCUMENT,
        )
    return None, None


def _resolve_safe_input_path(user_path: str, settings: Settings) -> Path:
    if not user_path.strip():
        raise HTTPException(400, "Ruta de archivo no proporcionada.")
    # resolve() on a UNC path opens an outbound SMB connection with the process credentials.
    if user_path.strip().startswith(("\\\\", "//")):
        raise HTTPException(400, "Ruta de archivo no válida.")
    try:
        resolved = (PROJECT_ROOT / user_path).resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(400, "Ruta de archivo no válida.") from exc
    if not any(resolved.is_relative_to(root) for root in settings.analyze_allowed_dirs):
        raise HTTPException(
            400, "Acceso denegado: la ruta del archivo se encuentra fuera del sandbox permitido."
        )
    if resolved.suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
        raise HTTPException(400, "Solo se permiten archivos PDF, PNG, JPEG o TIFF.")
    if not resolved.is_file():
        raise HTTPException(404, "Archivo PDF no encontrado.")
    try:
        size = resolved.stat().st_size
        content = resolved.read_bytes() if size <= settings.max_upload_size_bytes else b""
    except OSError as exc:
        raise HTTPException(400, "Ruta de archivo no válida.") from exc
    if size > settings.max_upload_size_bytes:
        raise HTTPException(413, "El archivo excede el tamaño máximo permitido.")
    err_msg, _ = _validate_document_bytes(resolved.name, content)
    if err_msg:
        raise HTTPException(400, err_msg)
    return resolved


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_document(
    payload: AnalysisRequest,
    request: Request,
    container: ContainerDep,
    settings: SettingsDep,
) -> dict:
    path = await asyncio.to_thread(_resolve_safe_input_path, payload.pdf_path, settings)
    await asyncio.to_thread(container.artifact_store.cleanup_expired)
    result = await container.executor.run(
        container.process_document.process,
        path,
        document_id=container.document_id_for(path.name),
        correlation_id=request.state.correlation_id,
        page_index=payload.page_index,
        document_mode=payload.document_mode,
        inline_base64=payload.inline_base64,
    )
    if result.status is ProcessingStatus.PROCESSING_ERROR:
        raise HTTPException(
            500,
            {
                "error": "Error interno procesando el documento.",
                "status": ProcessingStatus.PROCESSING_ERROR.value,
            },
        )
    return serialize_result(result)


@router.get("/drive/{file_id}")
async def fetch_drive_pdf(file_id: str, container: ContainerDep, settings: SettingsDep) -> Response:
    # Network I/O must not occupy the bounded inference pool (D-23).
    content = await asyncio.to_thread(
        container.drive.download_pdf, file_id, settings.max_upload_size_bytes
    )
    return Response(content, media_type="application/pdf")


def _process_uploaded(
    container: Container,
    content: bytes,
    filename: str,
    correlation_id: str,
    *,
    document_mode: DocumentMode = DocumentMode.STRICT_ACTA,
    inline_base64: bool = False,
) -> dict[str, Any]:
    path = None
    suffix = Path(filename).suffix.lower() or ".pdf"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            path = Path(temp.name)
            temp.write(content)
        return serialize_result(
            container.process_document.process(
                path,
                document_id=container.document_id_for(filename),
                correlation_id=correlation_id,
                document_mode=document_mode,
                inline_base64=inline_base64,
            )
        )
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


async def _process_upload_item(
    file: UploadFile,
    container: Container,
    settings: Settings,
    correlation_id: str,
    *,
    document_mode: DocumentMode,
    inline_base64: bool,
) -> dict[str, Any]:
    filename = PurePosixPath((file.filename or "uploaded.pdf").replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
        return _upload_error_item(filename, _UNSUPPORTED_UPLOAD_MSG, ErrorCode.INVALID_FILE_TYPE)

    content = await file.read(settings.max_upload_size_bytes + 1)
    if len(content) > settings.max_upload_size_bytes:
        limit = settings.max_upload_size_bytes // (1024 * 1024)
        return _upload_error_item(
            filename,
            f"El archivo excede el tamaño máximo permitido de {limit} MB.",
            ErrorCode.PAYLOAD_TOO_LARGE,
        )

    error, err_code = await asyncio.to_thread(_validate_document_bytes, filename, content)
    if error:
        return _upload_error_item(filename, error, err_code or ErrorCode.INVALID_DOCUMENT)

    try:
        result = await container.executor.run(
            _process_uploaded,
            container,
            content,
            filename,
            correlation_id,
            document_mode=document_mode,
            inline_base64=inline_base64,
        )
        return {**result, "filename": filename}
    except Exception as exc:
        logger.exception("upload_processing_failed", extra={"error_type": type(exc).__name__})
        return _upload_error_item(
            filename,
            "Error durante el procesamiento del archivo.",
            ErrorCode.PROCESSING_ERROR,
        )


@router.post("/upload")
async def upload_pdf(
    request: Request,
    container: ContainerDep,
    settings: SettingsDep,
    files: Annotated[list[UploadFile], File()],
    document_mode: DocumentMode = DocumentMode.STRICT_ACTA,
    inline_base64: bool = False,
) -> dict:
    try:
        if len(files) > settings.max_total_files:
            raise HTTPException(
                400,
                (f"Excedido el número máximo de archivos permitidos ({settings.max_total_files})."),
            )
        await asyncio.to_thread(container.artifact_store.cleanup_expired)
        results = [
            await _process_upload_item(
                file,
                container,
                settings,
                request.state.correlation_id,
                document_mode=document_mode,
                inline_base64=inline_base64,
            )
            for file in files
        ]
        return {"results": results}
    finally:
        for file in files:
            await file.close()
