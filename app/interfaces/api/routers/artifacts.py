"""Authenticated artifact delivery through the storage port."""

from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.interfaces.api.deps import ContainerDep

router = APIRouter(prefix="/api/v1/artifacts", tags=["Artifacts"])


@router.get("/{document_id}/{run_id}/{filename}")
def get_artifact(
    document_id: str,
    run_id: str,
    filename: str,
    container: ContainerDep,
) -> FileResponse:
    path = container.artifact_store.resolve(document_id, run_id, filename)
    return FileResponse(
        path,
        media_type="image/png" if path.suffix.lower() == ".png" else "image/jpeg",
        headers={"Cache-Control": "no-store"},
    )
