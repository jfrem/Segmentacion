"""Public console and process/model health probes."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response

from app.domain.enums import ModelState
from app.interfaces.api.deps import ContainerDep
from app.settings import PROJECT_ROOT

router = APIRouter(tags=["System"])
STATIC_DIR = Path(__file__).resolve().parents[2] / "static"
DOCS_DIR = PROJECT_ROOT / "docs"
_DOC_PAGE_NAME = re.compile(r"^[a-z0-9-]+$")


CONSOLE_CSP = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' https://fonts.googleapis.com",
        "font-src https://fonts.gstatic.com",
        "img-src 'self' blob: data:",
        "media-src 'self' blob:",
        "connect-src 'self' ws: wss:",
        "frame-src https: blob:",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    )
)


@router.get("/", response_class=HTMLResponse)
def read_root() -> HTMLResponse:
    return HTMLResponse(
        (STATIC_DIR / "index.html").read_text(encoding="utf-8"),
        headers={
            "Content-Security-Policy": CONSOLE_CSP,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        },
    )


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/llms.txt")
@router.get("/docs/llms.txt")
def read_llms_index() -> Response:
    path = DOCS_DIR / "llms.txt"
    if not path.is_file():
        raise HTTPException(404, "Índice de documentación no encontrado.")
    return Response(
        path.read_text(encoding="utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get("/docs/{page}.md")
def read_doc_page(page: str) -> Response:
    if not _DOC_PAGE_NAME.fullmatch(page):
        raise HTTPException(404, "Documento no encontrado.")
    path = (DOCS_DIR / f"{page}.md").resolve()
    if not path.is_relative_to(DOCS_DIR.resolve()) or not path.is_file():
        raise HTTPException(404, "Documento no encontrado.")
    return Response(
        path.read_text(encoding="utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get("/ready")
async def readiness(container: ContainerDep) -> JSONResponse:
    # Cheap state probe first; the inference pool is used only to load a missing model (D-23).
    states = container.model_states()
    if any(state != ModelState.LOADED.value for state in states.values()):
        states = await container.executor.run(container.warm_up)
    ready = len(states) == len(container.models) and all(
        state == ModelState.LOADED.value for state in states.values()
    )
    return JSONResponse(
        {"status": "ready" if ready else "not_ready", "models": states},
        status_code=200 if ready else 503,
    )
