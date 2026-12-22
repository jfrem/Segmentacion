"""FastAPI factory with injected ports, explicit lifecycle and safe errors."""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.domain.enums import ErrorCode, ProcessingStatus
from app.domain.errors import (
    AppError,
    IntegrationConfigError,
    IntegrationError,
    InvalidInputError,
    ModelUnavailableError,
    PayloadTooLargeError,
    RecordNotFoundError,
)
from app.interfaces.api.middleware import (
    AuthMiddleware,
    BodyLimitMiddleware,
    CorrelationIdMiddleware,
)
from app.interfaces.api.routers import artifacts, documents, erp, live, system
from app.interfaces.api.schemas import MAX_SIGNATURE_BASE64_CHARS
from app.interfaces.container import Container, build_container
from app.settings import Settings, get_settings

logger = logging.getLogger(__name__)
UPLOAD_OVERHEAD = 1024 * 1024  # multipart boundaries and headers
DEFAULT_BODY_LIMIT = MAX_SIGNATURE_BASE64_CHARS + 64 * 1024  # largest JSON body is the signature
_APP_ERROR_MAP: dict[type[AppError], tuple[int, ErrorCode]] = {
    InvalidInputError: (422, ErrorCode.INVALID_INPUT),
    PayloadTooLargeError: (413, ErrorCode.PAYLOAD_TOO_LARGE),
    RecordNotFoundError: (404, ErrorCode.NOT_FOUND),
    IntegrationConfigError: (503, ErrorCode.INTEGRATION_CONFIG_ERROR),
    ModelUnavailableError: (503, ErrorCode.MODEL_UNAVAILABLE),
    IntegrationError: (502, ErrorCode.INTEGRATION_ERROR),
}
_HTTP_ERROR_CODES: dict[int, ErrorCode] = {
    400: ErrorCode.INVALID_INPUT,
    401: ErrorCode.UNAUTHORIZED,
    404: ErrorCode.NOT_FOUND,
    413: ErrorCode.PAYLOAD_TOO_LARGE,
    422: ErrorCode.VALIDATION_ERROR,
    502: ErrorCode.INTEGRATION_ERROR,
    503: ErrorCode.MODEL_UNAVAILABLE,
}


def _error_json(
    detail: Any,
    status_code: int,
    code: ErrorCode,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"detail": detail, "message_code": code.value},
        status_code=status_code,
        headers=headers,
    )


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings if settings is not None else get_settings()
    container = container if container is not None else build_container(settings)

    interval = min(max(settings.predictions_ttl_seconds // 4, 30), 600)

    async def periodic_cleanup() -> None:
        # Artifacts must expire even when no further request arrives (RN-06).
        while True:
            await asyncio.sleep(interval)
            try:
                await asyncio.to_thread(container.artifact_store.cleanup_expired)
            except Exception as exc:
                logger.error("artifact_cleanup_failed", extra={"error_type": type(exc).__name__})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container.configure_logging(settings.log_level)
        cleanup_task = None
        try:
            await asyncio.to_thread(container.artifact_store.cleanup_expired)
            if settings.warmup_models:
                await container.executor.run(container.warm_up)
            cleanup_task = asyncio.create_task(periodic_cleanup())
            yield
        finally:
            if cleanup_task is not None:
                cleanup_task.cancel()
                await asyncio.gather(cleanup_task, return_exceptions=True)
            await asyncio.to_thread(container.executor.shutdown)

    app = FastAPI(
        title="Smart Document Analysis & ERP API",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/api/v1/docs",
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
        swagger_ui_oauth2_redirect_url=None,
    )
    app.state.settings = settings
    app.state.container = container
    app.add_middleware(
        BodyLimitMiddleware,
        upload_limit=settings.max_total_files * settings.max_upload_size_bytes + UPLOAD_OVERHEAD,
        default_limit=DEFAULT_BODY_LIMIT,
    )
    app.add_middleware(
        AuthMiddleware,
        enabled=settings.auth_enabled,
        api_keys=[key.get_secret_value() for key in settings.api_keys],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Correlation-ID"],
    )
    app.add_middleware(
        CorrelationIdMiddleware,
        set_context=container.set_correlation_id,
        reset_context=container.reset_correlation_id,
    )

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        status_code, code = _APP_ERROR_MAP.get(type(exc), (500, ErrorCode.INTERNAL_ERROR))
        return _error_json(exc.detail, status_code, code)

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        code = _HTTP_ERROR_CODES.get(exc.status_code, ErrorCode.INTERNAL_ERROR)
        if isinstance(exc.detail, dict) and (
            exc.detail.get("status") == ProcessingStatus.PROCESSING_ERROR.value
        ):
            code = ErrorCode.PROCESSING_ERROR
        return _error_json(exc.detail, exc.status_code, code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Pydantic's input/context can contain uploaded credentials, paths or signature bytes.
        errors = [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        return _error_json(errors, 422, ErrorCode.VALIDATION_ERROR)

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        # ServerErrorMiddleware runs after the request middleware has restored its context.
        token = container.set_correlation_id(request.state.correlation_id)
        try:
            logger.error("request_failed", extra={"error_type": type(exc).__name__})
        finally:
            container.reset_correlation_id(token)
        headers = {"X-Correlation-ID": request.state.correlation_id}
        origin = request.headers.get("origin")
        if origin in settings.cors_allowed_origins:
            headers.update(
                {
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Credentials": "true",
                    "Vary": "Origin",
                }
            )
        return _error_json(
            "Error interno del servidor.", 500, ErrorCode.INTERNAL_ERROR, headers=headers
        )

    for router in (system.router, documents.router, artifacts.router, erp.router, live.router):
        app.include_router(router)
    app.mount("/static", StaticFiles(directory=system.STATIC_DIR), name="static")
    return app
