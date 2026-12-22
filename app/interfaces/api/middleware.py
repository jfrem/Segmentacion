"""Pure ASGI correlation and early authentication, including WebSockets."""

import hmac
import logging
import re
import time
from urllib.parse import parse_qs

from fastapi import HTTPException
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.status import (
    WS_1000_NORMAL_CLOSURE,
    WS_1001_GOING_AWAY,
    WS_1008_POLICY_VIOLATION,
    WS_1011_INTERNAL_ERROR,
)
from starlette.types import ASGIApp, Receive, Scope, Send

from app.application.identifiers import new_correlation_id
from app.domain.enums import ErrorCode

logger = logging.getLogger(__name__)
_CORRELATION = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
PUBLIC_PATHS = frozenset({"/", "/health", "/ready", "/llms.txt"})
PUBLIC_PREFIXES = ("/static/", "/docs/")
UPLOAD_PATH = "/api/v1/documents/upload"
# A WebSocket has no HTTP status; it is logged as 101 on accept and by close code otherwise.
_WS_CLOSE_STATUS = {
    WS_1000_NORMAL_CLOSURE: 101,
    WS_1001_GOING_AWAY: 101,
    WS_1008_POLICY_VIOLATION: 403,
    WS_1011_INTERNAL_ERROR: 500,
}


def relative_path(scope: Scope) -> str:
    """Path without ``root_path``: servers prepend it, Starlette strips it when routing."""
    path = scope.get("path", "")
    root = scope.get("root_path", "").rstrip("/")
    if root and (path == root or path.startswith(root + "/")):
        path = path[len(root) :]
    return path or "/"


def is_public_path(scope: Scope) -> bool:
    path = relative_path(scope)
    return path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES)


BODY_TOO_LARGE = "El cuerpo de la petición excede el tamaño permitido."


class BodyLimitMiddleware:
    """Rejects oversized bodies with 413 before they are spooled to disk or memory."""

    def __init__(self, app: ASGIApp, *, upload_limit: int, default_limit: int) -> None:
        self.app = app
        self.upload_limit = upload_limit
        self.default_limit = default_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.upload_limit if relative_path(scope) == UPLOAD_PATH else self.default_limit
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            await self._reject(scope, receive, send)
            return
        received = 0

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # FastAPI re-raises HTTPException while parsing the body (any other
                    # exception would be reported as a 400 "error parsing the body").
                    raise HTTPException(413, BODY_TOO_LARGE)
            return message

        await self.app(scope, counting_receive, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {"detail": BODY_TOO_LARGE, "message_code": ErrorCode.PAYLOAD_TOO_LARGE.value},
            status_code=413,
        )
        await response(scope, receive, send)


class CorrelationIdMiddleware:
    def __init__(self, app: ASGIApp, *, set_context, reset_context) -> None:
        self.app = app
        self.set_context = set_context
        self.reset_context = reset_context

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        supplied = Headers(scope=scope).get("x-correlation-id", "")
        correlation = supplied if _CORRELATION.fullmatch(supplied) else new_correlation_id()
        scope.setdefault("state", {})["correlation_id"] = correlation
        token = self.set_context(correlation)
        started = time.perf_counter()
        status = 500

        async def send_correlated(message):
            nonlocal status
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Correlation-ID"] = correlation
                if relative_path(scope).startswith("/api/v1/") and "cache-control" not in headers:
                    headers["Cache-Control"] = "no-store"
                status = message["status"]
            elif message["type"] == "websocket.accept":
                status = 101
                message.setdefault("headers", []).append(
                    (b"x-correlation-id", correlation.encode("ascii"))
                )
            elif message["type"] == "websocket.close":
                status = _WS_CLOSE_STATUS.get(
                    message.get("code", WS_1000_NORMAL_CLOSURE), status
                )
            await send(message)

        try:
            await self.app(scope, receive, send_correlated)
        finally:
            route = scope.get("route")
            logger.info(
                "request_completed",
                extra={
                    "http_method": scope.get("method", "WEBSOCKET"),
                    "http_route": getattr(route, "path", "unmatched"),
                    "http_status": status,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                },
            )
            self.reset_context(token)


class AuthMiddleware:
    def __init__(self, app: ASGIApp, *, enabled: bool, api_keys: list[str]) -> None:
        self.app = app
        self.enabled = enabled
        self.api_keys = [key.encode("utf-8") for key in api_keys]

    def _valid(self, scope: Scope) -> bool:
        headers = Headers(scope=scope)
        candidates = [headers.get("x-api-key", "")]
        auth = headers.get("authorization", "").split(" ", 1)
        if len(auth) == 2 and auth[0].lower() == "bearer":
            candidates.append(auth[1])
        if scope["type"] == "websocket":
            query = parse_qs(scope.get("query_string", b"").decode("utf-8", errors="replace"))
            candidates.extend(query.get("api_key", []))
        return any(
            hmac.compare_digest(candidate.encode("utf-8"), key)
            for candidate in candidates
            if candidate
            for key in self.api_keys
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        protected = (
            scope["type"] == "websocket"
            or (scope["type"] == "http" and scope["method"] != "OPTIONS")
        ) and not is_public_path(scope)
        if self.enabled and protected and not self._valid(scope):
            if scope["type"] == "websocket":
                await receive()
                await send({"type": "websocket.accept"})
                await send({"type": "websocket.close", "code": WS_1008_POLICY_VIOLATION})
            else:
                await JSONResponse(
                    {"detail": "No autorizado.", "message_code": ErrorCode.UNAUTHORIZED.value},
                    status_code=401,
                )(scope, receive, send)
            return
        await self.app(scope, receive, send)
