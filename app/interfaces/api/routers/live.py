"""Authenticated live sessions, with isolated stability history."""

import base64
import binascii
import logging
import struct
from urllib.parse import urlsplit

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.status import (
    WS_1008_POLICY_VIOLATION,
    WS_1009_MESSAGE_TOO_BIG,
    WS_1011_INTERNAL_ERROR,
)

from app.domain.errors import InvalidInputError, ModelUnavailableError
from app.interfaces.api.schemas import serialize_live

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Live Detection"])

MAX_MESSAGE_CHARS = 4_000_000
MAX_PIXELS = 10_000_000
_INVALID_IMAGE_ERROR = {"error": "Invalid image format"}
_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE})


def _image_size(raw: bytes) -> tuple[int, int] | None:
    """Width/height read from the PNG or JPEG header, without decoding any pixel."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24 and raw[12:16] == b"IHDR":
        width, height = struct.unpack(">II", raw[16:24])
        return width, height
    if raw.startswith(b"\xff\xd8"):
        position = 2
        while position + 4 <= len(raw):
            if raw[position] != 0xFF:
                position += 1
                continue
            marker = raw[position + 1]
            if marker == 0xFF:
                position += 1
                continue
            if marker in _SOF_MARKERS:
                if position + 9 > len(raw):
                    return None
                height, width = struct.unpack(">HH", raw[position + 5 : position + 9])
                return width, height
            if marker == 0xD8 or 0xD0 <= marker <= 0xD7 or marker == 0x01:
                position += 2
                continue
            position += 2 + struct.unpack(">H", raw[position + 2 : position + 4])[0]
    return None


def frame_within_limits(data: str) -> bool:
    """True when the encoded frame is a PNG/JPEG no larger than ``MAX_PIXELS``."""
    payload = data.split(",", 1)[-1] if data.startswith("data:") else data
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return False
    size = _image_size(raw)
    return size is not None and 0 < size[0] * size[1] <= MAX_PIXELS


def origin_allowed(websocket: WebSocket) -> bool:
    """Browsers always send Origin on WebSockets and CORS does not cover them."""
    origin = websocket.headers.get("origin")
    if origin is None:
        return True
    if origin in websocket.app.state.settings.cors_allowed_origins:
        return True
    return urlsplit(origin).netloc == websocket.headers.get("host", "")


@router.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket) -> None:
    if not origin_allowed(websocket):
        await websocket.close(code=WS_1008_POLICY_VIOLATION)
        return
    await websocket.accept()
    container = websocket.app.state.container
    live = container.live_factory()
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("text")
            if data is None:
                await websocket.send_json(_INVALID_IMAGE_ERROR)
                continue
            if len(data) > MAX_MESSAGE_CHARS:
                await websocket.send_json({"error": "Frame too large"})
                await websocket.close(code=WS_1009_MESSAGE_TOO_BIG)
                return
            if not frame_within_limits(data):
                await websocket.send_json(_INVALID_IMAGE_ERROR)
                continue
            try:
                result = await container.executor.run(live.process, data)
            except InvalidInputError:
                await websocket.send_json(_INVALID_IMAGE_ERROR)
                continue
            await websocket.send_json(serialize_live(result))
    except WebSocketDisconnect:
        logger.info("live_client_disconnected")
    except ModelUnavailableError:
        await websocket.send_json({"error": "Model not initialized"})
        await websocket.close(code=WS_1011_INTERNAL_ERROR)
    except Exception as exc:
        logger.exception("live_processing_failed", extra={"error_type": type(exc).__name__})
        await websocket.send_json({"error": "Error processing frame"})
        await websocket.close(code=WS_1011_INTERNAL_ERROR)
