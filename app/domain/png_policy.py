import base64

import cv2
import numpy as np

from app.domain.models import PngValidation

MIN_CANVAS_WIDTH = 24
MIN_CANVAS_HEIGHT = 14
MIN_INK_ALPHA = 25
MIN_PEAK_ALPHA = 100
MIN_INK_PIXELS = 60
MIN_INK_WIDTH = 18
MIN_INK_HEIGHT = 8
MIN_TRANSPARENT_RATIO = 0.25

_MAX_PRINTED_LINE_HEIGHT = 34
_MIN_PRINTED_LINE_ASPECT = 12
_MIN_COMPONENT_AREA = 8
_MAX_PRINTED_GLYPH_WIDTH = 38
_MIN_PRINTED_GLYPH_HEIGHT = 8
_MAX_PRINTED_GLYPH_HEIGHT = 26
_MAX_PRINTED_GLYPH_AREA = 460
_MIN_PRINTED_GLYPH_COUNT = 16
_MIN_PRINTED_AREA_RATIO = 0.85
_PRINTED_BASELINE_TOL_PX = 2.5
_PRINTED_HEIGHT_TOL_PX = 4.0
_MIN_PRINTED_INLIER_RATIO = 0.75


def _median_inlier_ratio(values: list[int], tolerance: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    return float(np.mean(np.abs(arr - float(np.median(arr))) <= tolerance))


def _is_residual_line_or_noise(
    stats: np.ndarray,
    ink_pixels: int,
    ink_width: int,
    ink_height: int,
) -> bool:
    """Detecta lineas rectas residuales de tabla o polvo sin trazos manuscritos."""
    if ink_width < MIN_INK_WIDTH or ink_height < MIN_INK_HEIGHT:
        return True

    is_single_axis_bar = (ink_height <= 5 and ink_width >= 20) or (
        ink_width <= 5 and ink_height >= 20
    )
    fill_ratio = float(ink_pixels) / float(max(1, ink_width * ink_height))
    is_dense_thin_bar = fill_ratio >= 0.72 and min(ink_width, ink_height) <= 6
    if is_single_axis_bar or is_dense_thin_bar:
        return True

    max_comp_span = max((max(int(w), int(h)) for _, _, w, h, _ in stats[1:]), default=0)
    max_comp_area = max((int(area) for _, _, _, _, area in stats[1:]), default=0)
    return max_comp_span < 10 and max_comp_area < 35


def _is_printed_text_line(
    stats: np.ndarray,
    ink_pixels: int,
    ink_width: int,
    ink_height: int,
) -> bool:
    """Detecta una unica fila tipografica impresa sin trazos manuscritos."""
    if ink_height > _MAX_PRINTED_LINE_HEIGHT or ink_width < ink_height * _MIN_PRINTED_LINE_ASPECT:
        return False

    comps = [
        (int(top), int(width), int(height), int(area))
        for _, top, width, height, area in stats[1:]
        if int(area) >= _MIN_COMPONENT_AREA
    ]
    if not comps or max(width for _, width, _, _ in comps) > _MAX_PRINTED_GLYPH_WIDTH:
        return False

    glyphs = [
        (top, height, area)
        for top, _, height, area in comps
        if _MIN_PRINTED_GLYPH_HEIGHT <= height <= _MAX_PRINTED_GLYPH_HEIGHT
        and area <= _MAX_PRINTED_GLYPH_AREA
    ]
    if len(glyphs) < _MIN_PRINTED_GLYPH_COUNT:
        return False

    glyph_area = sum(area for _, _, area in glyphs)
    if (glyph_area / float(max(1, ink_pixels))) < _MIN_PRINTED_AREA_RATIO:
        return False

    baselines = [top + height for top, height, _ in glyphs]
    heights = [height for _, height, _ in glyphs]
    return (
        _median_inlier_ratio(baselines, _PRINTED_BASELINE_TOL_PX) >= _MIN_PRINTED_INLIER_RATIO
        and _median_inlier_ratio(heights, _PRINTED_HEIGHT_TOL_PX) >= _MIN_PRINTED_INLIER_RATIO
    )


def validate_rgba(rgba: np.ndarray | None, alpha: np.ndarray | None = None) -> PngValidation:
    """Valida transparencia, tinta manuscrita real y dimensiones del PNG segmentado."""
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        return PngValidation(is_valid=False, reason="invalid_png_format")

    height, width = rgba.shape[:2]
    if height <= 0 or width <= 0:
        return PngValidation(
            is_valid=False, reason="invalid_png_format", width=int(width), height=int(height)
        )

    alpha_ch = (
        alpha if isinstance(alpha, np.ndarray) and alpha.shape == (height, width) else rgba[:, :, 3]
    )
    ink_mask = alpha_ch > MIN_INK_ALPHA
    ink_pixels = int(np.count_nonzero(ink_mask))
    max_alpha = int(alpha_ch.max())
    transparent_ratio = round(
        float(np.count_nonzero(alpha_ch <= MIN_INK_ALPHA)) / float(height * width), 4
    )

    def _result(
        is_valid: bool, reason: str, ink_width: int = 0, ink_height: int = 0
    ) -> PngValidation:
        return PngValidation(
            is_valid=is_valid,
            reason=reason,
            width=width,
            height=height,
            ink_pixels=ink_pixels,
            ink_width=ink_width,
            ink_height=ink_height,
            transparent_ratio=transparent_ratio,
            max_alpha=max_alpha,
        )

    if width < MIN_CANVAS_WIDTH or height < MIN_CANVAS_HEIGHT:
        return _result(False, "insufficient_resolution")
    if transparent_ratio < MIN_TRANSPARENT_RATIO:
        return _result(False, "missing_transparency")
    if max_alpha < MIN_PEAK_ALPHA or ink_pixels < MIN_INK_PIXELS:
        return _result(False, "empty_or_faint_ink")

    ys, xs = np.where(ink_mask)
    ink_width = int(xs.max() - xs.min() + 1)
    ink_height = int(ys.max() - ys.min() + 1)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8), connectivity=8)
    if _is_residual_line_or_noise(stats, ink_pixels, ink_width, ink_height):
        return _result(False, "residual_line_or_noise", ink_width=ink_width, ink_height=ink_height)
    if _is_printed_text_line(stats, ink_pixels, ink_width, ink_height):
        return _result(False, "printed_text_only", ink_width=ink_width, ink_height=ink_height)

    return _result(True, "ok", ink_width=ink_width, ink_height=ink_height)


def compute_signature_color(
    rgba: np.ndarray | None, alpha: np.ndarray | None = None
) -> tuple[int, int, int] | None:
    """Calcula el color RGB mediano de la tinta segmentada sobre pixeles visibles."""
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] < 3:
        return None
    if isinstance(alpha, np.ndarray) and alpha.shape == rgba.shape[:2]:
        alpha_ch = alpha
    elif rgba.shape[2] >= 4:
        alpha_ch = rgba[:, :, 3]
    else:
        return None

    ink_mask = alpha_ch > MIN_INK_ALPHA
    if int(np.count_nonzero(ink_mask)) < 10:
        return None
    rgb_med = np.median(rgba[ink_mask, :3], axis=0)
    return (
        int(round(float(rgb_med[0]))),
        int(round(float(rgb_med[1]))),
        int(round(float(rgb_med[2]))),
    )


def encode_png_base64(rgba: np.ndarray, alpha: np.ndarray) -> tuple[str | None, str | None]:
    """Codifica el recorte RGBA y la mascara alfa como cadenas PNG base64 ASCII."""
    ok_seg, seg_buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    ok_mask, mask_buf = cv2.imencode(".png", alpha)
    if not (ok_seg and ok_mask):
        return None, None
    return (
        base64.b64encode(seg_buf.tobytes()).decode("ascii"),
        base64.b64encode(mask_buf.tobytes()).decode("ascii"),
    )


def is_decodable_image(suffix: str, content: bytes) -> bool:
    """Verifica que los bytes correspondan a una imagen decodificable (PNG, JPEG o TIFF)."""
    buf = np.frombuffer(content, dtype=np.uint8)
    if buf.size == 0:
        return False
    if suffix in {".tif", ".tiff"} and hasattr(cv2, "imdecodemulti"):
        ok, mats = cv2.imdecodemulti(buf, cv2.IMREAD_COLOR)
        return bool(ok and mats)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) is not None
