import cv2
import numpy as np

from app.domain.png_policy import compute_signature_color, validate_rgba


def _make_blank_rgba(height: int, width: int, fill_alpha: int = 0) -> np.ndarray:
    rgba = np.full((height, width, 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = fill_alpha
    return rgba


def _draw_text_alpha(
    height: int, width: int, text: str, org: tuple[int, int], font, scale: float, thickness: int
) -> np.ndarray:
    alpha = np.zeros((height, width), dtype=np.uint8)
    cv2.putText(alpha, text, org, font, scale, 255, thickness)
    rgba = _make_blank_rgba(height, width)
    rgba[:, :, 3] = alpha
    return rgba


def test_validate_rgba_accepts_normal_and_compact_signatures():
    normal = _draw_text_alpha(
        110, 420, "Alba Luz Joven O", (25, 72), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 3
    )
    res_normal = validate_rgba(normal)
    assert res_normal.is_valid is True
    assert res_normal.reason == "ok"
    assert res_normal.ink_pixels >= 60
    assert res_normal.transparent_ratio >= 0.25

    # Caso compacta digital (similar a D14260100530-2-1: 82x28, ~209 px de tinta)
    compact = _draw_text_alpha(28, 82, "J.A.P.", (8, 20), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.52, 2)
    res_compact = validate_rgba(compact)
    assert res_compact.is_valid is True
    assert res_compact.reason == "ok"


def test_validate_rgba_rejects_empty_opaque_low_res_and_residual_lines():
    # Formato invalido
    assert validate_rgba(None).reason == "invalid_png_format"
    assert validate_rgba(np.zeros((40, 80, 3), dtype=np.uint8)).reason == "invalid_png_format"

    # Lienzo por debajo de resolucion minima
    tiny_a = np.zeros((10, 20), dtype=np.uint8)
    cv2.line(tiny_a, (2, 5), (18, 5), 255, 2)
    tiny = _make_blank_rgba(10, 20)
    tiny[:, :, 3] = tiny_a
    assert validate_rgba(tiny).reason == "insufficient_resolution"

    # Fondo solido opaco sin transparencia
    opaque = _make_blank_rgba(80, 220, fill_alpha=255)
    assert validate_rgba(opaque).reason == "missing_transparency"

    # Sin tinta suficiente / vacio
    empty = _make_blank_rgba(80, 220, fill_alpha=0)
    assert validate_rgba(empty).reason == "empty_or_faint_ink"

    # Unica linea horizontal residual de celda (ej. 180x3)
    hline = _make_blank_rgba(60, 240)
    hline[30:33, 20:200, 3] = 255
    res_line = validate_rgba(hline)
    assert res_line.is_valid is False
    assert res_line.reason == "residual_line_or_noise"

    # Polvo aislado distribuido sin trazos reales
    specks = _make_blank_rgba(80, 220)
    for sx in range(20, 180, 20):
        specks[35:38, sx : sx + 3, 3] = 255
    res_specks = validate_rgba(specks)
    assert res_specks.is_valid is False
    assert res_specks.reason == "residual_line_or_noise"


def test_validate_rgba_rejects_single_line_printed_text():
    printed = _draw_text_alpha(
        34,
        620,
        "Nombre quien recibe: FORMATO EJEMPLO 0001",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        1,
    )
    res_printed = validate_rgba(printed)
    assert res_printed.is_valid is False
    assert res_printed.reason == "printed_text_only"


def test_validate_rgba_accepts_flat_handwriting():
    hand_alpha = np.zeros((40, 380), dtype=np.uint8)
    for idx in range(10):
        x0 = 20 + idx * 32
        y_off = 22 + (idx % 3) * 3
        cv2.putText(
            hand_alpha,
            "a",
            (x0, y_off),
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            0.7,
            255,
            2,
        )
    flat_hand = _make_blank_rgba(40, 380)
    flat_hand[:, :, 3] = hand_alpha
    res_hand = validate_rgba(flat_hand)
    assert res_hand.is_valid is True
    assert res_hand.reason == "ok"


def test_compute_signature_color_returns_median_rgb_or_none_when_empty():
    blue = _make_blank_rgba(60, 180)
    blue[15:45, 30:150, :3] = (20, 60, 180)
    blue[15:45, 30:150, 3] = 255
    assert compute_signature_color(blue) == (20, 60, 180)
    assert compute_signature_color(_make_blank_rgba(40, 100)) is None
