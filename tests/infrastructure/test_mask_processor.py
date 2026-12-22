from pathlib import Path

import cv2
import numpy as np

from app.domain.models import BoundingBox, DetectionCandidate, InkCrop
from app.infrastructure.ml.ink_separator import UNetInkSeparator
from app.infrastructure.vision.mask_processor import MaskProcessor
from app.infrastructure.vision.stamp_separator import StampSeparator

INK_MODEL = Path(__file__).resolve().parents[2] / "models" / "ink_separator_unet.pt"


def _neural_processor() -> MaskProcessor:
    """Equivale al MaskProcessor() legado, que usaba el separador neuronal por defecto."""
    return MaskProcessor(UNetInkSeparator(INK_MODEL))


def _plain_processor() -> MaskProcessor:
    """Equivale al MaskProcessor(use_neural_separator=False) legado."""
    return MaskProcessor()


def test_clamp_bbox_limits_coordinates_to_image():
    processor = _neural_processor()

    assert processor.clamp_bbox((100, 200, 3), [-10, 20, 300, 120]) == (0, 20, 200, 80)


def test_crop_masked_rgba_returns_visible_alpha_and_white_transparent_rgb():
    processor = _neural_processor()
    image = np.full((120, 320, 3), 255, dtype=np.uint8)
    mask = np.zeros((120, 320), dtype=np.uint8)

    cv2.rectangle(mask, (20, 30), (300, 95), 255, -1)
    cv2.line(image, (20, 62), (300, 62), (0, 0, 0), 1)
    cv2.putText(
        image,
        "firma",
        (55, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    rgba, alpha = processor.crop_masked_rgba(image, mask, [20, 30, 280, 65])

    assert rgba.shape[:2] == alpha.shape
    assert alpha.max() > 0
    transparent = rgba[:, :, 3] == 0
    assert transparent.any()
    assert np.all(rgba[transparent, 0:3] == 255)


def test_trim_cell_guidelines_removes_top_and_bottom_form_lines():
    processor = _neural_processor()
    # Imagen con linea superior en y=8..11, texto en y=50, y linea inferior en y=89..92
    roi = np.full((100, 300, 3), 255, dtype=np.uint8)
    mask_roi = np.full((100, 300), 255, dtype=np.uint8)

    roi[8:11, 10:290] = (0, 0, 0)
    cv2.putText(roi, "Firma Real", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    roi[89:92, 10:290] = (0, 0, 0)

    trimmed_roi, trimmed_mask = processor._trim_cell_guidelines(roi, mask_roi)

    # Debe haber recortado la franja superior (y <= 11) y la franja inferior (y >= 89)
    assert trimmed_roi.shape[0] < 100
    assert trimmed_roi.shape[0] >= 50
    assert trimmed_roi.shape[:2] == trimmed_mask.shape
    # La firma manuscrita en el centro debe permanecer intacta
    gray = cv2.cvtColor(trimmed_roi, cv2.COLOR_RGB2GRAY)
    assert (gray < 50).sum() > 0


def test_build_mask_convex_hull_covers_full_signature_extent():
    processor = _neural_processor()
    # Poligono concavo (en C) con hueco en el centro
    polygon = (
        (50.0, 50.0),
        (150.0, 50.0),
        (150.0, 70.0),
        (80.0, 70.0),
        (80.0, 130.0),
        (150.0, 130.0),
        (150.0, 150.0),
        (50.0, 150.0),
    )
    det = DetectionCandidate("Firma", 0.9, BoundingBox(50, 50, 100, 100), polygon=polygon)
    mask = processor.build_mask((200, 200), det)

    # La envolvente convexa debe cubrir el centro (x=100, y=100), vacio en el poligono original
    assert mask[100, 100] == 255
    assert mask[50, 50] == 255
    assert mask[150, 150] == 255


def test_filter_form_artifacts_removes_footer_labels_and_preserves_signature():
    processor = _neural_processor()
    h, w = 200, 600
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # 1. Trazo de firma grande en el tercio superior/medio
    cv2.putText(alpha, "Firma Manuscrita", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 4)

    # 2. Texto de pie de pagina impreso pequeno en el fondo (y > 0.80 * h)
    cv2.putText(alpha, "Nombre quien recibe:", (60, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1)

    cleaned = processor._filter_form_artifacts(alpha, roi)

    # La firma en y=100 debe conservarse
    assert cleaned[70:120, 50:400].sum() > 0
    # La etiqueta de pie de pagina en y=185 debe haberse suprimido
    assert cleaned[170:195, 60:350].sum() == 0


def test_trim_cell_guidelines_removes_tilted_lines():
    processor = _neural_processor()
    roi = np.full((120, 300, 3), 255, dtype=np.uint8)
    mask_roi = np.full((120, 300), 255, dtype=np.uint8)

    # Linea inferior inclinada ~2 grados pegada al borde inferior
    cv2.line(roi, (20, 108), (280, 114), (0, 0, 0), 2)
    # Firma en el centro
    cv2.putText(roi, "Firma Real", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)

    trimmed_roi, trimmed_mask = processor._trim_cell_guidelines(roi, mask_roi)

    # La linea en y >= 108 fue recortada del margen inferior
    assert trimmed_roi.shape[0] < 120
    assert trimmed_roi.shape[0] <= 110
    # La firma en y=60 debe permanecer intacta en el mask_roi
    assert trimmed_mask[60, 60] == 255


def test_local_background_eliminates_gray_shadow_veil():
    processor = _neural_processor()
    h, w = 160, 480
    # Gradiente de iluminacion desigual / sombra en papel escaneado (165..245)
    grad = np.linspace(165, 245, w, dtype=np.float32)
    bg = np.tile(grad, (h, 1))
    image = np.stack([bg, bg, bg], axis=2).astype(np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    cv2.putText(image, "Gloria Guerrero", (50, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (25, 25, 25), 3)

    rgba, alpha = processor.crop_masked_rgba(image, mask, [0, 0, w, h])

    mid_veil_ratio = float(((alpha > 0) & (alpha < 120)).mean())
    assert mid_veil_ratio < 0.05
    assert int((alpha > 200).sum()) > 500


def _ink_alpha(processor, roi, mask_roi):
    """Mismos dos pasos que el pipeline: extraccion local y procesado de la tinta."""
    alpha, norm_dark, _ = processor._extract_local_ink(roi, mask_roi)
    if cv2.countNonZero(alpha) == 0:
        return alpha
    return processor._process_extracted_ink(roi, alpha, norm_dark, is_stamp=False)


def test_interior_horizontal_line_removed_while_preserving_crossing_strokes():
    processor = _neural_processor()
    h, w = 160, 420
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Linea horizontal atravesando el centro de la firma
    cv2.line(image, (10, 80), (410, 80), (15, 15, 15), 2)
    # Trazos verticales que cruzan la linea en x=120 y x=240
    cv2.line(image, (120, 35), (120, 125), (15, 15, 15), 4)
    cv2.line(image, (240, 35), (240, 125), (15, 15, 15), 4)

    alpha = _ink_alpha(processor, image, mask)

    # Tramos libres de la linea horizontal deben quedar eliminados
    assert alpha[78:83, 30:90].max() == 0
    assert alpha[78:83, 150:210].max() == 0
    # Los cruces de los trazos verticales deben permanecer intactos
    assert alpha[80, 120] > 150
    assert alpha[80, 240] > 150


def test_colored_stamp_removed_preserving_dark_signature():
    processor = _neural_processor()
    h, w = 180, 420
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Sello azul/rojo en RGB
    cv2.rectangle(image, (40, 30), (380, 150), (40, 70, 220), 3)
    cv2.putText(image, "SELLO", (150, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 70, 220), 2)
    # Firma manuscrita oscura superpuesta
    cv2.line(image, (80, 110), (320, 115), (20, 20, 20), 4)
    cv2.line(image, (180, 55), (210, 135), (20, 20, 20), 4)

    rgba, alpha = processor.crop_masked_rgba(image, mask, [0, 0, w, h], is_stamp=True)

    assert alpha.max() > 180
    # El texto del sello de color debe haber sido suprimido
    assert rgba.shape[0] < 160


def test_monochrome_stamp_isolates_darker_handwritten_signature():
    processor = _neural_processor()
    h, w = 220, 500
    image = np.full((h, w, 3), 250, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Texto de sello gris tenue
    cv2.putText(
        image, "DISCOLMETS S.A.S.", (60, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2
    )
    cv2.putText(
        image, "ENTREGADO DOMICILIO", (50, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2
    )
    # Firma manuscrita mas oscura en el centro
    cv2.putText(
        image, "Juan Perez", (110, 120), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.5, (20, 20, 20), 3
    )

    rgba, alpha = processor.crop_masked_rgba(image, mask, [0, 0, w, h], is_stamp=True)

    assert alpha.max() > 180
    # Debe haberse recortado alrededor de la firma oscura, descartando cabecera/pie gris
    assert rgba.shape[0] < 160


def test_blue_pen_signature_not_falsely_removed_as_stamp():
    processor = _neural_processor()
    h, w = 150, 380
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Firma escrita totalmente con boligrafo azul (RGB: 30, 60, 190)
    cv2.putText(image, "Firma Azul", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (30, 60, 190), 3)

    rgba, alpha = processor.crop_masked_rgba(image, mask, [0, 0, w, h], is_stamp=False)

    assert int((alpha > 150).sum()) > 500


def test_tangent_letters_on_horizontal_line_preserve_bottom_strokes():
    processor = _neural_processor()
    h, w = 160, 420
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Linea horizontal en y=90
    cv2.line(image, (15, 90), (405, 90), (20, 20, 20), 2)
    # Trazos apoyados tangencialmente sobre la linea (solo arriba, sin cruzar hacia abajo)
    cv2.line(image, (130, 45), (130, 89), (20, 20, 20), 4)
    cv2.line(image, (250, 45), (250, 89), (20, 20, 20), 4)

    alpha = _ink_alpha(processor, image, mask)

    # Tramos libres de la linea eliminados
    assert alpha[88:93, 30:100].max() == 0
    assert alpha[88:93, 160:220].max() == 0
    # Bases tangentes de los trazos conservadas (la linea thickness=2 en y=90 ocupa y=89..91)
    assert alpha[88, 130] > 150
    assert alpha[88, 250] > 150


def test_form_stamp_entregado_isolates_nombre_signature_only():
    processor = _neural_processor()
    h, w = 340, 620
    image = np.full((h, w, 3), 248, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)
    simplex = cv2.FONT_HERSHEY_SIMPLEX
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Cabecera impresa del sello
    cv2.putText(image, "DISCOLMETS S.A.S.", (120, 35), simplex, 0.75, (30, 30, 30), 2)
    cv2.putText(image, "ENTREGADO EN DOMICILIO", (100, 68), simplex, 0.75, (30, 30, 30), 2)
    # Subrayado 1: Nombre
    cv2.putText(image, "Nombre:", (20, 118), simplex, 0.65, (30, 30, 30), 2)
    cv2.line(image, (125, 120), (590, 120), (30, 30, 30), 2)
    cv2.putText(image, "Alexandra Castano", (160, 112), script, 1.15, (15, 15, 15), 3)
    # Subrayados 2..5
    cv2.putText(image, "Documento de identidad:", (20, 165), simplex, 0.6, (30, 30, 30), 2)
    cv2.line(image, (320, 166), (590, 166), (30, 30, 30), 2)
    cv2.putText(image, "10306448", (360, 160), simplex, 0.7, (20, 20, 20), 2)
    cv2.line(image, (140, 210), (590, 210), (30, 30, 30), 2)
    cv2.line(image, (140, 255), (590, 255), (30, 30, 30), 2)
    cv2.putText(image, "ARL POSITIVA S.A.", (240, 250), simplex, 0.6, (30, 30, 30), 2)
    cv2.line(image, (240, 298), (590, 298), (30, 30, 30), 2)

    rgba, alpha = processor.crop_masked_rgba(image, mask, [0, 0, w, h], is_stamp=True)

    assert alpha.max() > 180
    # Solo debe aislar la banda de la firma, mucho mas baja que el sello completo (340px)
    assert rgba.shape[0] < 130


def test_form_stamp_recibi_conforme_isolates_firma_row_only():
    processor = _neural_processor()
    h, w = 360, 620
    image = np.full((h, w, 3), 248, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)
    simplex = cv2.FONT_HERSHEY_SIMPLEX
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    cv2.putText(image, "DISCOLMETS", (180, 35), simplex, 0.8, (30, 30, 30), 2)
    cv2.putText(image, "RECIBI CONFORME", (140, 68), simplex, 0.7, (30, 30, 30), 2)
    labels_txt = ["NOMBRE", "DOCUMENTO", "TELEFONO", "DIRECCION", "FIRMA"]
    for idx, lbl in enumerate(labels_txt):
        y = 115 + idx * 52
        cv2.putText(image, lbl, (15, y), simplex, 0.55, (30, 30, 30), 2)
        cv2.line(image, (105, y + 3), (480, y + 3), (30, 30, 30), 2)

    # Texto en otras filas y firma en la ultima fila (FIRMA)
    cv2.putText(image, "8337721", (140, 160), simplex, 0.7, (25, 25, 25), 2)
    cv2.putText(image, "Nicolas Echeverry", (130, 315), script, 1.1, (15, 15, 15), 3)

    rgba, alpha = processor.crop_masked_rgba(image, mask, [0, 0, w, h], is_stamp=True)

    assert alpha.max() > 180
    assert rgba.shape[0] < 130


def test_detached_side_printed_column_pruned():
    processor = _neural_processor()
    h, w = 150, 760
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Columna impresa ajena a la izquierda separada por gran hueco
    cv2.putText(image, "Obs:", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1)
    # Firma principal a la derecha
    cv2.putText(
        image, "Nidia Mallama", (280, 95), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.7, (15, 15, 15), 4
    )

    rgba, alpha = processor.crop_masked_rgba(image, mask, [0, 0, w, h], is_stamp=False)

    assert alpha.max() > 180
    # El ancho recortado debe corresponder a la firma (~450px), sin incluir Obs:
    assert rgba.shape[1] < 580


def test_neural_ink_separator_runs_and_preserves_handwriting_shape():
    sep = UNetInkSeparator(INK_MODEL)
    assert sep.is_available()

    h, w = 160, 480
    roi = np.full((h, w, 3), 248, dtype=np.uint8)
    cv2.putText(roi, "DISCOLMETS S.A.S.", (40, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
    cv2.line(roi, (20, 110), (460, 110), (40, 40, 40), 2)

    # Trazo manuscrito irregular cursivo
    xs = np.linspace(80, 380, 60)
    ys = 90 + np.sin(np.linspace(0, 8 * np.pi, len(xs))) * 22
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    for i in range(len(pts) - 1):
        cv2.line(roi, tuple(pts[i]), tuple(pts[i + 1]), (15, 15, 15), 3, cv2.LINE_AA)

    proc = _plain_processor()
    alpha_local, norm_dark, _ = proc._extract_local_ink(roi, np.full((h, w), 255, dtype=np.uint8))

    hw_alpha, ok = sep.predict_handwriting_mask(roi, alpha_local, norm_dark)
    assert ok is True
    assert hw_alpha is not None
    assert hw_alpha.shape == (h, w)
    assert int(np.count_nonzero(hw_alpha > 25)) > 150


def test_select_signature_row_from_handwriting_handles_both_layouts():
    sep = StampSeparator()
    simplex = cv2.FONT_HERSHEY_SIMPLEX
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Caso A: 2-3 filas manuscritas (ENTREGADO EN DOMICILIO) -> debe seleccionar la primera fila
    a3 = np.zeros((240, 420), dtype=np.uint8)
    cv2.putText(a3, "Juan Perez", (60, 55), script, 1.2, 255, 3)
    cv2.putText(a3, "10306448", (140, 125), simplex, 0.9, 255, 3)
    cv2.putText(a3, "32136144", (120, 195), simplex, 0.9, 255, 3)

    out3 = sep.select_signature_row_from_handwriting(a3)
    assert out3[20:75, :].sum() > 0
    assert out3[165:220, :].sum() == 0

    # Caso B: 4-5 filas manuscritas (RECIBI CONFORME) -> debe seleccionar la ultima fila (FIRMA)
    a5 = np.zeros((340, 420), dtype=np.uint8)
    for idx, txt in enumerate(["Juan Perez", "8337721", "3137454", "Calle 10", "Juan P."]):
        y = 45 + idx * 65
        cv2.putText(a5, txt, (60, y), simplex, 0.9, 255, 3)

    out5 = sep.select_signature_row_from_handwriting(a5)
    assert out5[270:330, :].sum() > 0
    assert out5[15:70, :].sum() == 0


def test_select_signature_row_handles_descender_bridge_between_rows():
    sep = StampSeparator()
    simplex = cv2.FONT_HERSHEY_SIMPLEX
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Layout A: 3 filas con un puente de descendente de 2px entre fila 1 y fila 2
    a3 = np.zeros((240, 420), dtype=np.uint8)
    cv2.putText(a3, "Alexandra Castano", (40, 55), script, 1.1, 255, 3)
    cv2.putText(a3, "1030644845", (150, 120), simplex, 0.85, 255, 3)
    cv2.putText(a3, "3213614444", (120, 185), simplex, 0.85, 255, 3)
    # Puente fino vertical de descendente entre fila 1 y fila 2
    cv2.line(a3, (220, 55), (220, 118), 255, 2)

    out3 = sep.select_signature_row_from_handwriting(a3)
    assert out3[20:70, :].sum() > 0
    assert out3[155:210, :].sum() == 0
    assert out3[95:135, :180].sum() == 0

    # Layout B: 5 filas apiladas con puente de descendente entre fila 4 y fila 5
    a5 = np.zeros((340, 440), dtype=np.uint8)
    for idx, txt in enumerate(["NICOLAS", "8337721", "3137454", "SERVIENTREGA", "NICOLAS E"]):
        y = 45 + idx * 62
        cv2.putText(a5, txt, (50, y), simplex, 0.85, 255, 3)
    cv2.line(a5, (140, 230), (140, 290), 255, 2)

    out5 = sep.select_signature_row_from_handwriting(a5)
    assert out5[265:320, :].sum() > 0
    assert out5[15:70, :].sum() == 0


def test_remove_residual_underlines_preserves_crossing_strokes():
    sep = StampSeparator()
    alpha = np.zeros((140, 420), dtype=np.uint8)
    cv2.line(alpha, (20, 80), (400, 80), 255, 2)
    cv2.line(alpha, (120, 35), (120, 115), 255, 4)
    cv2.line(alpha, (260, 35), (260, 115), 255, 4)

    cleaned = sep._remove_residual_underlines(alpha)
    assert cleaned[78:83, 40:95].max() == 0
    assert cleaned[78:83, 150:230].max() == 0
    assert cleaned[80, 120] > 200
    assert cleaned[80, 260] > 200


def test_stamp_preserves_right_overflow_beyond_polygon():
    processor = _plain_processor()
    h, w = 220, 620
    image = np.full((h, w, 3), 250, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # El poligono de YOLO termina en x=410, pero la firma desborda hasta ~x=455
    cv2.rectangle(mask, (40, 30), (410, 190), 255, -1)
    cv2.putText(
        image, "Juan Hernandez", (85, 115), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.65, (15, 15, 15), 3
    )

    rgba, alpha = processor.crop_masked_rgba(image, mask, [40, 30, 370, 160], is_stamp=True)
    assert alpha.max() > 180
    # El ancho recortado debe conservar la parte derecha desbordada (> 345px de firma)
    assert rgba.shape[1] >= 345


def test_detect_stamp_signature_band_classifies_layout_a_and_b():
    sep = StampSeparator()

    # Layout A: primera linea en ~0.37*h y segunda linea desplazada a la derecha
    a_mask = np.zeros((380, 720), dtype=np.uint8)
    cv2.line(a_mask, (180, 140), (610, 140), 255, 2)
    cv2.line(a_mask, (440, 172), (610, 172), 255, 2)
    cv2.line(a_mask, (190, 202), (610, 202), 255, 2)

    res_a = sep._detect_stamp_signature_band(a_mask)
    assert res_a is not None
    assert res_a[0] == "layout_a"
    assert res_a[3] in (139, 140, 141)
    assert res_a[1] < 130 and res_a[2] >= 145

    # Layout B: >= 4 lineas interiores alineadas a la izquierda
    b_mask = np.zeros((390, 780), dtype=np.uint8)
    for idx, y in enumerate([180, 212, 243, 278, 310]):
        x0 = 190 if idx != 1 else 210
        cv2.line(b_mask, (x0, y), (560, y), 255, 2)

    res_b = sep._detect_stamp_signature_band(b_mask)
    assert res_b is not None
    assert res_b[0] == "layout_b"
    assert res_b[1] >= 278
    assert res_b[3] in (309, 310, 311)
    assert res_b[4] > 0


def test_erase_baseline_underline_preserves_crossings():
    sep = StampSeparator()
    alpha = np.zeros((120, 360), dtype=np.uint8)
    # Linea base en y=80
    cv2.line(alpha, (20, 80), (340, 80), 255, 2)
    # Trazos manuscritos que cruzan o descansan sobre y=80
    cv2.line(alpha, (110, 45), (110, 95), 255, 4)
    cv2.line(alpha, (230, 50), (230, 79), 255, 4)

    cleaned = sep._erase_baseline_underline(alpha, 80)
    assert cleaned[78:83, 35:85].max() == 0
    assert cleaned[78:83, 140:200].max() == 0
    assert cleaned[80, 110] > 200
    assert cleaned[79, 230] > 200


def test_trim_cell_guidelines_preserves_signature_crossing_top_line():
    processor = _neural_processor()
    roi = np.full((150, 420, 3), 255, dtype=np.uint8)
    mask_roi = np.full((150, 420), 255, dtype=np.uint8)

    # Linea horizontal en y=18
    cv2.line(roi, (10, 18), (410, 18), (20, 20, 20), 2)
    # Firma cruzando por encima de y=18 (y=5..40) y numeros abajo
    cv2.putText(
        roi, "Martha Combariza", (50, 34), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.95, (15, 15, 15), 3
    )
    cv2.putText(roi, "52285535", (70, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 2)

    trimmed_roi, trimmed_mask = processor._trim_cell_guidelines(roi, mask_roi)
    assert trimmed_roi.shape[0] >= 145
    assert trimmed_mask[10:25, 60:220].min() == 255


def test_isolate_table_column_does_not_split_tall_vertical_letter():
    processor = _neural_processor()
    roi = np.full((130, 520, 3), 255, dtype=np.uint8)
    mask_roi = np.full((130, 520), 255, dtype=np.uint8)
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Firma con asta vertical alta ('l') en el centro y texto a ambos lados
    cv2.putText(roi, "Wilson", (35, 85), script, 1.4, (15, 15, 15), 3)
    cv2.line(roi, (115, 15), (115, 105), (15, 15, 15), 4)
    cv2.putText(roi, "alvarez", (240, 85), script, 1.4, (15, 15, 15), 3)

    out_roi, _ = processor._isolate_table_column(roi, mask_roi)
    assert out_roi.shape[1] >= 480


def test_filter_form_artifacts_preserves_second_handwritten_line_near_bottom():
    processor = _neural_processor()
    h, w = 190, 260
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Dos renglones manuscritos grandes ('Vigilante / Palacios') llegando hasta abajo
    cv2.putText(alpha, "Vigilante", (20, 75), script, 1.25, 255, 3)
    cv2.putText(alpha, "Palacios", (40, 165), script, 1.25, 255, 3)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    assert cleaned[130:175, 40:210].sum() > 0


def test_build_mask_unions_polygon_with_bbox_to_prevent_top_amputation():
    processor = _neural_processor()
    # Poligono que empieza 20px por debajo del bbox superior (y=120)
    det = DetectionCandidate(
        "Firma",
        0.9,
        BoundingBox(50, 100, 300, 120),
        polygon=((55.0, 120.0), (345.0, 120.0), (345.0, 220.0), (55.0, 220.0)),
    )
    mask = processor.build_mask((300, 450), det)
    # El borde superior del bbox (y=102..115) debe permanecer cubierto
    assert mask[105, 200] == 255
    assert mask[215, 200] == 255


def test_detect_stamp_signature_band_layout_a_preserves_left_start_when_l0_starts_late():
    sep = StampSeparator()
    h, w = 380, 740
    a_mask = np.zeros((h, w), dtype=np.uint8)
    # l0 empieza tarde en 0.42*w (firma cubre el inicio), pero l2 empieza en 0.25*w
    cv2.line(a_mask, (int(w * 0.42), 140), (int(w * 0.85), 140), 255, 2)
    cv2.line(a_mask, (int(w * 0.60), 172), (int(w * 0.85), 172), 255, 2)
    cv2.line(a_mask, (int(w * 0.25), 204), (int(w * 0.85), 204), 255, 2)

    res = sep._detect_stamp_signature_band(a_mask)
    assert res is not None
    assert res[0] == "layout_a"
    # x_min debe basarse en min_interior_x0 (~0.25*w), nunca en l0[1] (0.42*w)
    assert res[4] <= int(w * 0.26)


def test_isolate_table_column_trims_printed_left_column_past_042w():
    processor = _plain_processor()
    h, w = 230, 1200
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_roi = np.full((h, w), 255, dtype=np.uint8)
    simplex = cv2.FONT_HERSHEY_SIMPLEX

    # Divisor vertical en x=530 (~0.44 * w) y lineas horizontales internas en columna izquierda
    cv2.line(roi, (530, 5), (530, h - 5), (15, 15, 15), 3)
    cv2.line(roi, (10, 85), (525, 85), (25, 25, 25), 2)
    cv2.putText(roi, "Observaciones: 1/3", (20, 45), simplex, 0.55, (20, 20, 20), 1)
    cv2.putText(roi, "MARIA JOSE POLANIA", (45, 135), simplex, 0.65, (20, 20, 20), 2)
    cv2.putText(roi, "Funcionario", (110, 185), simplex, 0.65, (20, 20, 20), 2)

    # Firma manuscrita grande a la derecha del divisor
    cv2.putText(
        roi, "Mireya Penalosa", (560, 145), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.0, (15, 15, 15), 4
    )

    out_roi, _ = processor._isolate_table_column(roi, mask_roi)
    assert out_roi.shape[1] < 700
    assert out_roi.shape[1] >= 550


def test_filter_form_artifacts_removes_mid_lower_footer_preserving_descenders():
    processor = _plain_processor()
    h, w = 240, 720
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Firma arriba y trazos con descendentes por debajo del pie impreso (y ~ 0.68*h)
    cv2.putText(alpha, "Firma Principal", (60, 105), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, 255, 4)
    cv2.line(alpha, (260, 125), (260, 225), 255, 4)
    cv2.putText(
        alpha, "Nombre quien recibe - 769091", (45, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.58, 255, 1
    )

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    assert cleaned[158:180, 40:200].sum() == 0
    assert cleaned[200:225, 255:265].sum() > 0


def test_isolate_table_column_preserves_initial_tall_letter_y():
    processor = _plain_processor()
    h, w = 120, 640
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_roi = np.full((h, w), 255, dtype=np.uint8)
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Trazo vertical de 'Y' inicial en x=80 (~0.125*w) con letras manuscritas a la izquierda
    cv2.line(roi, (80, 15), (80, 75), (15, 15, 15), 4)
    cv2.putText(roi, "Y", (28, 72), script, 1.5, (15, 15, 15), 4)
    cv2.putText(roi, "amit castillo", (110, 72), script, 1.5, (15, 15, 15), 4)

    out_roi, _ = processor._isolate_table_column(roi, mask_roi)
    assert out_roi.shape[1] >= 620


def test_filter_form_artifacts_removes_tall_footer_capitals_nbqtl():
    processor = _plain_processor()
    h, w = 180, 820
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Firma principal arriba
    cv2.putText(alpha, "Raul Cepeda", (80, 75), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.5, 255, 4)
    # Pie impreso con mayusculas/ascendentes altas (~24px) en ~0.82*h
    cv2.putText(
        alpha, "Nombre quien recibe ---- Tel", (240, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.78, 255, 2
    )

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    assert cleaned[130:162, 230:650].sum() == 0
    assert cleaned[30:90, 80:350].sum() > 0


def test_remove_outer_vertical_border_bars_removes_slanted_right_bar():
    processor = _plain_processor()
    h, w = 95, 250
    alpha = np.zeros((h, w), dtype=np.uint8)

    # Firma con varios componentes conectados (>= 6 en total)
    for idx, x0 in enumerate([20, 48, 76, 104, 132, 160]):
        cv2.putText(alpha, str(idx), (x0, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 3)

    # Barra vertical inclinada ~4 grados separada a la derecha (w ~ 8..10, h ~ 77)
    cv2.line(alpha, (232, 8), (225, 85), 255, 2)

    cleaned = processor._remove_outer_vertical_border_bars(alpha)
    assert cleaned[:, 218:].sum() == 0
    assert cleaned[:, 20:180].sum() > 0


def test_filter_form_artifacts_preserves_small_handwritten_lowercase_row():
    processor = _plain_processor()
    h, w = 120, 450
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    simplex = cv2.FONT_HERSHEY_SIMPLEX
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Numeros arriba y nombre en el segundo renglon con iniciales altas y minusculas pequenas
    cv2.putText(alpha, "16226082", (105, 42), script, 1.15, 255, 3)
    cv2.putText(alpha, "N", (20, 92), script, 1.5, 255, 3)
    cv2.putText(alpha, "estor", (65, 84), simplex, 0.72, 255, 2)
    cv2.putText(alpha, "P", (215, 95), script, 1.6, 255, 3)
    cv2.putText(alpha, "atino", (265, 84), simplex, 0.72, 255, 2)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    # Todas las letras minusculas manuscritas ("estor" y "atino") deben conservarse intactas
    assert int(np.count_nonzero(cleaned[62:92, 65:185] > 25)) > 150
    assert int(np.count_nonzero(cleaned[62:92, 265:380] > 25)) > 150


def test_filter_form_artifacts_cropped_footer_tops_do_not_erase_signature_above():
    processor = _plain_processor()
    h, w = 119, 520
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Firma justo encima del borde cortado del pie (letras con cy ~ 84..86)
    cv2.putText(alpha, "narly Arias", (40, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)
    # Cabecitas muy cortadas (ch ~ 6..7) del pie impreso en y=102..108
    for idx in range(18):
        x0 = 60 + idx * 20
        cv2.rectangle(alpha, (x0, 102), (x0 + 10, 108), 255, -1)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    assert cleaned[101:110, 50:430].sum() == 0
    assert int(np.count_nonzero(cleaned[68:95, 130:230] > 25)) > 120


def test_crop_masked_rgba_rescues_glyph_crossing_left_mask_border():
    processor = _plain_processor()
    h, w = 140, 480
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Mascara de deteccion empieza en x=79, cortando por la mitad la inicial 'n' (x=70..87)
    mask[35:115, 79:400] = 255
    cv2.putText(image, "narly Arias", (68, 96), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)

    rgba, alpha = processor.crop_masked_rgba(image, mask, [79, 35, 321, 80], is_stamp=False)
    assert alpha.max() > 180
    ax = np.where(alpha > 0)[1]
    ink_width = int(ax.max() - ax.min() + 1)
    # Con rescate del trazo que cruza x=79, el ancho util cubre los ~173px de 'narly Arias'
    assert ink_width >= 170
    assert rgba.shape[1] >= 185


def test_remove_outer_vertical_border_bars_preserves_second_leading_digit_one():
    processor = _plain_processor()
    h, w = 70, 320
    alpha = np.zeros((h, w), dtype=np.uint8)

    # Dos unos inclinados iniciales ('11') seguidos de '93510': el segundo '1' esta dentro de
    # edge_tol pero NO es borde externo
    cv2.line(alpha, (24, 15), (27, 43), 255, 2)
    cv2.line(alpha, (41, 15), (44, 44), 255, 2)
    cv2.putText(alpha, "93510", (66, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 3)

    cleaned = processor._remove_outer_vertical_border_bars(alpha)
    assert cleaned[12:46, 20:32].sum() > 0
    assert cleaned[12:46, 37:50].sum() > 0


def test_filter_form_artifacts_preserves_small_strokes_above_detected_footer_band():
    processor = _plain_processor()
    h, w = 148, 444
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Firma de 2 renglones: cedula arriba y nombre abajo con barra/trazo compacto en y=110
    cv2.putText(alpha, "1193518510", (70, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    cv2.rectangle(alpha, (44, 110), (56, 118), 255, -1)  # trazo interno de 'E'
    cv2.rectangle(alpha, (76, 112), (82, 122), 255, -1)  # trazo vertical de 'i'

    # Pie impreso recortado abajo en y=131..138 -> footer_band ~ (126, 142)
    for idx in range(18):
        x0 = 40 + idx * 20
        cv2.rectangle(alpha, (x0, 131), (x0 + 9, 137), 255, -1)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    assert cleaned[129:140, 35:410].sum() == 0
    assert cleaned[109:120, 43:57].sum() > 0
    assert cleaned[111:123, 75:83].sum() > 0


def test_filter_form_artifacts_preserves_signature_strokes_strictly_above_printed_footer_top():
    processor = _plain_processor()
    h, w = 150, 445
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Trazos del digito '4' arriba del pie (y=94..110, por encima de min_y_top=117)
    cv2.rectangle(alpha, (61, 94), (66, 110), 255, -1)
    cv2.rectangle(alpha, (46, 105), (60, 110), 255, -1)

    # Fila impresa de altura 17px en y=117..134
    for idx in range(14):
        x0 = 50 + idx * 18
        cv2.rectangle(alpha, (x0, 117), (x0 + 11, 134), 255, -1)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    assert cleaned[116:136, 45:310].sum() == 0
    assert cleaned[93:111, 45:67].sum() > 0


def test_remove_table_lines_does_not_leave_floating_dashes_above_detached_signature():
    processor = _plain_processor()
    h, w = 90, 360
    alpha = np.zeros((h, w), dtype=np.uint8)

    # Linea horizontal superior de celda en y=13..14 (2px)
    alpha[13:15, 10:350] = 255
    # Firma separada 2px mas abajo (desde y=17), dejando y=15..16 totalmente vacio
    cv2.putText(alpha, "Adela Parra", (40, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 255, 2)

    cleaned = processor._remove_table_lines_preserving_crossings(alpha)
    assert cleaned[12:16, :].sum() == 0
    assert cleaned[17:50, 35:250].sum() > 0


def test_filter_form_artifacts_removes_printed_header_row_preserving_signature_below():
    processor = _plain_processor()
    h, w = 145, 680
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Fila impresa en el encabezado (~20px de alto, como 'Persona que Recibe JOVEN OTALORA')
    for idx in range(28):
        x0 = 32 + idx * 22
        cv2.rectangle(alpha, (x0, 21), (x0 + 14, 41), 255, -1)

    # Travesano superior y trazos manuscritos de la firma justo debajo (y=52..115)
    cv2.rectangle(alpha, (270, 52), (304, 65), 255, -1)
    cv2.putText(
        alpha, "Alba Luz Joven O", (45, 98), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.35, 255, 3
    )

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False)
    assert cleaned[18:45, 28:660].sum() == 0
    assert cleaned[52:65, 270:304].sum() > 0
    assert cleaned[68:115, 40:420].sum() > 0


def test_filter_form_artifacts_removes_gapped_printed_header_in_moments():
    processor = _plain_processor()
    h, w = 135, 603
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Dos bloques impresos perfectamente alineados separados por un hueco horizontal (~185 px)
    for idx in range(15):
        x0 = 8 + idx * 16
        cv2.rectangle(alpha, (x0, 12), (x0 + 13, 30), 255, -1)
    for idx in range(7):
        x0 = 434 + idx * 19
        cv2.rectangle(alpha, (x0, 10), (x0 + 15, 30), 255, -1)
    # Punto de una 'i' sobre la etiqueta izquierda (debe borrarse junto con el encabezado)
    cv2.rectangle(alpha, (211, 8), (215, 12), 255, -1)

    # Firma manuscrita debajo del encabezado
    cv2.putText(
        alpha, "Firma Prueba", (40, 82), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.3, 255, 3
    )

    cleaned_moments = processor._filter_form_artifacts(
        alpha, roi, is_stamp=False, allow_header_strip=True
    )
    assert cleaned_moments[0:36, :].sum() == 0
    assert cleaned_moments[45:110, 35:380].sum() > 0

    cleaned_entrega = processor._filter_form_artifacts(
        alpha, roi, is_stamp=False, allow_header_strip=False
    )
    assert cleaned_entrega[8:31, :].sum() == alpha[8:31, :].sum()


def test_filter_form_artifacts_removes_wide_tracked_header_and_bottom_left_label_in_moments():
    processor = _plain_processor()
    h, w = 142, 875
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Encabezado ancho con tope/base fijos y un par de glifos unidos (fuente CID rota)
    cv2.rectangle(alpha, (28, 9), (88, 30), 255, 1)
    for idx in range(28):
        x0 = 94 + idx * 27
        if x0 + 20 >= w:
            break
        gh = 20 if idx % 6 else 25
        cv2.rectangle(alpha, (x0, 9), (x0 + 19, 9 + gh), 255, 1)

    # Etiqueta impresa aislada en esquina inferior izquierda (tipo 'Firma')
    for idx in range(5):
        x0 = 19 + idx * 22
        cv2.rectangle(alpha, (x0, 110), (x0 + 16, 130), 255, 1)

    # Firma manuscrita principal en el centro-derecha
    cv2.putText(
        alpha, "Firma Prueba", (220, 102), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.0, 255, 4
    )

    cleaned_moments = processor._filter_form_artifacts(
        alpha, roi, is_stamp=False, allow_header_strip=True
    )
    assert cleaned_moments[0:36, :].sum() == 0
    assert cleaned_moments[105:135, 0:150].sum() == 0
    assert cleaned_moments[45:125, 210:760].sum() > 0

    # En Acta de Entrega (allow_header_strip=False) no se activa la poda de encabezado ni esquina
    cleaned_entrega = processor._filter_form_artifacts(
        alpha, roi, is_stamp=False, allow_header_strip=False
    )
    assert cleaned_entrega[9:30, 28:88].sum() == alpha[9:30, 28:88].sum()
    assert cleaned_entrega[110:130, 19:130].sum() == alpha[110:130, 19:130].sum()


def test_filter_form_artifacts_preserves_handwritten_top_row_on_entrega_and_uneven_baselines():
    processor = _plain_processor()
    h, w = 115, 420
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Renglon superior manuscrito ('to Vaca Fonseca') con ligera variacion de altura/linea base
    for idx in range(15):
        x0 = 110 + idx * 19
        y0 = 10 + (idx % 4) * 3
        gh = 15 + (idx % 3) * 3
        cv2.rectangle(alpha, (x0, y0), (x0 + 12, y0 + gh), 255, -1)
    cv2.putText(alpha, "cc 429 6708", (110, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)
    cv2.putText(alpha, "Junio 10 2026", (120, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)

    cleaned_moments = processor._filter_form_artifacts(
        alpha, roi, is_stamp=False, allow_header_strip=True
    )
    assert cleaned_moments[8:38, 105:400].sum() > 0

    # Con allow_header_strip=False (Acta de Entrega) una fila perfectamente alineada se conserva
    strict_top = np.zeros((130, 520), dtype=np.uint8)
    for idx in range(18):
        x0 = 20 + idx * 24
        cv2.rectangle(strict_top, (x0, 18), (x0 + 14, 38), 255, -1)
    cleaned_entrega = processor._filter_form_artifacts(
        strict_top,
        np.full((130, 520, 3), 255, dtype=np.uint8),
        is_stamp=False,
        allow_header_strip=False,
    )
    assert cleaned_entrega[18:38, 20:460].sum() == strict_top[18:38, 20:460].sum()


def test_tilted_table_line_and_tilted_closeup_footer_removed_preserving_crossings():
    processor = _plain_processor()
    h, w = 210, 900
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Linea horizontal inclinada ~5 grados atravesando parte superior + trazo que la cruza
    cv2.line(alpha, (460, 28), (840, 61), 255, 2)
    cv2.line(alpha, (620, 12), (620, 82), 255, 4)

    # Firma manuscrita principal grande (y=70..150)
    cv2.putText(
        alpha, "Yeny Silva R 40042595", (40, 130), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.8, 255, 4
    )

    # Pie impreso de camara cercano (h=22px, pendiente ~1.2 grados de y=170 a y=184)
    for idx in range(28):
        x0 = 40 + idx * 26
        y0 = 170 + int(round(idx * 0.5))
        cv2.rectangle(alpha, (x0, y0), (x0 + 14, y0 + 22), 255, -1)

    no_lines = processor._remove_table_lines_preserving_crossings(alpha)
    assert no_lines[25:42, 490:560].max() == 0
    assert no_lines[42, 620] > 200

    cleaned = processor._filter_form_artifacts(
        no_lines, roi, is_stamp=False, allow_header_strip=False
    )
    assert cleaned[168:208, 35:790].sum() == 0
    assert cleaned[80:155, 40:780].sum() > 0


def test_corner_monochrome_stamp_removed_without_harming_signature_below():
    processor = _plain_processor()
    h, w = 208, 920
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Sello medico monocromatico apilado en 3 micro-filas en esquina superior derecha
    for row_y in (6, 32, 58):
        for idx in range(7):
            x0 = 560 + idx * 36
            cv2.rectangle(alpha, (x0, row_y), (x0 + 18, row_y + 18), 255, -1)

    # Firma principal a la izquierda y cedula manuscrita grande justo debajo del sello
    cv2.putText(alpha, "Yeny Silva", (45, 128), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.9, 255, 4)
    cv2.putText(alpha, "40042595", (505, 134), cv2.FONT_HERSHEY_SIMPLEX, 1.45, 255, 4)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False, allow_header_strip=False)
    assert cleaned[0:78, 550:860].sum() == 0
    assert cleaned[84:145, 500:760].sum() > 0
    assert cleaned[75:145, 40:420].sum() > 0


def test_stamp_separator_handles_tilted_underlines_in_layout_b():
    sep = StampSeparator()
    h, w = 390, 780
    tilted_mask = np.zeros((h, w), dtype=np.uint8)
    # 5 subrayados inclinados ~3 grados hacia abajo a la derecha
    for y0 in [160, 195, 230, 265, 300]:
        cv2.line(tilted_mask, (180, y0), (580, y0 + 20), 255, 2)

    band = sep._detect_stamp_signature_band(tilted_mask)
    assert band is not None
    assert band[0] == "layout_b"

    # Tambien verificar eliminacion de subrayado inclinado preservando trazo vertical que cruza
    cross_mask = np.zeros((160, 420), dtype=np.uint8)
    cv2.line(cross_mask, (20, 75), (400, 95), 255, 2)
    cv2.line(cross_mask, (210, 35), (210, 130), 255, 4)
    cleaned = sep._remove_residual_underlines(cross_mask)
    assert cleaned[70:85, 50:120].max() == 0
    assert cleaned[85, 210] > 200


def test_remove_table_lines_preserves_sweeping_horizontal_cursive_loops():
    processor = _plain_processor()
    h, w = 115, 540
    alpha = np.zeros((h, w), dtype=np.uint8)

    # Lazos cursivos largos y poco inclinados (~4 grados) similares a rubricas alargadas
    cv2.ellipse(alpha, (270, 62), (210, 22), 2.5, 0, 360, 255, 2)
    cv2.ellipse(alpha, (250, 74), (170, 14), -2.0, 0, 360, 255, 2)
    raw_px = int(np.count_nonzero(alpha > 25))

    cleaned = processor._remove_table_lines_preserving_crossings(alpha)
    kept_px = int(np.count_nonzero(cleaned > 25))
    assert kept_px >= int(raw_px * 0.90)


def test_remove_table_lines_preserves_compact_interior_horizontal_swirls():
    processor = _plain_processor()
    h, w = 120, 270
    alpha = np.zeros((h, w), dtype=np.uint8)

    # Tres trazos horizontales interiores (41%-48% del ancho, sin tocar bordes)
    # similares a una rubrica cursiva que cruza trazos verticales
    cv2.line(alpha, (80, 30), (190, 30), 255, 3)
    cv2.line(alpha, (52, 46), (170, 44), 255, 3)
    cv2.line(alpha, (47, 58), (176, 58), 255, 3)
    cv2.line(alpha, (100, 15), (94, 95), 255, 3)
    cv2.line(alpha, (145, 18), (150, 92), 255, 3)
    raw_px = int(np.count_nonzero(alpha > 25))

    h_mask, _ = processor._detect_horizontal_table_mask((alpha > 25).astype(np.uint8) * 255)
    assert int(np.count_nonzero(h_mask)) == 0
    cleaned = processor._remove_table_lines_preserving_crossings(alpha)
    assert int(np.count_nonzero(cleaned > 25)) == raw_px


def test_remove_table_lines_strips_tilted_split_top_border_preserving_signature():
    processor = _plain_processor()
    h, w = 118, 326
    alpha = np.zeros((h, w), dtype=np.uint8)

    # Borde superior delgado e inclinado (~1.4 grados) partido en dos tramos cortos
    cv2.line(alpha, (15, 7), (144, 10), 255, 1)
    cv2.line(alpha, (172, 11), (285, 13), 255, 1)

    # Fecha y firma debajo del borde superior
    cv2.putText(alpha, "14/12/2026", (58, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)
    cv2.putText(alpha, "Gloria Vasquez", (28, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)

    cleaned = processor._remove_table_lines_preserving_crossings(alpha)
    assert np.count_nonzero(cleaned[:16, :] > 25) == 0
    assert np.count_nonzero(cleaned[22:, :] > 25) >= 800


def test_isolate_table_column_preserves_cursive_signature_with_vertical_flourish():
    processor = _plain_processor()
    h, w = 130, 440
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    # Trazo vertical largo de letra inicial cursiva en x=150 + palabra cursiva ancha a la derecha
    cv2.line(roi, (150, 22), (150, 105), (20, 20, 20), 3)
    cv2.putText(roi, "Ana", (35, 82), script, 1.35, (20, 20, 20), 3)
    cv2.putText(roi, "Lucia Heredia", (160, 82), script, 1.35, (20, 20, 20), 3)

    out_roi, _ = processor._isolate_table_column(roi, mask)
    assert out_roi.shape[1] == w


def test_filter_form_artifacts_preserves_handwritten_bottom_digits_without_printed_footer():
    processor = _plain_processor()
    h, w = 126, 540
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    cv2.putText(
        alpha, "Alexandra Quiroga", (35, 58), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.25, 255, 3
    )
    # Digitos manuscritos (alto ~18px) en el borde inferior sin pie impreso debajo
    cv2.putText(alpha, "40405", (45, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 255, 2)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False, allow_header_strip=False)
    assert int(np.count_nonzero(cleaned[92:118, 40:175] > 25)) >= 200


def test_filter_form_artifacts_removes_printed_footer_even_with_small_run_gap():
    processor = _plain_processor()
    h, w = 142, 640
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    cv2.putText(alpha, "Cecilia Viveros", (80, 72), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, 255, 4)
    # Pie impreso con 19 caracteres uniformes (h=13) divididos por un hueco en medio
    xs = [30 + i * 24 for i in range(9)] + [290 + i * 24 for i in range(10)]
    for x0 in xs:
        cv2.rectangle(alpha, (x0, 105), (x0 + 13, 118), 255, -1)

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False, allow_header_strip=False)
    assert cleaned[103:121, 25:535].sum() == 0
    assert int(np.count_nonzero(cleaned[30:88, 75:450] > 25)) > 500


def test_filter_form_artifacts_removes_clipped_bottom_edge_arches_inside_padded_roi():
    processor = _plain_processor()
    h, w = 121, 236
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    # Firma + cedula (y=12..100) dentro de un ROI con margen inferior de 8 px
    cv2.putText(alpha, "Firma Test", (14, 42), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, 255, 2)
    cv2.putText(alpha, "1234567", (48, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)
    # Dos topes decapitados de texto impreso en el borde inferior de la tinta (y=108..113)
    cv2.ellipse(alpha, (113, 113), (6, 4), 0, 180, 360, 255, 2)
    cv2.ellipse(alpha, (171, 113), (7, 4), 0, 180, 360, 255, 2)
    alpha[113:, :] = 0

    cleaned = processor._filter_form_artifacts(alpha, roi, is_stamp=False, allow_header_strip=False)
    assert cleaned[105:, :].sum() == 0
    assert int(np.count_nonzero(cleaned[10:102, :] > 25)) > 500


def test_extract_dispatches_stamp_class_and_returns_ink_crop():
    processor = _plain_processor()
    image = np.full((200, 400, 3), 255, dtype=np.uint8)
    cv2.putText(
        image, "Juan Perez", (60, 120), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, (15, 15, 15), 3
    )

    for class_name in ("Firma", "Sello"):
        det = DetectionCandidate(class_name, 0.9, BoundingBox(20, 40, 360, 140))
        crop = processor.extract(image, det, allow_header_strip=True)
        assert isinstance(crop, InkCrop)
        assert crop.rgba.ndim == 3 and crop.rgba.shape[2] == 4
        assert crop.alpha.shape == crop.rgba.shape[:2]
        assert crop.alpha.max() > 0


def test_extract_on_blank_page_returns_empty_alpha():
    processor = _plain_processor()
    blank = np.full((240, 480, 3), 255, dtype=np.uint8)
    det = DetectionCandidate("Firma", 0.9, BoundingBox(40, 40, 260, 100))

    crop = processor.extract(blank, det, allow_header_strip=False)

    assert int(np.count_nonzero(crop.alpha > 25)) == 0


def test_extract_local_ink_drops_clipped_mask_edge_stubs_and_preserves_signature():
    roi = np.full((130, 360, 3), 255, dtype=np.uint8)
    mask_roi = np.zeros((130, 360), dtype=np.uint8)
    mask_roi[10:105, 10:250] = 255
    mask_roi[10:120, 250:350] = 255

    cv2.putText(roi, "Firma Test", (30, 72), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.8, (15, 15, 15), 3)
    for x in range(40, 220, 24):
        cv2.rectangle(roi, (x, 102), (x + 10, 126), (15, 15, 15), -1)

    alpha, _, _ = _plain_processor()._extract_local_ink(roi, mask_roi, rescue_border_glyphs=True)

    assert int(np.count_nonzero(alpha[25:86, :] > 25)) > 200
    assert int(np.count_nonzero(alpha[100:110, :] > 25)) == 0


def test_crop_masked_rgba_rescues_left_truncated_word_stopping_at_cell_divider():
    image = np.full((220, 900, 3), 255, dtype=np.uint8)
    # Divisor vertical de celda en x=180 y texto ajeno en la columna izquierda
    cv2.line(image, (180, 30), (180, 190), (20, 20, 20), 2)
    cv2.putText(image, "Funcionario", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    # Firma manuscrita dentro de la celda (x=205..680); el bbox de YOLO inicia tarde en x=290
    cv2.putText(
        image, "Firma Prueba", (205, 125), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.8, (15, 15, 15), 3
    )

    mask = np.zeros((220, 900), dtype=np.uint8)
    mask[55:155, 290:710] = 255

    rgba, alpha = _plain_processor().crop_masked_rgba(image, mask, [290, 55, 420, 100])

    assert rgba.shape[:2] == alpha.shape
    assert 275 < rgba.shape[1] < 360


def test_expand_bbox_horizontally_in_cell_ignores_printed_footer_and_distant_text():
    processor = _plain_processor()
    image = np.full((180, 700, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Firma", (260, 90), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, (15, 15, 15), 3)
    # Bloque lejano (hueco > 60 px)
    cv2.putText(image, "ABC", (80, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)
    # Pie impreso al fondo de la celda
    cv2.putText(
        image, "Nombre quien recibe:", (190, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1
    )

    mask = np.zeros((180, 700), dtype=np.uint8)
    raw_bbox = [240, 40, 220, 120]
    mask[40:160, 240:460] = 255

    new_bbox, new_mask = processor._expand_bbox_horizontally_in_cell(image, mask, raw_bbox)

    assert new_bbox == raw_bbox
    assert np.array_equal(new_mask, mask)


def test_remove_table_lines_clears_broken_tilted_outer_top_border():
    alpha = np.zeros((150, 780), dtype=np.uint8)
    # Linea superior rota y levemente inclinada en dos tramos
    alpha[9:12, 8:98] = 220
    cv2.line(alpha, (270, 10), (760, 18), 220, 4)
    # Trazo manuscrito en la zona central
    cv2.putText(alpha, "Firma Real", (160, 92), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.5, 255, 3)

    cleaned = MaskProcessor._remove_table_lines_preserving_crossings(alpha)

    assert int(np.count_nonzero(cleaned[:25, :] > 25)) < 20
    assert int(np.count_nonzero(cleaned[45:115, :] > 25)) > 300


def test_filter_form_artifacts_drops_merged_short_footer_word_next_to_footer_band():
    processor = _plain_processor()
    h, w = 160, 760
    alpha = np.zeros((h, w), dtype=np.uint8)
    roi = np.full((h, w, 3), 255, dtype=np.uint8)

    cv2.putText(alpha, "Firma Real", (100, 95), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.4, 255, 4)
    # Pie impreso a la derecha para establecer footer_band + palabra corta fusionada a la izquierda
    cv2.putText(alpha, "quien recibe:", (340, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
    cv2.rectangle(alpha, (130, 130), (181, 144), 255, -1)
    alpha[132:143, 134:177] = 0  # area ~307 px (<= 450), 52x15

    cleaned = processor._filter_form_artifacts(alpha, roi, allow_header_strip=False)

    assert int(np.count_nonzero(cleaned[125:155, 120:190] > 25)) == 0
    assert int(np.count_nonzero(cleaned[40:105, 100:500] > 25)) > 400


def test_expand_bbox_horizontally_stops_at_tilted_and_edge_cell_dividers():
    processor = _plain_processor()
    image = np.full((180, 960, 3), 255, dtype=np.uint8)
    # Divisores verticales levemente inclinados (|): izquierdo justo dentro del borde del bbox
    cv2.line(image, (246, 20), (242, 160), (20, 20, 20), 2)
    cv2.line(image, (720, 20), (724, 160), (20, 20, 20), 2)
    # Texto ajeno en columnas vecinas
    cv2.putText(image, "Observacion", (60, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(image, "Vlr", (755, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    # Firma dentro de la celda
    cv2.putText(
        image, "Carlos Ruiz", (265, 105), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.5, (15, 15, 15), 3
    )

    mask = np.zeros((180, 960), dtype=np.uint8)
    raw_bbox = [240, 25, 420, 130]
    mask[25:155, 240:660] = 255

    new_bbox, new_mask = processor._expand_bbox_horizontally_in_cell(image, mask, raw_bbox)

    assert new_bbox[0] >= 240
    assert new_bbox[0] + new_bbox[2] <= 720
    assert int(np.count_nonzero(new_mask[:, :235])) == 0
    assert int(np.count_nonzero(new_mask[:, 725:])) == 0


def test_isolate_table_column_preserves_signature_with_mid_height_vertical_strokes():
    processor = _plain_processor()
    h, w = 130, 680
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_roi = np.full((h, w), 255, dtype=np.uint8)
    script = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

    cv2.putText(roi, "Ana Maria", (30, 85), script, 1.4, (15, 15, 15), 3)
    # Astas verticales de ~60 px (~46% de h), por debajo del umbral real de divisor de tabla (65%)
    cv2.line(roi, (200, 22), (200, 82), (15, 15, 15), 3)
    cv2.putText(roi, "Gomez", (235, 85), script, 1.4, (15, 15, 15), 3)
    cv2.line(roi, (520, 22), (520, 82), (15, 15, 15), 3)

    out_roi, _ = processor._isolate_table_column(roi, mask_roi)

    assert out_roi.shape[1] == w


def test_cell_wall_limits_blocks_straight_wall_with_horiz_line_and_tilted_wall():
    ink = np.zeros((150, 620), dtype=np.uint8)
    # Muro recto tocando una linea horizontal en T (antes fallaba por dilatacion 5x7)
    ink[20:135, 110:113] = 1
    ink[110:113, 15:190] = 1
    # Muro inclinado ~4 grados a la derecha
    cv2.line(ink, (520, 15), (530, 135), 1, 2)

    wl, wr = MaskProcessor._cell_wall_limits(ink, 120, 515, 395, 150)

    assert wl >= 113
    assert wr <= 520


def test_isolate_table_column_drops_left_printed_column_with_table_border():
    processor = _plain_processor()
    h, w = 170, 900
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_roi = np.full((h, w), 255, dtype=np.uint8)

    # Divisor vertical y linea horizontal formando interseccion L/T en la columna izquierda
    cv2.line(roi, (260, 0), (260, h - 1), (15, 15, 15), 2)
    cv2.line(roi, (0, 70), (260, 70), (15, 15, 15), 2)
    cv2.putText(roi, "SEDE EJEMPLO", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)
    cv2.putText(roi, "TEXTO COLUMNA", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)
    cv2.putText(
        roi, "Firma Real", (320, 110), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.8, (15, 15, 15), 3
    )

    out_roi, _ = processor._isolate_table_column(roi, mask_roi)

    assert out_roi.shape[1] < 660


def test_remove_table_lines_strips_thick_outer_top_bar_but_keeps_cursive_loops():
    alpha = np.zeros((160, 540), dtype=np.uint8)
    # Barra superior gruesa (14 px) pegada al borde superior
    alpha[8:22, 10:530] = 255
    # Lazos cursivos interiores
    cv2.ellipse(alpha, (270, 95), (140, 22), 0, 0, 360, 255, 3)

    cleaned = MaskProcessor._remove_table_lines_preserving_crossings(alpha)

    assert int(np.count_nonzero(cleaned[:28, :] > 25)) == 0
    assert int(np.count_nonzero(cleaned[65:125, :] > 25)) > 350


def test_filter_form_artifacts_strips_isolated_top_printed_row():
    processor = _plain_processor()
    h, w = 180, 680
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    alpha_printed = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(
        alpha_printed, "MEDICAMENTO 500 MG TABLETA", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1
    )
    cv2.putText(
        alpha_printed, "Firma Real", (120, 125), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.5, 255, 4
    )

    cleaned_printed = processor._filter_form_artifacts(alpha_printed, roi, allow_header_strip=False)

    assert int(np.count_nonzero(cleaned_printed[:38, :] > 25)) == 0
    assert int(np.count_nonzero(cleaned_printed[60:, :] > 25)) > 400


def test_filter_form_artifacts_keeps_two_line_handwriting():
    processor = _plain_processor()
    h, w = 180, 680
    roi = np.full((h, w, 3), 255, dtype=np.uint8)
    alpha_two_line = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(alpha_two_line, "Nombre", (180, 42), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, 255, 3)
    cv2.putText(
        alpha_two_line, "Apellido", (190, 115), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.2, 255, 3
    )

    cleaned_hand = processor._filter_form_artifacts(alpha_two_line, roi, allow_header_strip=False)

    assert int(np.count_nonzero(cleaned_hand[:55, :] > 25)) > 150
