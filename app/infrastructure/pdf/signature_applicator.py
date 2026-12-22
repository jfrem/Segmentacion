"""Estampado de firmas extraidas sobre PDFs o imagenes destino."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from app.infrastructure.pdf.pymupdf_adapter import PYMUPDF_LOCK

DEFAULT_SIGNATURE_WIDTH = 180
DEFAULT_SIGNATURE_HEIGHT = 50
DEFAULT_SIGNATURE_X_RATIO = 0.45
DEFAULT_SIGNATURE_Y_RATIO = 0.78


class SignatureApplicator:
    """Reutiliza y estampa firmas extraidas sobre nuevos documentos (PDFs o imagenes)."""

    @staticmethod
    def stamp_on_pdf(
        target_pdf_path,
        signature_png_path,
        output_pdf_path,
        page_index=0,
        rect=None,
        keep_proportion=True,
    ):
        """
        Estampa una firma PNG transparente sobre un documento PDF destino.

        Args:
            target_pdf_path: Ruta al PDF base que se desea firmar.
            signature_png_path: Ruta al archivo PNG de la firma extraida.
            output_pdf_path: Ruta donde se guardara el nuevo PDF firmado.
            page_index: Indice de la pagina (0-indexed) donde se estampara la firma.
            rect: Tupla o lista (x0, y0, x1, y1) en puntos PDF (72 dpi). Si es None,
                  se estampa por defecto en la zona inferior derecha habitual de firma.
            keep_proportion: Si es True, mantiene la relacion de aspecto de la firma original.

        Returns:
            dict con metadatos del estampado (rutas, pagina, coordenadas).
        """
        target_pdf_path = Path(target_pdf_path)
        signature_png_path = Path(signature_png_path)
        output_pdf_path = Path(output_pdf_path)

        if not target_pdf_path.exists():
            raise FileNotFoundError(f"PDF destino no encontrado: {target_pdf_path}")
        if not signature_png_path.exists():
            raise FileNotFoundError(f"Firma PNG no encontrada: {signature_png_path}")

        with PYMUPDF_LOCK, pymupdf.open(str(target_pdf_path)) as doc:
            if page_index < 0 or page_index >= len(doc):
                raise IndexError(
                    f"El PDF solo tiene {len(doc)} paginas. Indice solicitado: {page_index}"
                )

            page = doc[page_index]
            page_rect = page.rect  # (0, 0, width, height)

            # Si no se especifica rectangulo, colocar en el cuadrante inferior de firma tipico.
            if rect is None:
                x0 = page_rect.width * DEFAULT_SIGNATURE_X_RATIO
                y0 = page_rect.height * DEFAULT_SIGNATURE_Y_RATIO
                target_rect = pymupdf.Rect(
                    x0,
                    y0,
                    x0 + DEFAULT_SIGNATURE_WIDTH,
                    y0 + DEFAULT_SIGNATURE_HEIGHT,
                )
            else:
                target_rect = pymupdf.Rect(*rect)

            # Insertar imagen con canal alfa transparente y superposicion.
            page.insert_image(
                target_rect,
                filename=str(signature_png_path),
                keep_proportion=keep_proportion,
                overlay=True,
            )

            output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
            doc.save(str(output_pdf_path), garbage=3, deflate=True)

        return {
            "status": "STAMPED_SUCCESS",
            "target_pdf": str(target_pdf_path),
            "output_pdf": str(output_pdf_path),
            "page_index": page_index,
            "rect": [target_rect.x0, target_rect.y0, target_rect.x1, target_rect.y1],
        }

    @staticmethod
    def stamp_on_image(
        target_image_rgb,
        signature_png_path,
        x,
        y,
        max_width=None,
        max_height=None,
    ):
        """
        Estampa la firma transparente sobre una matriz de imagen RGB.

        Args:
            target_image_rgb: numpy.ndarray RGB donde se insertara la firma.
            signature_png_path: Ruta a la firma PNG con canal alfa.
            x: Coordenada X (esquina superior izquierda).
            y: Coordenada Y (esquina superior izquierda).
            max_width: Ancho maximo de escala (opcional).
            max_height: Alto maximo de escala (opcional).

        Returns:
            numpy.ndarray con la imagen resultante.
        """
        # imread falla con rutas no ASCII en Windows: se decodifica desde los bytes.
        try:
            raw = np.fromfile(str(signature_png_path), dtype=np.uint8)
            sig_bgra = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
        except OSError:
            sig_bgra = None
        if sig_bgra is None:
            raise ValueError(f"No se pudo cargar la firma: {signature_png_path}")
        if sig_bgra.ndim != 3 or sig_bgra.shape[2] != 4:
            raise ValueError("La firma debe ser un PNG con canal alfa")

        sig_h, sig_w = sig_bgra.shape[:2]

        # Escalar si es necesario manteniendo aspecto
        if max_width or max_height:
            scale_w = (max_width / sig_w) if max_width else 1.0
            scale_h = (max_height / sig_h) if max_height else 1.0
            scale = min(scale_w, scale_h)
            new_w = max(1, int(sig_w * scale))
            new_h = max(1, int(sig_h * scale))
            sig_bgra = cv2.resize(sig_bgra, (new_w, new_h), interpolation=cv2.INTER_AREA)
            sig_h, sig_w = new_h, new_w

        out_img = target_image_rgb.copy()
        img_h, img_w = out_img.shape[:2]

        # Limitar dentro de la imagen
        x1 = max(0, min(img_w, x))
        y1 = max(0, min(img_h, y))
        x2 = max(0, min(img_w, x + sig_w))
        y2 = max(0, min(img_h, y + sig_h))

        crop_w = x2 - x1
        crop_h = y2 - y1

        if crop_w <= 0 or crop_h <= 0:
            return out_img

        # Con x/y negativos se recorta la parte de la firma que cae fuera de la imagen.
        off_x = x1 - x
        off_y = y1 - y
        sig_crop = sig_bgra[off_y : off_y + crop_h, off_x : off_x + crop_w]
        sig_rgb = cv2.cvtColor(sig_crop[:, :, :3], cv2.COLOR_BGR2RGB)
        alpha = sig_crop[:, :, 3].astype(float) / 255.0
        alpha_3d = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)

        bg_roi = out_img[y1:y2, x1:x2].astype(float)
        blended = (sig_rgb.astype(float) * alpha_3d) + (bg_roi * (1.0 - alpha_3d))
        out_img[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        return out_img
