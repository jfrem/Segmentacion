"""Extraccion de trazos manuscritos: mascara de deteccion, limpieza y recorte RGBA."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from app.application.ports import InkSeparatorPort
from app.domain.enums import STAMP_CLASSES
from app.domain.models import DetectionCandidate, InkCrop
from app.infrastructure.vision.stamp_separator import StampSeparator


class _GlyphBox(NamedTuple):
    label: int
    x: int
    y: int
    w: int
    h: int
    area: int
    cy: float


class _ColumnSegment(NamedTuple):
    x0: int
    x1: int
    mass: int
    max_large_h: int
    p90_h: float
    med_h: float
    large_count: int
    total_area: int
    max_glyph_h: int
    glyph_count: int
    width: int


_MAX_CLIPPED_STUB_AREA = 120
_MAX_CLIPPED_STUB_RATIO = 0.35
_MAX_CLIPPED_STUB_HEIGHT = 10
_MAX_HORIZONTAL_CELL_EXT = 260
_MIN_HORIZONTAL_CELL_EXT = 90


class MaskProcessor:
    """Implementa `SignatureExtractorPort`. Sin separador neuronal funciona solo con vision."""

    def __init__(
        self,
        ink_separator: InkSeparatorPort | None = None,
        *,
        padding_ratio: float = 0.08,
        min_padding_px: int = 12,
        max_alignment_degrees: float = 12.0,
        max_export_dimension: int = 1600,
    ) -> None:
        self.padding_ratio = padding_ratio
        self.min_padding_px = min_padding_px
        self.max_alignment_degrees = max_alignment_degrees
        self.max_export_dimension = max_export_dimension
        self.stamp_separator = StampSeparator()
        self.neural_separator = ink_separator

    def extract(
        self,
        image_rgb: np.ndarray,
        detection: DetectionCandidate,
        *,
        allow_header_strip: bool,
    ) -> InkCrop:
        """Aisla los trazos de la deteccion sobre fondo transparente, sin validar ni guardar."""
        is_stamp = detection.class_key in STAMP_CLASSES
        mask = self.build_mask(image_rgb.shape, detection)
        rgba, alpha = self.crop_masked_rgba(
            image_rgb,
            mask,
            detection.bbox,
            is_stamp=is_stamp,
            allow_header_strip=allow_header_strip,
        )
        return InkCrop(rgba=rgba, alpha=alpha)

    @staticmethod
    def clamp_bbox(image_shape, bbox):
        img_h, img_w = image_shape[:2]
        x, y, w, h = [int(v) for v in bbox]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + max(0, w))
        y2 = min(img_h, y + max(0, h))

        return x1, y1, max(0, x2 - x1), max(0, y2 - y1)

    def _expand_bbox(self, image_shape, bbox, ratio=None, min_padding=None):
        x, y, w, h = self.clamp_bbox(image_shape, bbox)
        ratio = self.padding_ratio if ratio is None else ratio
        min_padding = self.min_padding_px if min_padding is None else min_padding

        pad_x = max(min_padding, int(w * ratio))
        pad_y = max(min_padding, int(h * ratio))

        return self.clamp_bbox(
            image_shape,
            [x - pad_x, y - pad_y, w + (pad_x * 2), h + (pad_y * 2)],
        )

    @staticmethod
    def _bbox_from_mask(mask):
        coords = cv2.findNonZero(mask)
        if coords is None:
            return None
        return list(cv2.boundingRect(coords))

    def build_mask(self, image_shape, detection: DetectionCandidate):
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        polygon = detection.polygon
        bbox = detection.bbox

        if polygon:
            points = np.asarray(polygon, dtype=np.int32)
            if points.ndim == 2 and len(points) >= 3:
                poly_w = points[:, 0].max() - points[:, 0].min()
                poly_h = points[:, 1].max() - points[:, 1].min()
                bw = bbox.width
                bh = bbox.height
                if bw > 0 and bh > 0 and (poly_w / bw >= 0.60) and (poly_h / bh >= 0.50):
                    hull = cv2.convexHull(points)
                    cv2.fillPoly(mask, [hull], 255)
                    dilate_size = max(11, int(min(image_shape[:2]) * 0.006))
                    dilate_kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (dilate_size, dilate_size)
                    )
                    mask = cv2.dilate(mask, dilate_kernel)

        x, y, w, h = self.clamp_bbox(image_shape, bbox)
        mask[y : y + h, x : x + w] = 255

        return mask

    @staticmethod
    def _estimate_local_background(gray):
        """Estima el fondo local del papel mediante cierre morfologico y suavizado."""
        h, w = gray.shape[:2]
        k = int(np.clip(min(h, w) * 0.22, 25, 65))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(3.0, k / 4.0))
        return bg.astype(np.float32)

    def _expand_mask_for_border_glyphs(self, norm_dark, noise_floor, mask_roi):
        """
        Extiende mask_roi hacia trazos manuscritos que cruzan sus bordes o hacia un
        renglon apilado justo debajo (p. ej. cedula/fecha), evitando capturar
        lineas de tabla o pies impresos.
        """
        if np.all(mask_roi > 0):
            return mask_roi

        h, w = mask_roi.shape[:2]
        thresh = max(24.0, float(noise_floor))
        ink_bin = (norm_dark >= thresh).astype(np.uint8)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(ink_bin, 8)
        if num_l <= 1:
            return mask_roi

        mask_bool = mask_roi > 0
        mask_ys, mask_xs = np.where(mask_bool)
        if mask_ys.size == 0:
            return mask_roi

        m_bot = int(mask_ys.max())
        m_left, m_right = int(mask_xs.min()), int(mask_xs.max())
        _, footer_bands = self._detect_footer_bands(
            num_l, stats, h, w, max(6, int(h * w * 0.000012))
        )
        footer_top_y = footer_bands[0] if footer_bands else h

        out_mask = mask_roi.copy()
        max_w = max(80, int(w * 0.35))
        max_h = int(h * 0.75)
        stacked_y_max = min(footer_top_y - 2, m_bot + 26, h - 3)

        for i in range(1, num_l):
            cx, cy, cw, ch, area = [int(v) for v in stats[i]]
            if area < 20 or ch < 12 or ch > max_h or cw > max_w:
                continue
            if cy < 4:
                continue

            comp = labels == i
            in_px = int(np.count_nonzero(comp & mask_bool))
            out_px = area - in_px
            crosses_mask = (
                ch >= 16
                and (cy + ch) <= min(footer_top_y, h - 3)
                and in_px >= 16
                and out_px > 0
                and (in_px / float(area)) >= 0.20
            )
            stacked_below = (
                out_px > 0
                and (cy + ch) <= min(footer_top_y, h)
                and (m_bot - 6) <= cy <= stacked_y_max
                and (cx + cw) >= (m_left - 24)
                and cx <= (m_right + 24)
            )
            if crosses_mask or stacked_below:
                out_mask[comp] = 255

        return out_mask

    @staticmethod
    def _drop_clipped_mask_edge_stubs(unmasked_alpha, masked_alpha, effective_mask):
        """Elimina fragmentos decapitados de glifos cortados por el borde de effective_mask."""
        if np.all(effective_mask > 0):
            return masked_alpha
        mask_bool = effective_mask > 0
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
            (unmasked_alpha > 25).astype(np.uint8), 8
        )
        if num_l <= 1:
            return masked_alpha
        cleaned = masked_alpha.copy()
        for i in range(1, num_l):
            cx, cy, cw, ch, full_area = (int(v) for v in stats[i])
            if full_area <= 0:
                continue
            region_labels = labels[cy : cy + ch, cx : cx + cw]
            region_mask = mask_bool[cy : cy + ch, cx : cx + cw]
            in_mask = (region_labels == i) & region_mask
            in_px = int(np.count_nonzero(in_mask))
            if in_px == 0 or in_px >= full_area:
                continue
            if (
                in_px <= _MAX_CLIPPED_STUB_AREA
                and (in_px / float(full_area)) < _MAX_CLIPPED_STUB_RATIO
            ):
                ys = np.where(in_mask)[0]
                if int(ys.max() - ys.min() + 1) <= _MAX_CLIPPED_STUB_HEIGHT:
                    cleaned[cy : cy + ch, cx : cx + cw][in_mask] = 0
        return cleaned

    def _compute_normalized_darkness(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Estima el fondo local y devuelve (norm_dark, bg) normalizados a [0, 255]."""
        gray_u8 = gray if gray.dtype == np.uint8 else gray.astype(np.uint8)
        bg = self._estimate_local_background(gray_u8)
        norm_dark = np.clip(
            (bg - gray.astype(np.float32)) / np.maximum(bg, 60.0) * 255.0,
            0.0,
            255.0,
        )
        return norm_dark, bg

    def _extract_local_ink(self, roi, mask_roi, rescue_border_glyphs=False):
        """
        Calcula canal alfa limpio usando nivelacion local de iluminacion + Otsu + MAD
        para eliminar por completo el velo gris en fondos sombreados o desiguales.
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        norm_dark, bg = self._compute_normalized_darkness(gray)
        valid_mask = mask_roi > 0
        valid_vals = norm_dark[valid_mask]

        if valid_vals.size < 20:
            return np.zeros(roi.shape[:2], dtype=np.uint8), norm_dark, bg

        valid_u8 = np.clip(valid_vals, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(valid_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_t = float(otsu_t)

        bg_vals = valid_vals[valid_vals < otsu_t] if np.any(valid_vals < otsu_t) else valid_vals
        bg_med = float(np.median(bg_vals))
        bg_mad = float(1.4826 * np.median(np.abs(bg_vals - bg_med)))

        noise_floor = max(18.0, min(max(22.0, otsu_t * 0.60), bg_med + 4.5 * bg_mad))

        ink_thresh = max(otsu_t, noise_floor)
        ink_vals = valid_vals[valid_vals >= ink_thresh]
        if ink_vals.size >= 10:
            ink_ceiling = max(noise_floor + 45.0, float(np.percentile(ink_vals, 85)))
        else:
            ink_ceiling = max(noise_floor + 45.0, 120.0)

        norm_ratio = np.clip(
            (norm_dark - noise_floor) / max(1.0, ink_ceiling - noise_floor),
            0.0,
            1.0,
        )
        soft_alpha = np.power(norm_ratio, 1.15) * 255.0
        alpha = np.clip(soft_alpha, 0, 255).astype(np.uint8)
        alpha[alpha < 25] = 0
        effective_mask = (
            self._expand_mask_for_border_glyphs(norm_dark, noise_floor, mask_roi)
            if rescue_border_glyphs
            else mask_roi
        )
        unmasked_alpha = alpha
        alpha = cv2.bitwise_and(unmasked_alpha, effective_mask)
        if rescue_border_glyphs:
            alpha = self._drop_clipped_mask_edge_stubs(unmasked_alpha, alpha, effective_mask)

        # Suprimir motas de polvo/ruido diminutas
        min_speck = max(6, int(roi.shape[0] * roi.shape[1] * 0.000012))
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
            (alpha > 25).astype(np.uint8), 8
        )
        for i in range(1, num_l):
            if int(stats[i][cv2.CC_STAT_AREA]) < min_speck:
                alpha[labels == i] = 0

        return alpha, norm_dark, bg

    def _alignment_angle(self, binary_mask):
        coords = cv2.findNonZero(binary_mask)
        if coords is None or len(coords) < 10:
            return 0.0

        rect = cv2.minAreaRect(coords)
        width, height = rect[1]
        angle = rect[2]

        if width <= 0 or height <= 0:
            return 0.0

        if width < height:
            angle += 90.0

        if angle > 45:
            angle -= 90
        elif angle < -45:
            angle += 90

        if abs(angle) > self.max_alignment_degrees:
            return 0.0
        return angle

    def _estimate_deskew_angle(self, roi, mask_roi):
        """
        Estima el angulo real de inclinacion a partir de lineas de formulario
        o de los trazos de tinta reales (nunca del rectangulo del bbox).
        """
        alpha_probe, _, _ = self._extract_local_ink(roi, mask_roi)
        ink_bin = (alpha_probe > 30).astype(np.uint8) * 255
        if cv2.countNonZero(ink_bin) < 30:
            return 0.0

        w = roi.shape[1]
        min_len = max(40, int(w * 0.18))
        lines = cv2.HoughLinesP(
            ink_bin,
            1,
            np.pi / 180.0,
            threshold=max(30, int(min_len * 0.6)),
            minLineLength=min_len,
            maxLineGap=max(8, int(w * 0.02)),
        )

        angles = []
        weights = []
        if lines is not None:
            for seg in np.asarray(lines).reshape(-1, 4):
                x1, y1, x2, y2 = seg
                dx = float(x2 - x1)
                dy = float(y2 - y1)
                length = float(np.hypot(dx, dy))
                if length < min_len or abs(dx) < 1e-3:
                    continue
                ang = float(np.degrees(np.arctan2(dy, dx)))
                if abs(ang) <= self.max_alignment_degrees:
                    angles.append(ang)
                    weights.append(length)

        if angles:
            order = np.argsort(angles)
            sorted_ang = np.array(angles)[order]
            sorted_w = np.array(weights)[order]
            cum_w = np.cumsum(sorted_w)
            med_idx = int(np.searchsorted(cum_w, cum_w[-1] * 0.5))
            return float(sorted_ang[min(med_idx, len(sorted_ang) - 1)])

        return self._alignment_angle(ink_bin)

    @staticmethod
    def _rotate_pair(image, mask, angle):
        if abs(angle) < 0.4:
            return image, mask

        h_img, w_img = image.shape[:2]
        center = (w_img / 2.0, h_img / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        rotated_image = cv2.warpAffine(
            image,
            matrix,
            (w_img, h_img),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rotated_mask = cv2.warpAffine(
            mask,
            matrix,
            (w_img, h_img),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return rotated_image, rotated_mask

    @staticmethod
    def _max_vertical_run(bin_col):
        if not np.any(bin_col):
            return 0
        padded = np.concatenate(([0], bin_col.astype(np.uint8), [0]))
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        return int(np.max(ends - starts)) if len(starts) else 0

    @staticmethod
    def _detect_tilted_vertical_spans(
        binary_ink: np.ndarray,
        *,
        min_len: int,
        max_gap: int,
        threshold: int,
        max_tilt_deg: float,
    ) -> list[tuple[int, int]]:
        """Detecta tramos verticales rectos o inclinados via Hough sobre dilatacion 3x5."""
        dilated = cv2.dilate(binary_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
        lines = cv2.HoughLinesP(
            (dilated > 0).astype(np.uint8) * 255,
            1,
            np.pi / 180.0,
            threshold=threshold,
            minLineLength=min_len,
            maxLineGap=max_gap,
        )
        if lines is None:
            return []
        spans: list[tuple[int, int]] = []
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            dx, dy = float(x2 - x1), float(y2 - y1)
            if abs(dy) > 0 and abs(abs(np.degrees(np.arctan2(dy, dx))) - 90.0) <= max_tilt_deg:
                spans.append((min(int(x1), int(x2)), max(int(x1), int(x2))))
        return spans

    @staticmethod
    def _has_negligible_outer_ink(
        ink_bin: np.ndarray,
        x0: int,
        x1: int,
        y_top: int,
        y_bot: int,
        *,
        is_top: bool,
    ) -> bool:
        """Verifica que casi no exista tinta exterior por fuera de la barra de borde."""
        h = ink_bin.shape[0]
        outer_slice = (
            ink_bin[: max(0, y_top - 2), x0:x1]
            if is_top
            else ink_bin[min(h, y_bot + 3) :, x0:x1]
        )
        return int(np.count_nonzero(outer_slice)) <= max(10, int((x1 - x0) * 0.08))

    @staticmethod
    def _trim_dark_scanner_borders(
        roi: np.ndarray, mask_roi: np.ndarray, gray: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = roi.shape[1]
        dark_border = (gray < 55).mean(axis=0) > 0.70
        left_trim = 0
        while left_trim < int(w * 0.25) and dark_border[left_trim]:
            left_trim += 1
        right_trim = w
        while right_trim > int(w * 0.75) and dark_border[right_trim - 1]:
            right_trim -= 1

        if (right_trim - left_trim) >= max(80, int(w * 0.50)) and (
            left_trim > 0 or right_trim < w
        ):
            roi = roi[:, left_trim:right_trim]
            mask_roi = mask_roi[:, left_trim:right_trim]
            gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        return roi, mask_roi, gray

    def _find_internal_vertical_dividers(
        self, bin_dark: np.ndarray, h: int, w: int
    ) -> list[int]:
        min_run = int(h * 0.65)
        col_sums = bin_dark.sum(axis=0)
        cand_cols = np.where(col_sums >= min_run)[0]
        div_cols = [int(c) for c in cand_cols if self._max_vertical_run(bin_dark[:, c]) >= min_run]

        for x_lo, x_hi in self._detect_tilted_vertical_spans(
            bin_dark,
            min_len=max(55, int(h * 0.60)),
            max_gap=max(8, int(h * 0.10)),
            threshold=max(35, int(h * 0.50)),
            max_tilt_deg=6.0,
        ):
            div_cols.append(int(round((x_lo + x_hi) / 2.0)))

        div_cols = sorted(set(div_cols))
        if not div_cols:
            return []

        clusts: list[int] = []
        cur = [div_cols[0]]
        for c in div_cols[1:]:
            if c - cur[-1] <= max(10, int(w * 0.01)):
                cur.append(c)
            else:
                clusts.append(int(np.mean(cur)))
                cur = [c]
        clusts.append(int(np.mean(cur)))

        # Divisores laterales significativos (incluye columnas izquierdas como Observaciones,
        # sin partir firmas centrales)
        return [
            d
            for d in clusts
            if (int(w * 0.025) < d < int(w * 0.52)) or (int(w * 0.72) < d < int(w * 0.97))
        ]

    @staticmethod
    def _measure_column_segment(
        bin_dark: np.ndarray, sx0: int, sx1: int, h: int, w: int
    ) -> _ColumnSegment | None:
        seg_w = sx1 - sx0
        if seg_w < max(40, int(w * 0.06)):
            return None
        ix0 = sx0 + 6 if sx0 > 0 else 0
        ix1 = sx1 - 6 if sx1 < w else w
        if ix1 - ix0 < 20:
            return None
        seg_bin = bin_dark[:, ix0:ix1].copy()
        h_line_k = max(40, int((ix1 - ix0) * 0.55))
        seg_h_lines = cv2.morphologyEx(
            seg_bin,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (h_line_k, 1)),
        )
        seg_bin[seg_h_lines > 0] = 0
        _, _, stats_s, _ = cv2.connectedComponentsWithStats(seg_bin, 8)
        glyphs: list[tuple[int, int, int]] = []
        for s in stats_s[1:]:
            cw, ch, area = (
                int(s[cv2.CC_STAT_WIDTH]),
                int(s[cv2.CC_STAT_HEIGHT]),
                int(s[cv2.CC_STAT_AREA]),
            )
            if area < 12:
                continue
            if cw >= int(seg_w * 0.65) and ch <= 8:
                continue
            if (
                cw >= int(seg_w * 0.65)
                and ch < int(h * 0.35)
                and (area / float(max(1, cw * ch))) < 0.20
            ):
                continue
            if ch >= int(h * 0.72) and cw <= 24:
                continue
            glyphs.append((cw, ch, area))

        min_comp_h = max(24, int(h * 0.15))
        min_comp_w = max(12, int(w * 0.01))
        large = [(area, ch) for (cw, ch, area) in glyphs if ch >= min_comp_h and cw >= min_comp_w]
        return _ColumnSegment(
            x0=sx0,
            x1=sx1,
            mass=sum(item[0] for item in large),
            max_large_h=max((item[1] for item in large), default=0),
            p90_h=float(np.percentile([g[1] for g in glyphs], 90)) if glyphs else 0.0,
            med_h=float(np.median([g[1] for g in glyphs])) if glyphs else 0.0,
            large_count=len(large),
            total_area=sum(g[2] for g in glyphs),
            max_glyph_h=max((g[1] for g in glyphs), default=0),
            glyph_count=len(glyphs),
            width=seg_w,
        )

    def _isolate_table_column(self, roi, mask_roi):
        """
        Elimina franjas negras externas de escaner y recorta columnas vecinas
        ajenas cuando el bbox abarca divisores verticales de la tabla.
        """
        h, w = roi.shape[:2]
        if h < 40 or w < 160:
            return roi, mask_roi

        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        roi, mask_roi, gray = self._trim_dark_scanner_borders(roi, mask_roi, gray)
        h, w = roi.shape[:2]

        norm_dark, _ = self._compute_normalized_darkness(gray)
        bin_dark = (norm_dark >= 45).astype(np.uint8)
        internal_divs = self._find_internal_vertical_dividers(bin_dark, h, w)
        if not internal_divs:
            return roi, mask_roi

        bounds = [0] + internal_divs + [w]
        segments = [
            seg
            for idx in range(len(bounds) - 1)
            if (seg := self._measure_column_segment(bin_dark, bounds[idx], bounds[idx + 1], h, w))
            is not None
        ]
        if len(segments) < 2:
            return roi, mask_roi

        best_seg = max(segments, key=lambda s: s.mass)
        if best_seg.mass <= 0 or (best_seg.p90_h < 24.0 and best_seg.max_large_h < 45):
            return roi, mask_roi

        for seg in segments:
            if seg is best_seg:
                continue
            is_printed_col = (
                seg.glyph_count >= 6
                and seg.p90_h <= 28.0
                and seg.med_h <= 22.0
                and seg.large_count <= 2
            )
            is_clipped_edge = (
                seg.width <= int(w * 0.16)
                and seg.glyph_count <= 8
                and seg.mass < best_seg.mass * 0.12
                and seg.med_h <= 24.0
            )
            is_empty_margin = (seg.total_area < 80) or (seg.mass == 0 and seg.max_glyph_h < 24)
            if is_printed_col or is_clipped_edge or is_empty_margin:
                continue
            return roi, mask_roi

        cut_pad = max(5, int(w * 0.005))
        cx0 = best_seg.x0 + cut_pad if best_seg.x0 > 0 else 0
        cx1 = best_seg.x1 - cut_pad if best_seg.x1 < w else w
        if (cx1 - cx0) >= max(60, int(w * 0.25)):
            return roi[:, cx0:cx1], mask_roi[:, cx0:cx1]

        return roi, mask_roi

    @staticmethod
    def _trim_horizontal_margin_line(
        bin_dark: np.ndarray,
        h_lines: np.ndarray,
        mask_roi: np.ndarray,
        line_y_coords: np.ndarray,
        margin_h: int,
        *,
        from_top: bool,
    ) -> tuple[int, np.ndarray]:
        h, w = bin_dark.shape[:2]
        if from_top:
            edge_lines = [int(y) for y in line_y_coords if y <= margin_h]
            if not edge_lines:
                return 0, mask_roi
            cand = max(edge_lines) + 1
            outer_end = max(0, cand - 3)
            outer_ink_px = int(
                np.count_nonzero((bin_dark[:outer_end, :] > 0) & (h_lines[:outer_end, :] == 0))
            )
            outer_empty = outer_end == 0
            outer_area = max(1, outer_end * w)
            cross_ink = int(
                np.count_nonzero(
                    (bin_dark[cand : min(h, cand + 6), :] > 0)
                    & (h_lines[cand : min(h, cand + 6), :] == 0)
                )
            )
            strip_slice = slice(0, margin_h)
            fallback = 0
        else:
            edge_lines = [int(y) for y in line_y_coords if y >= h - margin_h]
            if not edge_lines:
                return h, mask_roi
            cand = min(edge_lines) - 1
            outer_start = min(h, cand + 3)
            outer_ink_px = int(
                np.count_nonzero(
                    (bin_dark[outer_start:, :] > 0) & (h_lines[outer_start:, :] == 0)
                )
            )
            outer_empty = outer_start >= h
            outer_area = max(1, (h - outer_start) * w)
            cross_ink = int(
                np.count_nonzero(
                    (bin_dark[max(0, cand - 6) : cand, :] > 0)
                    & (h_lines[max(0, cand - 6) : cand, :] == 0)
                )
            )
            strip_slice = slice(h - margin_h, h)
            fallback = h

        outer_ink_ratio = outer_ink_px / float(outer_area)
        is_clean_outer = outer_empty or (outer_ink_ratio < 0.015 and outer_ink_px < 12)
        if not (is_clean_outer and cross_ink < 35):
            return fallback, mask_roi

        edge_h = np.zeros_like(h_lines)
        edge_h[strip_slice, :] = h_lines[strip_slice, :]
        cleaned_mask = cv2.subtract(
            mask_roi,
            cv2.dilate(edge_h, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))),
        )
        return cand, cleaned_mask

    @classmethod
    def _trim_cell_guidelines(cls, roi, mask_roi, is_stamp=False):
        """
        Detecta y suprime lineas perifericas de tablas en margenes extremos
        (horizontales, verticales e inclinadas) sin mutilar trazos caligraficos.
        """
        h, w = roi.shape[:2]
        if h < 40 or w < 80:
            return roi, mask_roi

        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        bin_dark = (gray < 160).astype(np.uint8) * 255

        margin_h = max(12, int(h * 0.16))
        klen = max(50, min(160, int(w * 0.12)))
        h_lines = np.zeros_like(bin_dark)

        y_ranges = [(0, margin_h)] if is_stamp else [(0, margin_h), (h - margin_h, h)]
        for y_start, y_end in y_ranges:
            strip = bin_dark[y_start:y_end, :]
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))
            h_m = cv2.morphologyEx(strip, cv2.MORPH_OPEN, kernel)
            if cv2.countNonZero(h_m) >= klen:
                h_lines[y_start:y_end, :] = np.maximum(h_lines[y_start:y_end, :], h_m)

            # Detectar tambien lineas ligeramente inclinadas en los margenes
            lines = cv2.HoughLinesP(
                strip,
                1,
                np.pi / 180.0,
                threshold=max(40, int(w * 0.20)),
                minLineLength=max(50, int(w * 0.25)),
                maxLineGap=10,
            )
            if lines is not None:
                for seg in np.asarray(lines).reshape(-1, 4):
                    x1, ly1, x2, ly2 = seg
                    dx, dy = x2 - x1, ly2 - ly1
                    if abs(dx) > 0 and abs(np.degrees(np.arctan2(dy, dx))) <= 6.0:
                        cv2.line(h_lines, (x1, y_start + ly1), (x2, y_start + ly2), 255, 3)

        margin_w = max(15, min(60, int(w * 0.04)))
        min_v_len = max(45, int(h * 0.65))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))

        strip_left = bin_dark[:, :margin_w]
        v_m_l = cv2.morphologyEx(strip_left, cv2.MORPH_OPEN, kernel_v)
        left_limit = 0
        if cv2.countNonZero(v_m_l) >= min_v_len:
            v_cols_l = np.where(np.sum(v_m_l, axis=0) > 0)[0]
            if len(v_cols_l) > 0:
                left_limit = min(margin_w, int(np.max(v_cols_l)) + 2)

        strip_right = bin_dark[:, -margin_w:]
        v_m_r = cv2.morphologyEx(strip_right, cv2.MORPH_OPEN, kernel_v)
        right_limit = w
        if cv2.countNonZero(v_m_r) >= min_v_len:
            v_cols_r = np.where(np.sum(v_m_r, axis=0) > 0)[0]
            if len(v_cols_r) > 0:
                right_limit = max(w - margin_w, w - margin_w + int(np.min(v_cols_r)) - 2)

        line_y_coords = np.where(np.sum(h_lines, axis=1) > 0)[0]

        v_lines_total = np.zeros_like(bin_dark)
        if left_limit > 0:
            v_lines_total[:, :margin_w] = v_m_l
        if right_limit < w:
            v_lines_total[:, -margin_w:] = v_m_r
        if cv2.countNonZero(v_lines_total) > 0:
            v_lines_dilated = cv2.dilate(
                v_lines_total, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
            )
            mask_roi = cv2.subtract(mask_roi, v_lines_dilated)

        top_limit, mask_roi = cls._trim_horizontal_margin_line(
            bin_dark, h_lines, mask_roi, line_y_coords, margin_h, from_top=True
        )
        bottom_limit = h
        if not is_stamp:
            bottom_limit, mask_roi = cls._trim_horizontal_margin_line(
                bin_dark, h_lines, mask_roi, line_y_coords, margin_h, from_top=False
            )

        if (bottom_limit - top_limit) >= max(25, int(h * 0.50)):
            roi = roi[top_limit:bottom_limit, :]
            mask_roi = mask_roi[top_limit:bottom_limit, :]

        if (right_limit - left_limit) >= max(40, int(w * 0.70)):
            roi = roi[:, left_limit:right_limit]
            mask_roi = mask_roi[:, left_limit:right_limit]

        return roi, mask_roi

    @staticmethod
    def _horizontal_segment_profile(seg, mask_bin, min_len, max_angle_deg=6.5):
        """Valida angulo y ocupancia horizontal de un segmento Hough.

        Retorna (lx0, lx1, ys, occ) o None.
        """
        h = mask_bin.shape[0]
        x1, y1, x2, y2 = [int(v) for v in seg]
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 or abs(np.degrees(np.arctan2(dy, dx))) > max_angle_deg:
            return None

        lx0, lx1 = (x1, x2) if x1 <= x2 else (x2, x1)
        ly0, ly1 = (y1, y2) if x1 <= x2 else (y2, y1)
        seg_len = lx1 - lx0
        if seg_len < min_len:
            return None

        xs = np.arange(lx0, lx1 + 1)
        ys = np.clip(
            np.rint(ly0 + (ly1 - ly0) * (xs - lx0) / float(seg_len)).astype(np.int32),
            0,
            h - 1,
        )
        occ = float(
            np.mean(
                (mask_bin[ys, xs] > 0)
                | (mask_bin[np.maximum(0, ys - 1), xs] > 0)
                | (mask_bin[np.minimum(h - 1, ys + 1), xs] > 0)
            )
        )
        return lx0, lx1, ys, occ

    @classmethod
    def _detect_outer_border_mask(cls, ink_bin):
        """Detecta lineas horizontales/inclinadas de borde en el 22% superior/inferior."""
        h, w = ink_bin.shape[:2]
        border_band = max(16, int(h * 0.22))
        min_border_len = max(55, int(w * 0.11))

        border_zone = np.zeros_like(ink_bin)
        border_zone[:border_band, :] = ink_bin[:border_band, :]
        border_zone[max(0, h - border_band) :, :] = ink_bin[max(0, h - border_band) :, :]
        border_closed = cv2.dilate(border_zone, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
        border_lines = cv2.HoughLinesP(
            border_closed,
            1,
            np.pi / 180.0,
            threshold=max(45, int(min_border_len * 0.70)),
            minLineLength=min_border_len,
            maxLineGap=max(14, int(w * 0.04)),
        )
        border_hit = np.zeros_like(ink_bin)
        if border_lines is None:
            return border_hit, min_border_len

        for seg in np.asarray(border_lines).reshape(-1, 4):
            prof = cls._horizontal_segment_profile(seg, border_closed, min_border_len)
            if prof is None:
                continue
            lx0, lx1, ys, occ = prof
            if occ < 0.85:
                continue
            is_top = int(ys.max()) <= border_band
            is_bot = int(ys.min()) >= (h - border_band)
            if not is_top and not is_bot:
                continue
            if cls._has_negligible_outer_ink(
                ink_bin, lx0, lx1 + 1, int(ys.min()), int(ys.max()), is_top=is_top
            ):
                x1, y1, x2, y2 = [int(v) for v in seg]
                cv2.line(border_hit, (x1, y1), (x2, y2), 255, 5)

        # Tambien capturar barras horizontales gruesas en el 18% superior/inferior
        outer_band = max(14, int(h * 0.18))
        min_bar_len = max(70, int(w * 0.35))
        thick_zone = np.zeros_like(ink_bin)
        thick_zone[:outer_band, :] = ink_bin[:outer_band, :]
        thick_zone[max(0, h - outer_band) :, :] = ink_bin[max(0, h - outer_band) :, :]
        thick_open = cv2.morphologyEx(
            thick_zone, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_bar_len, 1))
        )
        num_tb, labels_tb, stats_tb, _ = cv2.connectedComponentsWithStats(
            (thick_open > 0).astype(np.uint8), 8
        )
        for i in range(1, num_tb):
            bx, by, bw, bh, _ = [int(v) for v in stats_tb[i]]
            if bw < min_bar_len:
                continue
            is_top = (by + bh) <= outer_band
            is_bot = by >= (h - outer_band)
            if (is_top or is_bot) and cls._has_negligible_outer_ink(
                ink_bin, bx, bx + bw, by, by + bh - 1, is_top=is_top
            ):
                border_hit[labels_tb == i] = 255

        return cv2.bitwise_and(border_hit, ink_bin), min_border_len

    @staticmethod
    def _spans_table_width_or_edge(x0, x1, width):
        """True si el tramo cruza la celda (>= 65%) o toca un borde lateral (<= 8%)."""
        edge_tol = int(width * 0.08)
        return (x1 - x0) >= int(width * 0.65) or x0 <= edge_tol or x1 >= (width - edge_tol)

    @classmethod
    def _detect_horizontal_table_mask(cls, ink_bin):
        """
        Detecta lineas de tabla horizontales (rectas o levemente inclinadas).
        Exige que los tramos largos abarquen >= 65% del ancho o toquen un borde
        lateral, evitando recortar lazos cursivos interiores de la firma.
        Los tramos cortos/discontinuos (ej. bordes rotos en escaneo) solo se
        agregan si su tinta extra no supera 11% de la tinta total del ROI.
        """
        _, w = ink_bin.shape[:2]
        ink_h_closed = cv2.dilate(ink_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
        k_h = max(70, int(w * 0.38))
        raw_morph_h = cv2.morphologyEx(
            ink_h_closed,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (k_h, 1)),
        )
        raw_morph_h = cv2.bitwise_and(raw_morph_h, ink_bin)
        strict_h_mask = np.zeros_like(ink_bin)
        num_m, labels_m, stats_m, _ = cv2.connectedComponentsWithStats(
            (raw_morph_h > 0).astype(np.uint8), 8
        )
        for i in range(1, num_m):
            mx, _my, mw, _mh, _ = stats_m[i]
            if cls._spans_table_width_or_edge(mx, mx + mw, w):
                strict_h_mask[labels_m == i] = 255

        min_short_len = max(65, int(w * 0.15))
        min_long_len = max(70, int(w * 0.38))
        lines_h = cv2.HoughLinesP(
            ink_bin,
            1,
            np.pi / 180.0,
            threshold=max(40, int(min_short_len * 0.60)),
            minLineLength=min_short_len,
            maxLineGap=max(10, int(w * 0.02)),
        )
        short_h_mask = np.zeros_like(ink_bin)
        if lines_h is not None:
            long_band = np.zeros_like(ink_bin)
            short_band = np.zeros_like(ink_bin)
            for seg in np.asarray(lines_h).reshape(-1, 4):
                prof = cls._horizontal_segment_profile(seg, ink_bin, min_short_len)
                if prof is None:
                    continue
                lx0, lx1, _, occ = prof
                if not cls._spans_table_width_or_edge(lx0, lx1, w):
                    continue
                x1, y1, x2, y2 = [int(v) for v in seg]
                if (lx1 - lx0) >= min_long_len and occ >= 0.88:
                    cv2.line(long_band, (x1, y1), (x2, y2), 255, 3)
                elif occ >= 0.70:
                    cv2.line(short_band, (x1, y1), (x2, y2), 255, 3)

            strict_h_mask = np.maximum(strict_h_mask, cv2.bitwise_and(long_band, ink_bin))
            short_h_mask = cv2.bitwise_and(short_band, ink_bin)

        border_mask, min_border_len = cls._detect_outer_border_mask(ink_bin)
        strict_h_mask = np.maximum(strict_h_mask, border_mask)

        total_ink_px = max(1, int(np.count_nonzero(ink_bin)))
        extra_short_px = int(np.count_nonzero((short_h_mask > 0) & (strict_h_mask == 0)))
        if extra_short_px > 0 and (extra_short_px / float(total_ink_px)) <= 0.11:
            h_mask = np.maximum(strict_h_mask, short_h_mask)
        else:
            h_mask = strict_h_mask
        return h_mask, min(min_border_len, min_short_len, k_h)

    @classmethod
    def _erase_horizontal_table_lines(
        cls, alpha: np.ndarray, out: np.ndarray, ink_bin: np.ndarray
    ) -> None:
        h, w = alpha.shape[:2]
        h_mask, min_h_len = cls._detect_horizontal_table_mask(ink_bin)
        if cv2.countNonZero(h_mask) == 0:
            return

        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
            (h_mask > 0).astype(np.uint8), 8
        )
        max_line_thick = max(8, int(h * 0.05))
        max_outer_thick = max(18, int(h * 0.12))
        top_outer_lim = int(h * 0.16)
        bot_outer_lim = int(h * 0.84)
        for i in range(1, num_l):
            lx, _ly, lw, _lh, _ = stats[i]
            if lw < min_h_len:
                continue
            comp_mask = labels == i
            for col in range(lx, min(w, lx + lw)):
                ys = np.where(comp_mask[:, col])[0]
                if ys.size == 0:
                    continue
                y_top = int(ys[0])
                y_bot = int(ys[-1])
                thick = y_bot - y_top + 1
                is_outer_bar = (
                    (y_top <= top_outer_lim and not np.any(alpha[:y_top, col] > 45))
                    or (
                        y_bot >= bot_outer_lim
                        and (y_bot + 1 >= h or not np.any(alpha[y_bot + 1 :, col] > 45))
                    )
                )
                allowed_thick = max_outer_thick if is_outer_bar else max_line_thick
                if thick > allowed_thick:
                    continue

                x_a = max(0, col - 2)
                x_b = min(w, col + 3)
                above_far = (
                    np.any(alpha[max(0, y_top - 4) : y_top, x_a:x_b] > 45) if y_top > 0 else False
                )
                below_far = (
                    np.any(alpha[y_bot + 1 : min(h, y_bot + 5), x_a:x_b] > 45)
                    if y_bot + 1 < h
                    else False
                )
                # Preservar cruces completos (puente hasta 4px ante antialiasing del trazo)
                if above_far and below_far:
                    continue

                # Para un trazo tangente de un solo lado, exigir contacto directo en
                # y_top-1 o y_bot+1 para evitar dejar rayitas horizontales flotantes.
                adj_xa = max(0, col - 1)
                adj_xb = min(w, col + 2)
                adjacent_above = y_top > 0 and np.any(
                    (~comp_mask[y_top - 1, adj_xa:adj_xb])
                    & (alpha[y_top - 1, adj_xa:adj_xb] > 45)
                )
                adjacent_below = (y_bot + 1) < h and np.any(
                    (~comp_mask[y_bot + 1, adj_xa:adj_xb])
                    & (alpha[y_bot + 1, adj_xa:adj_xb] > 45)
                )

                if adjacent_above:
                    keep_end = (
                        y_top + 1
                        if (
                            y_bot > y_top
                            and not comp_mask[y_top - 1, col]
                            and alpha[y_top - 1, col] > 140
                        )
                        else y_top
                    )
                    if keep_end + 1 <= y_bot:
                        out[keep_end + 1 : y_bot + 1, col] = 0
                    continue
                if adjacent_below:
                    keep_start = (
                        y_bot - 1
                        if (
                            y_bot > y_top
                            and not comp_mask[y_bot + 1, col]
                            and alpha[y_bot + 1, col] > 140
                        )
                        else y_bot
                    )
                    if y_top < keep_start:
                        out[y_top:keep_start, col] = 0
                    continue

                out[max(0, y_top - 1) : min(h, y_bot + 2), col] = 0

    @staticmethod
    def _erase_vertical_table_lines(out: np.ndarray) -> None:
        h, w = out.shape[:2]
        out_bin = (out > 25).astype(np.uint8) * 255
        ink_v_closed = cv2.dilate(out_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        k_v = max(45, int(h * 0.68))
        v_mask = cv2.morphologyEx(
            ink_v_closed,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_v)),
        )
        v_mask = cv2.bitwise_and(v_mask, out_bin)

        min_vhough = max(45, int(h * 0.68))
        lines_v = cv2.HoughLinesP(
            out_bin,
            1,
            np.pi / 180.0,
            threshold=max(20, int(min_vhough * 0.50)),
            minLineLength=min_vhough,
            maxLineGap=max(6, int(h * 0.05)),
        )
        if lines_v is not None:
            v_band = np.zeros_like(out_bin)
            for seg in np.asarray(lines_v).reshape(-1, 4):
                x1, y1, x2, y2 = seg
                dx, dy = float(x2 - x1), float(y2 - y1)
                if abs(dy) > 0 and abs(abs(np.degrees(np.arctan2(dy, dx))) - 90.0) <= 6.0:
                    cv2.line(v_band, (x1, y1), (x2, y2), 255, 3)
            v_mask = np.maximum(v_mask, cv2.bitwise_and(v_band, out_bin))

        if cv2.countNonZero(v_mask) == 0:
            return
        num_v, labels_v, stats_v, _ = cv2.connectedComponentsWithStats(
            (v_mask > 0).astype(np.uint8), 8
        )
        max_v_thick = max(8, int(w * 0.02))
        for i in range(1, num_v):
            _vx, vy, _vw, vh, _ = stats_v[i]
            if vh < min_vhough and vh < k_v:
                continue
            comp_mask = labels_v == i
            for row in range(vy, min(h, vy + vh)):
                xs = np.where(comp_mask[row, :])[0]
                if xs.size == 0:
                    continue
                x_l = int(xs[0])
                x_r = int(xs[-1])
                if (x_r - x_l + 1) > max_v_thick:
                    continue
                y_a = max(0, row - 2)
                y_b = min(h, row + 3)
                left_ink = (
                    np.any(out[y_a:y_b, max(0, x_l - 4) : x_l] > 40) if x_l > 0 else False
                )
                right_ink = (
                    np.any(out[y_a:y_b, x_r + 1 : min(w, x_r + 5)] > 40)
                    if x_r + 1 < w
                    else False
                )
                if left_ink and right_ink:
                    continue
                out[row, x_l : x_r + 1] = 0

    @classmethod
    def _remove_table_lines_preserving_crossings(cls, alpha):
        """
        Detecta y elimina lineas de tabla horizontales y verticales en todo el ROI
        (incluyendo lineas interiores que atraviesan la firma), preservando
        intactos los pixeles donde un trazo manuscrito cruza la linea.
        """
        h, w = alpha.shape[:2]
        if h < 30 or w < 60:
            return alpha

        ink_bin = (alpha > 25).astype(np.uint8) * 255
        out = alpha.copy()
        cls._erase_horizontal_table_lines(alpha, out, ink_bin)
        cls._erase_vertical_table_lines(out)
        return out

    @staticmethod
    def _max_horizontal_glyph_run(aligned, max_gap=22):
        """Devuelve corrida continua maxima, ancho total y densidades (global y de corrida)."""
        if not aligned:
            return 0, 0, 0.0, 0.0
        ordered = sorted(aligned, key=lambda c: c.x)
        span_x = max(c.x + c.w for c in ordered) - ordered[0].x
        best_run = [ordered[0]]
        cur_run = [ordered[0]]
        for glyph in ordered[1:]:
            prev_end = cur_run[-1].x + cur_run[-1].w
            if glyph.x - prev_end <= max_gap:
                cur_run.append(glyph)
            else:
                cur_run = [glyph]
            if len(cur_run) > len(best_run):
                best_run = cur_run
        density = len(ordered) / max(1.0, span_x / 100.0)
        run_span = max(c.x + c.w for c in best_run) - best_run[0].x
        run_density = len(best_run) / max(1.0, run_span / 100.0)
        return len(best_run), span_x, density, run_density

    @staticmethod
    def _collect_row_groups(num_labels, stats, img_h, *, cy_min=0, cy_max=None, min_candidates=4):
        """Agrupa componentes tipograficos compactos en filas horizontales de una banda."""
        candidates = []
        for i in range(1, num_labels):
            x, y, cw, ch, area = [int(v) for v in stats[i]]
            cy = y + ch / 2.0
            if cy < cy_min or (cy_max is not None and cy > cy_max):
                continue
            min_glyph_h = 4 if cy >= (img_h * 0.86) else 6
            if min_glyph_h <= ch <= 28 and cw <= 40 and area <= 460:
                candidates.append(_GlyphBox(i, x, y, cw, ch, area, cy))

        if len(candidates) < min_candidates:
            return []

        tol_y = max(10, int(img_h * 0.045))
        raw_groups = []
        for cand in candidates:
            aligned = [c for c in candidates if abs(c.cy - cand.cy) <= tol_y]
            raw_groups.append((len(aligned), float(np.median([c.cy for c in aligned])), aligned))
        raw_groups.sort(key=lambda g: g[0], reverse=True)

        deduped = []
        evaluated_peaks = []
        for _, peak_cy, aligned in raw_groups:
            if any(abs(peak_cy - ep) < tol_y for ep in evaluated_peaks):
                continue
            evaluated_peaks.append(peak_cy)
            deduped.append((peak_cy, aligned))
        return deduped

    @staticmethod
    def _footer_baseline_fit(aligned):
        """Ajusta pendiente lineal suave de una fila impresa para seguir inclinaciones leves."""
        xs = np.array([c.x + c.w / 2.0 for c in aligned], dtype=np.float32)
        ys = np.array([c.cy for c in aligned], dtype=np.float32)
        if len(aligned) >= 8 and float(xs.max() - xs.min()) >= 120.0:
            slope, intercept = np.polyfit(xs, ys, 1)
            if abs(float(slope)) <= 0.10:
                resid_std = float(np.std(ys - (slope * xs + intercept)))
                return float(slope), float(intercept), resid_std
        return 0.0, float(np.median(ys)), float(np.std(ys))

    def _is_printed_footer_row(
        self, aligned, peak_cy, stats, num_labels, img_h, img_w, min_speck, resid_std=None
    ):
        """Distingue una fila impresa de pie de pagina frente a minusculas manuscritas."""
        heights = [c.h for c in aligned]
        widths = [c.w for c in aligned]
        centers_y = [c.cy for c in aligned]
        med_h = float(np.median(heights))
        med_w = float(np.median(widths))
        p80_h = float(np.percentile(heights, 80))
        std_cy = float(np.std(centers_y))
        if resid_std is None:
            _, _, resid_std = self._footer_baseline_fit(aligned)
        eff_std = min(std_cy, resid_std)
        best_run, span_x, density, _ = self._max_horizontal_glyph_run(aligned)

        min_cnt = 14 if peak_cy < img_h * 0.68 else (8 if peak_cy < img_h * 0.72 else 6)
        min_run = 11 if peak_cy < img_h * 0.68 else 10
        if (
            len(aligned) >= 16
            and med_h <= 15.0
            and p80_h <= 17.0
            and resid_std <= 1.8
            and span_x >= int(img_w * 0.45)
        ):
            min_run = 8
        is_wide_closeup = (
            img_w >= 650
            and len(aligned) >= 14
            and best_run >= 10
            and span_x >= int(img_w * 0.45)
        )
        max_med_h = 23.0 if is_wide_closeup else 19.0
        max_p80_h = 27.0 if is_wide_closeup else 26.0

        is_full_footer = (
            len(aligned) >= min_cnt
            and best_run >= min_run
            and span_x >= min(110, int(img_w * 0.16))
            and density >= 3.50
            and med_w <= 16.5
            and med_h <= max_med_h
            and p80_h <= max_p80_h
            and eff_std <= max(6.5, img_h * 0.03)
        )
        has_same_row_tall = any(
            int(stats[i][cv2.CC_STAT_AREA]) >= min_speck
            and int(stats[i][cv2.CC_STAT_HEIGHT]) >= 32
            and (peak_cy - 14)
            <= (stats[i][cv2.CC_STAT_TOP] + stats[i][cv2.CC_STAT_HEIGHT] / 2.0)
            <= (peak_cy + 14)
            for i in range(1, num_labels)
        )
        is_truncated_footer = (
            img_w >= img_h * 2.0
            and len(aligned) >= 4
            and best_run >= 4
            and peak_cy >= img_h * 0.78
            and span_x >= 45
            and density >= 4.0
            and med_w <= 16.5
            and med_h <= 13.5
            and max(heights) <= 17
            and std_cy <= 5.5
            and not has_same_row_tall
        )
        return (is_full_footer or is_truncated_footer), med_h

    @staticmethod
    def _mark_footer_band_labels(
        num_labels,
        stats,
        img_h,
        band_y0,
        band_y1,
        med_h,
        min_y_top,
        footer_line_labels,
        baseline_fit=None,
    ):
        """Marca las etiquetas de la banda impresa evitando invadir trazos superiores."""
        trailing_min_y = int(img_h * 0.74)
        peak_cy, slope, intercept = baseline_fit if baseline_fit is not None else (None, 0.0, 0.0)
        has_tilt = peak_cy is not None and abs(slope) > 1e-6

        for i in range(1, num_labels):
            x, y, cw, ch, area = stats[i]
            cx = x + cw / 2.0
            cy = y + ch / 2.0
            delta_y = (slope * cx + intercept - peak_cy) if has_tilt else 0.0
            loc_b0 = band_y0 + delta_y
            loc_b1 = band_y1 + delta_y
            loc_top = min_y_top + delta_y
            in_band = (loc_b0 - 4) <= cy <= (loc_b1 + 4) and ch <= 29 and cw <= 50 and area <= 580
            trailing_footer = (
                y >= loc_b0 and y >= trailing_min_y and ch <= 26 and cw <= 40 and area <= 420
            )
            if not (in_band or trailing_footer):
                continue
            # Trazos que terminan completamente arriba del pie real pertenecen a la firma
            if (y + ch) <= (loc_top - 3):
                continue
            if med_h < 12.0 and ch >= 12 and y < (loc_top - 4):
                continue
            footer_line_labels.add(i)

    def _detect_footer_bands(self, num_labels, stats, img_h, img_w, min_speck):
        """
        Identifica bandas horizontales impresas de pie de formulario
        ('Nombre quien recibe... Tel:') distinguiendolas de renglones manuscritos con
        minusculas pequenas.
        """
        footer_line_labels = set()
        if img_w < img_h * 1.75:
            return footer_line_labels, None

        footer_bands = []
        footer_rows = self._collect_row_groups(
            num_labels, stats, img_h, cy_min=int(img_h * 0.55), min_candidates=4
        )
        for peak_cy, aligned in footer_rows:
            slope, intercept, resid_std = self._footer_baseline_fit(aligned)
            is_footer, med_h = self._is_printed_footer_row(
                aligned, peak_cy, stats, num_labels, img_h, img_w, min_speck, resid_std=resid_std
            )
            if not is_footer:
                continue

            min_y_top = min(c.y for c in aligned)
            half_b = (
                max(6, int(round(med_h * 1.15)))
                if med_h < 12.0
                else max(14, int(round(med_h * 1.20)))
            )
            band_y0 = max(min_y_top - 3, int(round(peak_cy - half_b)))
            band_y1 = min(img_h, int(round(peak_cy + half_b)))
            footer_bands.append((band_y0, band_y1))
            self._mark_footer_band_labels(
                num_labels,
                stats,
                img_h,
                band_y0,
                band_y1,
                med_h,
                min_y_top,
                footer_line_labels,
                baseline_fit=(peak_cy, slope, intercept),
            )

        if not footer_bands:
            return footer_line_labels, None

        crossing_bands = [
            (by0, by1)
            for by0, by1 in footer_bands
            if any(
                i not in footer_line_labels
                and int(stats[i][cv2.CC_STAT_AREA]) >= min_speck
                and (
                    int(stats[i][cv2.CC_STAT_HEIGHT]) > 26
                    or int(stats[i][cv2.CC_STAT_AREA]) > 550
                )
                and int(stats[i][cv2.CC_STAT_TOP]) < by1
                and (int(stats[i][cv2.CC_STAT_TOP]) + int(stats[i][cv2.CC_STAT_HEIGHT])) > by0
                for i in range(1, num_labels)
            )
        ]
        footer_band = (
            max(crossing_bands, key=lambda b: b[1])
            if crossing_bands
            else max(footer_bands, key=lambda b: b[1])
        )
        return footer_line_labels, footer_band

    @staticmethod
    def _baseline_inlier_ratio(values, tol=2.0):
        """Fraccion de valores alineados a +/- tol px respecto a la mediana."""
        arr = np.asarray(values, dtype=np.float32)
        if arr.size == 0:
            return 0.0
        return float(np.mean(np.abs(arr - float(np.median(arr))) <= tol))

    def _detect_header_printed_labels(self, num_labels, stats, img_h, img_w):
        """Detecta renglones impresos de encabezado (ej. 'Nombre de Persona que Recibe')."""
        header_labels = set()
        if img_w < img_h * 1.75:
            return header_labels

        header_max_y = int(img_h * 0.35)
        row_groups = self._collect_row_groups(
            num_labels, stats, img_h, cy_max=header_max_y, min_candidates=14
        )
        for peak_cy, aligned in row_groups:
            heights = [c.h for c in aligned]
            widths = [c.w for c in aligned]
            med_h = float(np.median(heights))
            med_w = float(np.median(widths))
            p80_h = float(np.percentile(heights, 80))
            std_cy = float(np.std([c.cy for c in aligned]))
            std_bot = float(np.std([c.y + c.h for c in aligned]))
            best_run, span_x, density, run_density = self._max_horizontal_glyph_run(aligned)
            # Evitar que un hueco vacio entre etiquetas del encabezado diluya la densidad
            eff_density = max(density, run_density)
            top_inliers = self._baseline_inlier_ratio([c.y for c in aligned])
            bot_inliers = self._baseline_inlier_ratio([c.y + c.h for c in aligned])

            is_standard_header = (
                eff_density >= 4.20 and med_w <= 17.5 and std_bot <= 2.4
            )
            # Encabezados con fuentes CID rotas/espaciadas conservan tope y base fijos
            is_wide_tracked_header = (
                eff_density >= 3.20
                and med_w <= 20.0
                and top_inliers >= 0.75
                and bot_inliers >= 0.70
            )
            is_header = (
                len(aligned) >= 14
                and best_run >= 10
                and span_x >= int(img_w * 0.50)
                and med_h <= 23.0
                and p80_h <= 27.0
                and std_cy <= 2.8
                and (is_standard_header or is_wide_tracked_header)
            )
            if not is_header:
                continue

            min_y_top = min(c.y for c in aligned)
            max_y_bot = max(c.y + c.h for c in aligned)
            half_b = max(10, int(round(med_h * 1.20)))
            band_y0 = max(min_y_top - 4, int(round(peak_cy - half_b)))
            band_y1 = min(header_max_y + 8, max_y_bot + 3, int(round(peak_cy + half_b)))
            for i in range(1, num_labels):
                _, y, cw, ch, area = stats[i]
                cy = y + ch / 2.0
                if (
                    band_y0 <= cy <= band_y1
                    and y >= (min_y_top - 4)
                    and (y + ch) <= band_y1
                    and ch <= 29
                    and cw <= 110
                    and area <= 1400
                ):
                    header_labels.add(i)

        return header_labels

    @classmethod
    def _detect_bottom_left_printed_label(cls, num_labels, stats, img_h, img_w):
        """Detecta la etiqueta impresa aislada en esquina inferior izquierda (ej. 'Firma')."""
        if img_w < img_h * 2.0:
            return set()
        min_y = int(img_h * 0.72)
        candidates = [
            _GlyphBox(i, int(x), int(y), int(cw), int(ch), int(area), y + ch / 2.0)
            for i in range(1, num_labels)
            for x, y, cw, ch, area in (stats[i],)
            if y >= min_y and 10 <= ch <= 28 and cw <= 32 and area <= 420
        ]
        if len(candidates) < 4:
            return set()

        candidates.sort(key=lambda glyph: glyph.x)
        cluster = [candidates[0]]
        for glyph in candidates[1:]:
            if glyph.x - (cluster[-1].x + cluster[-1].w) > 18:
                break
            cluster.append(glyph)
        if len(cluster) < 4:
            return set()

        cx0 = cluster[0].x
        cx1 = cluster[-1].x + cluster[-1].w
        tops = [glyph.y for glyph in cluster]
        bots = [glyph.y + glyph.h for glyph in cluster]
        if (
            cx1 > int(img_w * 0.30)
            or float(np.median([glyph.h for glyph in cluster])) > 23.0
            or cls._baseline_inlier_ratio(tops) < 0.75
            or cls._baseline_inlier_ratio(bots) < 0.75
        ):
            return set()

        cluster_ids = {glyph.label for glyph in cluster}
        min_top = min(tops)
        # Abortar si existe tinta cercana (evita confundir prefijos manuscritos)
        for i in range(1, num_labels):
            if i in cluster_ids:
                continue
            x, y, cw, ch, area = [int(v) for v in stats[i]]
            if area >= 15 and x < cx1 + 24 and (x + cw) > cx0 - 24 and (y + ch) > min_top - 8:
                return set()
        return cluster_ids

    @staticmethod
    def _detect_corner_monochrome_stamp_labels(num_labels, stats, img_h, img_w, min_speck):
        """
        Detecta bloques compactos de sello monocromatico apilados (>= 3 micro-filas)
        en una esquina superior cuando la firma principal reside fuera de esa zona.
        """
        stamp_labels = set()
        if img_h < 120 or img_w < 450 or img_w < img_h * 2.0:
            return stamp_labels

        corner_max_y = int(img_h * 0.46)
        side_ranges = (
            (int(img_w * 0.48), img_w),
            (0, int(img_w * 0.52)),
        )

        for side_x0, side_x1 in side_ranges:
            corner_ids = []
            outside_ink = 0
            outside_tall = 0
            for i in range(1, num_labels):
                x, y, cw, ch, area = [int(v) for v in stats[i]]
                if area < min_speck:
                    continue
                cx = x + cw / 2.0
                in_corner = side_x0 <= cx <= side_x1 and (y + ch) <= corner_max_y
                if in_corner:
                    corner_ids.append(i)
                else:
                    outside_ink += area
                    if ch >= 30:
                        outside_tall += 1

            if outside_ink < 1800 or outside_tall < 4 or len(corner_ids) < 12:
                continue

            compact_ys = []
            merged_blobs = 0
            for i in corner_ids:
                _, y, cw, ch, area = [int(v) for v in stats[i]]
                if ch <= 34 and cw <= 55 and area <= 950:
                    compact_ys.append(y + ch / 2.0)
                else:
                    merged_blobs += 1

            if len(compact_ys) < 12 or merged_blobs > 3:
                continue

            # Agrupar glifos compactos por cercania vertical para verificar >= 3 micro-filas
            compact_ys.sort()
            row_clusters = [[compact_ys[0]]]
            for cy in compact_ys[1:]:
                if (cy - float(np.mean(row_clusters[-1]))) <= 14.0:
                    row_clusters[-1].append(cy)
                else:
                    row_clusters.append([cy])

            populated_rows = [rc for rc in row_clusters if len(rc) >= 3]
            if len(populated_rows) >= 3:
                stamp_labels.update(corner_ids)

        return stamp_labels

    @staticmethod
    def _is_bottom_clipped_stub(bin_mask, x, y, w, h, area, ink_bot, img_h):
        """Detecta topes decapitados de letras/guiones pegados al borde inferior de la tinta."""
        return (
            img_h >= 50
            and h <= 6
            and 8 <= w <= 24
            and w >= h * 1.8
            and area <= 60
            and (y + h) >= (ink_bot - 2)
            and y >= 4
            and int(np.count_nonzero(bin_mask[y + h - 1, x : x + w])) >= 2
            and int(np.count_nonzero(bin_mask[y - 4 : y, x : x + w])) == 0
        )

    @classmethod
    def _detect_isolated_top_printed_row(cls, num_labels, stats, img_h, img_w):
        """Detecta una fila tipografica aislada en el 24% superior sobre una firma dominante."""
        if img_h < 90 or img_w < 250:
            return set()
        top_limit = int(img_h * 0.24)
        glyphs = [
            _GlyphBox(i, int(x), int(y), int(cw), int(ch), int(area), y + ch / 2.0)
            for i in range(1, num_labels)
            for x, y, cw, ch, area in (stats[i],)
            if (y + ch) <= top_limit and 8 <= ch <= 24 and cw <= 30 and area <= 360
        ]
        if len(glyphs) < 12:
            return set()

        med_h = float(np.median([g.h for g in glyphs]))
        bots = [g.y + g.h for g in glyphs]
        if med_h > 22.0 or cls._baseline_inlier_ratio(bots, tol=2.0) < 0.85:
            return set()

        max_bot = max(bots)
        gx0 = min(g.x for g in glyphs)
        gx1 = max(g.x + g.w for g in glyphs)
        row_area = sum(g.area for g in glyphs)
        row_labels = set()
        below_area = 0
        max_below_h = 0
        for i in range(1, num_labels):
            x, y, cw, ch, area = [int(v) for v in stats[i]]
            if (y + ch) <= max_bot + 2:
                if ch <= 26 and cw <= 40 and area <= 460:
                    row_labels.add(i)
                else:
                    return set()
            elif y < max_bot + 8:
                if x < gx1 + 12 and (x + cw) > gx0 - 12:
                    return set()
            else:
                below_area += area
                max_below_h = max(max_below_h, ch)

        if below_area >= row_area * 3 and max_below_h >= 45:
            return row_labels
        return set()

    def _filter_stamp_artifacts(
        self,
        alpha: np.ndarray,
        num_labels: int,
        labels: np.ndarray,
        stats: np.ndarray,
        img_w: int,
        min_speck: int,
    ) -> np.ndarray:
        cleaned_alpha = np.zeros_like(alpha)
        for i in range(1, num_labels):
            x, _y, w, _h, area = stats[i]
            if area < min_speck:
                continue
            if (x <= 4 or (x + w) >= (img_w - 4)) and w <= 5:
                continue
            cleaned_alpha[labels == i] = alpha[labels == i]
        return self._remove_outer_vertical_border_bars(cleaned_alpha)

    def _should_drop_form_component(
        self,
        comp_id: int,
        x: int,
        y: int,
        w: int,
        h: int,
        area: int,
        *,
        bin_mask: np.ndarray,
        labels: np.ndarray,
        img_h: int,
        img_w: int,
        min_speck: int,
        printed_form_labels: set[int],
        footer_band: tuple[int, int] | None,
        orphan_min_y: int,
        main_h: int,
        ink_bot: int,
        edge_margin_x: int,
        max_vbar_w: int,
    ) -> bool:
        if area < min_speck or comp_id in printed_form_labels:
            return True

        if img_w >= img_h * 2.2 and y >= orphan_min_y:
            if footer_band is None:
                if (y + h) >= int(img_h * 0.90) and h <= 13 and w <= 22 and area <= 130:
                    return True
            elif (
                (h <= 25 and w <= 26 and area <= 340 and h <= int(main_h * 0.45))
                or (h <= 22 and w <= max(28, int(img_w * 0.04)) and area <= 320)
                or (
                    h <= 20
                    and w <= max(60, int(img_w * 0.08))
                    and area <= 450
                    and h <= int(main_h * 0.40)
                )
            ):
                return True

        if (
            (y <= 3 or (y + h) >= (img_h - 3))
            and h <= max(14, int(img_h * 0.10))
            and w <= max(28, int(img_w * 0.04))
        ):
            return True
        if self._is_bottom_clipped_stub(bin_mask, x, y, w, h, area, ink_bot, img_h):
            return True
        if (y + h) <= int(img_h * 0.18) and h <= 12 and w <= 14 and area <= 45:
            hx0, hx1 = max(0, x - 10), min(img_w, x + w + 10)
            hy0, hy1 = max(0, y - 10), min(img_h, y + h + 10)
            halo_other = np.count_nonzero(
                bin_mask[hy0:hy1, hx0:hx1] & (labels[hy0:hy1, hx0:hx1] != comp_id)
            )
            if halo_other == 0:
                return True

        return (
            (x <= edge_margin_x or (x + w) >= (img_w - edge_margin_x))
            and w <= max_vbar_w
            and h >= int(img_h * 0.40)
        )

    def _clean_footer_crossings_with_neural(
        self,
        alpha: np.ndarray,
        cleaned_alpha: np.ndarray,
        roi: np.ndarray,
        norm_dark: np.ndarray | None,
        num_labels: int,
        labels: np.ndarray,
        stats: np.ndarray,
        footer_line_labels: set[int],
        footer_band: tuple[int, int] | None,
        min_speck: int,
    ) -> None:
        if (
            footer_band is None
            or self.neural_separator is None
            or not self.neural_separator.is_available()
            or norm_dark is None
        ):
            return

        img_h, img_w = alpha.shape[:2]
        band_y0, band_y1 = footer_band
        crossing_large = np.zeros((img_h, img_w), dtype=bool)
        for i in range(1, num_labels):
            if i in footer_line_labels:
                continue
            _, y, _, ch, area = stats[i]
            if area < min_speck:
                continue
            if (ch > 26 or area > 550) and y < band_y1 and (y + ch) > band_y0:
                crossing_large |= labels == i

        if not np.any(crossing_large[band_y0:band_y1, :]):
            return
        hw_alpha, ok = self.neural_separator.predict_handwriting_mask(
            roi,
            alpha,
            norm_dark,
            high_thresh=0.52,
            low_thresh=0.28,
        )
        if not ok or hw_alpha is None:
            return
        orig_band_ink = int(
            np.count_nonzero(
                (alpha[band_y0:band_y1, :] > 25) & crossing_large[band_y0:band_y1, :]
            )
        )
        kept_band_ink = int(
            np.count_nonzero(
                (hw_alpha[band_y0:band_y1, :] > 25) & crossing_large[band_y0:band_y1, :]
            )
        )
        if orig_band_ink <= 0 or kept_band_ink < int(orig_band_ink * 0.25):
            return
        cleaned_alpha[band_y0:band_y1, :] = np.where(
            cleaned_alpha[band_y0:band_y1, :] > 0,
            hw_alpha[band_y0:band_y1, :],
            0,
        )
        nl2, lb2, st2, _ = cv2.connectedComponentsWithStats(
            (cleaned_alpha > 25).astype(np.uint8), 8
        )
        for i2 in range(1, nl2):
            _, y2, cw2, ch2, area2 = st2[i2]
            cy2 = y2 + ch2 / 2.0
            if (
                (band_y0 - 2) <= cy2 <= (band_y1 + 2)
                and y2 >= (band_y0 - 4)
                and (y2 + ch2) <= (band_y1 + 4)
                and ch2 <= 22
                and cw2 <= 28
                and area2 <= 260
            ):
                cleaned_alpha[lb2 == i2] = 0

    def _filter_form_artifacts(
        self, alpha, roi, is_stamp=False, norm_dark=None, allow_header_strip=True
    ):
        """
        Filtra motas de escaneo, restos de lineas en bordes y textos impresos
        de pie de pagina o encabezados cortados, con umbrales invariantes a escala.
        """
        bin_mask = (alpha > 25).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, 8)
        if num_labels <= 1:
            return alpha

        img_h, img_w = alpha.shape[:2]
        min_speck = max(8, int(img_h * img_w * 0.000015))
        if is_stamp:
            return self._filter_stamp_artifacts(alpha, num_labels, labels, stats, img_w, min_speck)

        footer_line_labels, footer_band = self._detect_footer_bands(
            num_labels, stats, img_h, img_w, min_speck
        )
        header_line_labels = (
            self._detect_header_printed_labels(num_labels, stats, img_h, img_w)
            | self._detect_bottom_left_printed_label(num_labels, stats, img_h, img_w)
            if allow_header_strip
            else self._detect_isolated_top_printed_row(num_labels, stats, img_h, img_w)
        )
        stamp_corner_labels = self._detect_corner_monochrome_stamp_labels(
            num_labels, stats, img_h, img_w, min_speck
        )
        printed_form_labels = footer_line_labels | header_line_labels | stamp_corner_labels

        edge_margin_x = max(12, int(img_w * 0.025))
        max_vbar_w = max(10, int(img_w * 0.015))
        orphan_min_y = (
            max(int(img_h * 0.75), footer_band[0] - 4)
            if footer_band is not None
            else int(img_h * 0.75)
        )
        main_heights = [
            int(stats[i][cv2.CC_STAT_HEIGHT])
            for i in range(1, num_labels)
            if int(stats[i][cv2.CC_STAT_AREA]) >= 40
            and int(stats[i][cv2.CC_STAT_TOP]) < int(img_h * 0.72)
        ]
        main_h = int(np.percentile(main_heights, 75)) if main_heights else int(img_h * 0.50)
        ink_bot = max(
            (
                int(stats[j][cv2.CC_STAT_TOP]) + int(stats[j][cv2.CC_STAT_HEIGHT])
                for j in range(1, num_labels)
                if int(stats[j][cv2.CC_STAT_AREA]) >= min_speck
            ),
            default=img_h,
        )

        cleaned_alpha = np.zeros_like(alpha)
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if self._should_drop_form_component(
                i,
                int(x),
                int(y),
                int(w),
                int(h),
                int(area),
                bin_mask=bin_mask,
                labels=labels,
                img_h=img_h,
                img_w=img_w,
                min_speck=min_speck,
                printed_form_labels=printed_form_labels,
                footer_band=footer_band,
                orphan_min_y=orphan_min_y,
                main_h=main_h,
                ink_bot=ink_bot,
                edge_margin_x=edge_margin_x,
                max_vbar_w=max_vbar_w,
            ):
                continue
            cleaned_alpha[labels == i] = alpha[labels == i]

        self._clean_footer_crossings_with_neural(
            alpha,
            cleaned_alpha,
            roi,
            norm_dark,
            num_labels,
            labels,
            stats,
            footer_line_labels,
            footer_band,
            min_speck,
        )
        cleaned_alpha = self._prune_detached_side_clusters(cleaned_alpha)
        return self._remove_outer_vertical_border_bars(cleaned_alpha)

    @staticmethod
    def _remove_outer_vertical_border_bars(alpha):
        """
        Elimina barras verticales aisladas de borde de tabla ('|') en los extremos
        izquierdo o derecho de la tinta extraida, separadas de la firma por un hueco.
        """
        bin_mask = (alpha > 25).astype(np.uint8)
        coords = cv2.findNonZero(bin_mask)
        if coords is None:
            return alpha

        ix, iy, iw, ih = cv2.boundingRect(coords)
        if iw < 80 or ih < 24:
            return alpha
        ink_x0, ink_x1 = ix, ix + iw - 1
        img_h, img_w = alpha.shape[:2]
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, 8)
        if num_l < 6:
            return alpha

        min_bar_h = max(32, int(ih * 0.55))
        outer_tol = 4
        out = alpha.copy()

        for i in range(1, num_l):
            cx, cy, cw, ch, area = stats[i]
            if ch < min_bar_h:
                continue
            if cw <= 6:
                if (area / float(max(1, cw * ch))) < 0.55:
                    continue
            elif cw <= 24:
                comp_sub = (labels[cy : cy + ch, cx : cx + cw] == i).astype(np.uint8)
                max_col_h = int(comp_sub.sum(axis=0).max())
                is_straight_bar = max_col_h >= int(ch * 0.70) and area <= ch * 7
                row_sums = comp_sub.sum(axis=1)
                filled_rows_ratio = float((row_sums > 0).mean())
                nz_rows = row_sums[row_sums > 0]
                p90_rw = float(np.percentile(nz_rows, 90)) if nz_rows.size else 0.0
                is_slanted_bar = (
                    cw <= 16 and filled_rows_ratio >= 0.85 and p90_rw <= 6.0 and area <= ch * 6
                )
                if not (is_straight_bar or is_slanted_bar):
                    continue
            else:
                continue

            # Una barra de borde real debe estar en el extremo exterior real
            # (sin trazos mas afuera)
            y0, y1 = max(0, cy - 6), min(img_h, cy + ch + 6)
            no_left_ink = cx <= 2 or int(np.count_nonzero(bin_mask[y0:y1, : cx - 2])) == 0
            no_right_ink = (cx + cw + 2) >= img_w or int(
                np.count_nonzero(bin_mask[y0:y1, cx + cw + 2 :])
            ) == 0
            is_left_edge = cx <= (ink_x0 + outer_tol) and no_left_ink
            is_right_edge = (cx + cw - 1) >= (ink_x1 - outer_tol) and no_right_ink
            if not (is_left_edge or is_right_edge):
                continue

            if is_right_edge and cx >= 14:
                gap_ink = int(np.count_nonzero(bin_mask[cy : cy + ch, cx - 14 : cx]))
                if gap_ink <= 2:
                    out[labels == i] = 0
                    continue
            if is_left_edge and (cx + cw + 14) <= img_w:
                gap_ink = int(np.count_nonzero(bin_mask[cy : cy + ch, cx + cw : cx + cw + 14]))
                if gap_ink <= 2:
                    out[labels == i] = 0

        return out

    @staticmethod
    def _prune_detached_side_clusters(alpha):
        """
        Elimina bloques impresos de columnas vecinas o motas en esquinas que
        quedan separados del cuerpo principal de la firma por un gran hueco horizontal.
        """
        h, w = alpha.shape[:2]
        if h < 30 or w < 150:
            return alpha

        col_has_ink = np.any(alpha > 25, axis=0)
        if not np.any(col_has_ink):
            return alpha

        min_gap = max(65, int(w * 0.09))
        clusters = []
        x = 0
        while x < w:
            if col_has_ink[x]:
                x0 = x
                last_ink = x
                gap = 0
                while x < w and gap < min_gap:
                    if col_has_ink[x]:
                        last_ink = x
                        gap = 0
                    else:
                        gap += 1
                    x += 1
                sub = alpha[:, x0 : last_ink + 1] > 25
                ys = np.where(np.any(sub, axis=1))[0]
                ch = int(ys.max() - ys.min() + 1) if ys.size else 0
                area = int(np.count_nonzero(sub))
                clusters.append((x0, last_ink + 1, area, ch))
            else:
                x += 1

        if len(clusters) < 2:
            return alpha

        main_idx = max(range(len(clusters)), key=lambda idx: clusters[idx][2])
        _, _, main_area, main_h = clusters[main_idx]
        if main_area <= 0:
            return alpha

        out = alpha.copy()
        for idx, (cx0, cx1, carea, ch) in enumerate(clusters):
            if idx == main_idx:
                continue
            # Solo podar clusteres laterales en los extremos respecto al principal
            is_outer_side = (idx == 0 and idx < main_idx) or (
                idx == len(clusters) - 1 and idx > main_idx
            )
            if not is_outer_side:
                continue
            if carea < main_area * 0.14 and (ch < main_h * 0.55 or carea < 250):
                out[:, cx0:cx1] = 0

        return out

    def _process_extracted_ink(
        self, roi, alpha, norm_dark, is_stamp=False, allow_header_strip=True
    ):
        if is_stamp:
            alpha = self.stamp_separator.isolate_handwriting_in_stamp(
                roi,
                alpha,
                norm_dark,
                neural_separator=self.neural_separator,
            )
            alpha = self._remove_table_lines_preserving_crossings(alpha)
        else:
            alpha = self._remove_table_lines_preserving_crossings(alpha)
            alpha = self.stamp_separator.suppress_colored_stamp(roi, alpha, norm_dark)

        return self._filter_form_artifacts(
            alpha,
            roi,
            is_stamp=is_stamp,
            norm_dark=norm_dark,
            allow_header_strip=allow_header_strip,
        )

    @staticmethod
    def _compact_bottom_extension(box_height, base_pad=0):
        """Margen inferior extra para un 2do renglon apilado bajo cajas compactas (<= 88 px)."""
        if int(box_height) > 88:
            return 0
        return max(0, min(28, 108 - int(box_height)) - int(base_pad))

    @classmethod
    def _cell_wall_limits(cls, ink, rel_left, rel_right, box_w, box_h):
        """Limites horizontales de celda definidos por divisores verticales rectos o inclinados."""
        win_w = ink.shape[1]
        min_v_len = max(24, int(box_h * 0.50))
        v_open = cv2.morphologyEx(
            ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))
        )
        div_cols = set(np.flatnonzero(np.any(v_open, axis=0)).tolist())
        for x_lo, x_hi in cls._detect_tilted_vertical_spans(
            ink,
            min_len=max(45, int(box_h * 0.55)),
            max_gap=max(8, int(box_h * 0.10)),
            threshold=max(30, int(box_h * 0.48)),
            max_tilt_deg=8.0,
        ):
            div_cols.update(range(max(0, x_lo), min(win_w, x_hi + 1)))

        wall_groups: list[list[int]] = []
        for col in sorted(div_cols):
            if not wall_groups or col > wall_groups[-1][1] + 4:
                wall_groups.append([col, col])
            else:
                wall_groups[-1][1] = col
        narrow_walls = [(start, end) for start, end in wall_groups if (end - start + 1) <= 28]
        inward = min(45, int(box_w * 0.08))
        left_walls = [end for start, end in narrow_walls if start <= rel_left + inward]
        right_walls = [start for start, end in narrow_walls if end >= rel_right - inward]
        wall_left = max(0, min(max(left_walls, default=-3) + 3, rel_left))
        wall_right = min(win_w, max(min(right_walls, default=win_w + 3) - 3, rel_right))
        return wall_left, wall_right

    def _expand_bbox_horizontally_in_cell(self, image_rgb, mask, raw_bbox):
        """Extiende lateralmente la firma hasta trazos contiguos dentro de su celda."""
        box_x, box_y, box_w, box_h = self.clamp_bbox(image_rgb.shape, raw_bbox)
        if box_w < 80 or box_h < 25:
            return raw_bbox, mask

        pad = min(_MAX_HORIZONTAL_CELL_EXT, max(_MIN_HORIZONTAL_CELL_EXT, int(box_w * 0.35)))
        window_x0 = max(0, box_x - pad)
        window_x1 = min(image_rgb.shape[1], box_x + box_w + pad)
        rel_left = box_x - window_x0
        rel_right = rel_left + box_w

        window_rgb = image_rgb[box_y : box_y + box_h, window_x0:window_x1]
        gray = cv2.cvtColor(window_rgb, cv2.COLOR_RGB2GRAY)
        norm, _ = self._compute_normalized_darkness(gray)
        ink = (norm >= 32).astype(np.uint8)

        wall_left, wall_right = self._cell_wall_limits(ink, rel_left, rel_right, box_w, box_h)
        if wall_left >= rel_left and wall_right <= rel_right:
            return raw_bbox, mask

        _, _, stats, _ = cv2.connectedComponentsWithStats(ink[:, wall_left:wall_right], 8)
        glyphs = [
            (wall_left + int(x), int(y), int(w), int(h))
            for x, y, w, h, area in stats[1:]
            if area >= 18
            and 14 <= h <= int(box_h * 0.85)
            and w <= int(box_w * 0.45)
            and not (h >= int(box_h * 0.72) and w <= 14)
        ]
        inside = [
            (x, y, w, h)
            for x, y, w, h in glyphs
            if x + w > rel_left
            and x < rel_right
            and y < int(box_h * 0.80)
            and h >= max(16, int(box_h * 0.18))
        ]
        if not inside:
            return raw_bbox, mask

        sig_y0 = min(y for _, y, _, _ in inside)
        sig_y1 = max(y + h for _, y, _, h in inside)
        max_gap = max(28, min(48, int((sig_y1 - sig_y0 + 1) * 0.65)))
        aligned = [
            (x, x + w)
            for x, y, w, h in glyphs
            if (min(sig_y1 + 4, y + h) - max(sig_y0 - 4, y)) >= int(h * 0.40)
        ]

        left_edge = max(rel_left, min(x for x, _, _, _ in inside))
        right_edge = min(rel_right, max(x + w for x, _, w, _ in inside))
        for span_x0, span_x1 in sorted(aligned, key=lambda span: span[1], reverse=True):
            if span_x0 < left_edge and span_x1 >= left_edge - max_gap:
                left_edge = span_x0
        for span_x0, span_x1 in sorted(aligned, key=lambda span: span[0]):
            if span_x1 > right_edge and span_x0 <= right_edge + max_gap:
                right_edge = span_x1

        new_x0 = min(box_x, window_x0 + left_edge)
        new_x1 = max(box_x + box_w, window_x0 + right_edge)
        if new_x0 == box_x and new_x1 == box_x + box_w:
            return raw_bbox, mask
        expanded = mask.copy()
        expanded[box_y : box_y + box_h, new_x0:new_x1] = 255
        return [new_x0, box_y, new_x1 - new_x0, box_h], expanded

    @staticmethod
    def _adaptive_threshold_fallback(roi: np.ndarray, mask_roi: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        norm = clahe.apply(gray)
        blur = cv2.GaussianBlur(norm, (3, 3), 0)
        bin_fallback = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            10,
        )
        return cv2.bitwise_and(bin_fallback, mask_roi)

    @staticmethod
    def _compose_decontaminated_rgba(
        roi: np.ndarray, alpha: np.ndarray, bg: np.ndarray
    ) -> np.ndarray:
        # Composicion RGBA con des-mezclado suave de fondo para evitar halos grises
        # (D-18: ajusta el color del borde, no la forma del trazo)
        rgba = np.full((roi.shape[0], roi.shape[1], 4), 255, dtype=np.uint8)
        rgba[:, :, 3] = alpha
        fg = alpha > 0
        if np.any(fg):
            a_f = np.maximum(alpha[fg].astype(np.float32) / 255.0, 0.30)[:, np.newaxis]
            bg_rgb = bg[fg][:, np.newaxis]
            roi_fg = roi[fg].astype(np.float32)
            decontaminated = (roi_fg - (1.0 - a_f) * bg_rgb) / a_f
            rgba[fg, 0:3] = np.clip(decontaminated, 0, 255).astype(np.uint8)
        return rgba

    def crop_masked_rgba(self, image_rgb, mask, bbox, is_stamp=False, allow_header_strip=True):
        raw_bbox = self._bbox_from_mask(mask) or list(bbox)
        if not is_stamp:
            raw_bbox, mask = self._expand_bbox_horizontally_in_cell(image_rgb, mask, raw_bbox)
        if is_stamp:
            cx, cy, cw, ch = self.clamp_bbox(image_rgb.shape, raw_bbox)
            pad_x = max(self.min_padding_px, int(cw * self.padding_ratio))
            pad_right = max(self.min_padding_px, int(cw * 0.14))
            pad_y = max(self.min_padding_px, int(ch * self.padding_ratio))
            x, y, w, h = self.clamp_bbox(
                image_rgb.shape,
                [cx - pad_x, cy - pad_y, cw + pad_x + pad_right, ch + (pad_y * 2)],
            )
            roi = image_rgb[y : y + h, x : x + w]
            mask_roi = np.full(roi.shape[:2], 255, dtype=np.uint8)
        else:
            x, y, w, h = self._expand_bbox(image_rgb.shape, raw_bbox)
            y_end = min(image_rgb.shape[0], y + h + self._compact_bottom_extension(raw_bbox[3]))
            roi = image_rgb[y:y_end, x : x + w]
            mask_roi = mask[y:y_end, x : x + w]

        angle = self._estimate_deskew_angle(roi, mask_roi)
        roi, mask_roi = self._rotate_pair(roi, mask_roi, angle)

        aligned_bbox = self._bbox_from_mask(mask_roi)
        if aligned_bbox:
            crop_ratio = 0.03 if is_stamp else 0.06
            crop_pad = 4 if is_stamp else 10
            x2, y2, w2, h2 = self._expand_bbox(
                mask_roi.shape, aligned_bbox, ratio=crop_ratio, min_padding=crop_pad
            )
            extra_bot = (
                0
                if is_stamp
                else self._compact_bottom_extension(aligned_bbox[3], base_pad=crop_pad)
            )
            y2_end = min(mask_roi.shape[0], y2 + h2 + extra_bot)
            roi = roi[y2:y2_end, x2 : x2 + w2]
            mask_roi = mask_roi[y2:y2_end, x2 : x2 + w2]

        roi, mask_roi = self._isolate_table_column(roi, mask_roi)
        roi, mask_roi = self._trim_cell_guidelines(roi, mask_roi, is_stamp=is_stamp)
        alpha, norm_dark, bg = self._extract_local_ink(
            roi,
            mask_roi,
            rescue_border_glyphs=not is_stamp,
        )

        if cv2.countNonZero(alpha) > 0:
            alpha = self._process_extracted_ink(
                roi,
                alpha,
                norm_dark,
                is_stamp=is_stamp,
                allow_header_strip=allow_header_strip,
            )
        else:
            alpha = self._adaptive_threshold_fallback(roi, mask_roi)

        rgba = self._compose_decontaminated_rgba(roi, alpha, bg)

        # Recorte ajustado al contenido real de tinta
        coords = cv2.findNonZero((alpha >= 25).astype(np.uint8))
        if coords is None:
            coords = cv2.findNonZero(alpha)

        if coords is not None:
            tx, ty, tw, th = cv2.boundingRect(coords)
            pad = max(8, min(24, int(min(tw, th) * 0.06)))
            tx1 = max(0, tx - pad)
            ty1 = max(0, ty - pad)
            tx2 = min(rgba.shape[1], tx + tw + pad)
            ty2 = min(rgba.shape[0], ty + th + pad)
            rgba = rgba[ty1:ty2, tx1:tx2]
            alpha = alpha[ty1:ty2, tx1:tx2]

        # Normalizar resolucion maxima de salida manteniendo proporciones exactas
        out_h, out_w = rgba.shape[:2]
        if self.max_export_dimension and max(out_h, out_w) > self.max_export_dimension:
            scale = self.max_export_dimension / float(max(out_h, out_w))
            new_w = max(1, int(round(out_w * scale)))
            new_h = max(1, int(round(out_h * scale)))
            rgba = cv2.resize(rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)
            alpha = rgba[:, :, 3]

        return rgba, alpha
