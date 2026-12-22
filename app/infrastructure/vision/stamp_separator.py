"""Aislamiento de trazos manuscritos superpuestos a sellos."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np


class _StampSignatureBand(NamedTuple):
    layout: str
    y_top: int
    y_bot: int
    y_base: int
    x_min: int
    dy: float


class _StampComponent(NamedTuple):
    label: int
    x: int
    y: int
    w: int
    h: int
    area: int


class _StampBand(NamedTuple):
    y0: int
    y1: int
    mid: float
    comps: list[_StampComponent]
    max_cw: int


class StampSeparator:
    """
    Aisla trazos manuscritos cuando la firma se encuentra superpuesta parcial
    o totalmente a un sello (cromatico o monocromatico de formulario).
    """

    @staticmethod
    def _hue_distance(h1, h2):
        diff = abs(float(h1) - float(h2))
        return min(diff, 180.0 - diff)

    def suppress_colored_stamp(self, roi, alpha, norm_dark):
        """
        Suprime sellos cromaticos (azul, rojo, morado, verde) superpuestos a trazos
        manuscritos oscuros o de otro color, sin eliminar firmas escritas con
        boligrafo azul sobre papel blanco.
        """
        ink_mask = alpha > 25
        total_ink = int(np.count_nonzero(ink_mask))
        if total_ink < 150:
            return alpha

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        neutral_dark = ink_mask & (s_ch < 45) & (v_ch < 130)
        colored = ink_mask & (s_ch >= 55) & (v_ch >= 65)

        n_neutral = int(np.count_nonzero(neutral_dark))
        n_colored = int(np.count_nonzero(colored))

        # Caso 1: Sello de color + firma oscura/neutra
        if n_colored >= 150 and n_neutral >= max(100, int(total_ink * 0.08)):
            keep_mask = neutral_dark | (ink_mask & (v_ch < 95) & (norm_dark >= 120))
            keep_dilated = (
                cv2.dilate(
                    keep_mask.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                )
                > 0
            )
            filtered = np.where(
                keep_mask | (keep_dilated & (s_ch < 70) & ink_mask),
                alpha,
                0,
            ).astype(np.uint8)
            surviving = int(np.count_nonzero(filtered > 25))
            if surviving >= max(150, int(total_ink * 0.08)):
                return filtered
            return alpha

        # Caso 2: Dos modas cromaticas distintas (ej. sello rojo + firma azul).
        if n_colored >= max(200, int(total_ink * 0.50)):
            hues = h_ch[colored]
            hist, _ = np.histogram(hues, bins=36, range=(0, 180))
            peak1_bin = int(np.argmax(hist))
            peak1_hue = peak1_bin * 5.0 + 2.5

            dist_mask = np.array([self._hue_distance(h, peak1_hue) >= 25.0 for h in hues])
            second_count = int(np.count_nonzero(dist_mask))
            if (
                second_count >= max(120, int(n_colored * 0.12))
                and second_count < int(n_colored * 0.45)
            ):
                first_mask = colored & np.isin(
                    h_ch,
                    np.where([self._hue_distance(x, peak1_hue) < 20.0 for x in range(180)])[0],
                )
                second_mask = colored & ~first_mask
                v1 = float(np.median(v_ch[first_mask])) if np.any(first_mask) else 255.0
                v2 = float(np.median(v_ch[second_mask])) if np.any(second_mask) else 255.0
                keep_colored = second_mask if v2 < v1 else first_mask
                keep_mask = neutral_dark | keep_colored | (ink_mask & (v_ch < 85))
                filtered = np.where(keep_mask, alpha, 0).astype(np.uint8)
                if int(np.count_nonzero(filtered > 25)) >= max(150, int(total_ink * 0.08)):
                    return filtered

        return alpha

    @staticmethod
    def _detect_horizontal_lines_mask(bin_ink, min_len):
        """Detecta lineas horizontales e inclinadas leves (<= 6.5 grados) sobre bin_ink."""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
        h_mask = cv2.morphologyEx(bin_ink, cv2.MORPH_OPEN, kernel)

        w = bin_ink.shape[1]
        min_hough = max(min_len, int(w * 0.25))
        lines = cv2.HoughLinesP(
            (bin_ink > 0).astype(np.uint8) * 255,
            1,
            np.pi / 180.0,
            threshold=max(45, int(min_hough * 0.65)),
            minLineLength=min_hough,
            maxLineGap=4,
        )
        if lines is not None:
            band = np.zeros_like(bin_ink, dtype=np.uint8)
            for seg in np.asarray(lines).reshape(-1, 4):
                x1, y1, x2, y2 = seg
                dx, dy = float(x2 - x1), float(y2 - y1)
                if abs(dx) > 0 and abs(np.degrees(np.arctan2(dy, dx))) <= 6.5:
                    cv2.line(band, (x1, y1), (x2, y2), 1, 2)
            h_mask = np.maximum(
                h_mask, np.where((band > 0) & (bin_ink > 0), 1, 0).astype(bin_ink.dtype)
            )

        return h_mask

    @classmethod
    def _remove_residual_underlines(cls, alpha):
        """
        Elimina guiones y lineas horizontales de subrayado residuales (incluidas leves
        inclinaciones) preservando los cruces con trazos manuscritos.
        """
        h, w = alpha.shape[:2]
        bin_ink = (alpha > 25).astype(np.uint8)
        if int(np.count_nonzero(bin_ink)) < 60 or w < 40:
            return alpha

        out = alpha.copy()
        k_h = max(35, int(w * 0.08))
        line_mask = cls._detect_horizontal_lines_mask(bin_ink, k_h) > 0
        if np.any(line_mask):
            non_line = (bin_ink > 0) & (~line_mask)
            crossing_guard = (
                cv2.dilate(
                    non_line.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)),
                )
                > 0
            )
            erase_mask = line_mask & (~crossing_guard)
            out[erase_mask] = 0

        # Eliminar guiones horizontales cortos y aislados residuales de subrayado
        bin_after = (out > 25).astype(np.uint8)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_after, 8)
        max_dash_h = max(5, int(h * 0.02))
        min_dash_w = max(18, int(w * 0.035))
        for i in range(1, num_l):
            _, _, cw, ch, area = stats[i]
            if area < 8:
                continue
            if ch <= max_dash_h and cw >= min_dash_w and (cw / max(1, ch)) >= 4.5:
                out[labels == i] = 0

        return out

    @staticmethod
    def _split_projection_bands(
        merged_bands: list[list[int]],
        row_counts: np.ndarray,
        prof: np.ndarray,
        h: int,
        total_ink: int,
    ) -> list[tuple[int, int, int]]:
        max_prof = float(prof.max())
        min_peak_h = max(8.0, 0.12 * max_prof)
        min_dist = max(18, int(h * 0.068))
        min_band_area = max(80, int(total_ink * 0.035))
        valid_bands: list[tuple[int, int, int]] = []

        for by0, by1 in merged_bands:
            cand_peaks = [
                y
                for y in range(max(1, by0), min(h - 1, by1))
                if prof[y] >= min_peak_h and prof[y] >= prof[y - 1] and prof[y] >= prof[y + 1]
            ]
            cand_peaks.sort(key=lambda y: float(prof[y]), reverse=True)
            peaks: list[int] = []
            for y in cand_peaks:
                if all(abs(y - py) >= min_dist for py in peaks):
                    peaks.append(y)
            peaks.sort()

            cuts = [by0]
            for k in range(len(peaks) - 1):
                p0, p1 = peaks[k], peaks[k + 1]
                v_y = p0 + int(np.argmin(prof[p0 : p1 + 1]))
                if prof[v_y] <= 0.48 * min(float(prof[p0]), float(prof[p1])):
                    cuts.append(v_y)
            cuts.append(by1)

            for k in range(len(cuts) - 1):
                s0, s1 = cuts[k], cuts[k + 1]
                sub_rows = np.where(row_counts[s0:s1] > 0)[0]
                if sub_rows.size == 0:
                    continue
                y0 = s0 + int(sub_rows.min())
                y1 = s0 + int(sub_rows.max())
                band_area = int(np.sum(row_counts[y0 : y1 + 1]))
                if (y1 - y0 + 1) >= 12 and band_area >= min_band_area:
                    valid_bands.append((y0, y1, band_area))
        return valid_bands

    def select_signature_row_from_handwriting(self, alpha):
        """
        Sobre la mascara de tinta manuscrita ya libre de texto impreso,
        elimina subrayados residuales y selecciona la fila correspondiente a la firma
        mediante picos y valles en la proyeccion horizontal suavizada:
        - >= 4 filas apiladas (RECIBI CONFORME): ultima fila (FIRMA)
        - 2 o 3 filas apiladas (ENTREGADO EN DOMICILIO): primera fila (Nombre)
        - 1 fila: se conserva integra
        """
        clean_alpha = self._remove_residual_underlines(alpha)
        h, _w = clean_alpha.shape[:2]
        bin_ink = (clean_alpha > 25).astype(np.uint8)
        total_ink = int(np.count_nonzero(bin_ink))
        if total_ink < 120:
            return clean_alpha

        # 1. Separar primero por valles vacios reales (no fusiona filas cortas con huecos claros)
        raw_bands = self._find_horizontal_bands(bin_ink)
        if not raw_bands:
            return clean_alpha

        merge_gap = max(2, int(h * 0.008))
        merged_bands = [list(raw_bands[0])]
        for y0, y1 in raw_bands[1:]:
            if (y0 - merged_bands[-1][1]) <= merge_gap:
                merged_bands[-1][1] = y1
            else:
                merged_bands.append([y0, y1])

        row_counts = np.sum(bin_ink > 0, axis=1).astype(np.float32)
        sigma_y = max(1.5, h * 0.008)
        prof = cv2.GaussianBlur(row_counts[:, None], (1, 0), sigmaX=0, sigmaY=sigma_y).ravel()
        if float(prof.max()) <= 0.0:
            return clean_alpha

        # 2. Subdividir cualquier banda contigua que contenga multiples picos unidos
        valid_bands = self._split_projection_bands(merged_bands, row_counts, prof, h, total_ink)
        if not valid_bands:
            return clean_alpha

        # Descartar residuo superior de cabecera impresa en y1 <= 0.28*h si hay bandas mayores
        max_band_area = max(b[2] for b in valid_bands)
        while (
            len(valid_bands) >= 2
            and valid_bands[0][1] <= int(h * 0.28)
            and (valid_bands[0][2] < max_band_area * 0.50 or len(valid_bands) >= 5)
        ):
            valid_bands.pop(0)

        target_y0, target_y1, _ = valid_bands[-1] if len(valid_bands) >= 4 else valid_bands[0]

        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_ink, 8)
        if num_l <= 1:
            return clean_alpha

        band_h = max(1, target_y1 - target_y0 + 1)
        max_comp_h = max(int(band_h * 1.65), int(h * 0.30))
        out_alpha = np.zeros_like(clean_alpha)

        for i in range(1, num_l):
            ch = stats[i][3]
            area = stats[i][4]
            if area < 6:
                continue
            comp_mask = labels == i
            in_band = int(np.count_nonzero(comp_mask[target_y0 : target_y1 + 1, :]))
            if in_band == 0:
                continue
            frac = in_band / float(area)
            if frac >= 0.65 and ch <= max_comp_h:
                out_alpha[comp_mask] = clean_alpha[comp_mask]
            elif ch > max_comp_h:
                band_slice = comp_mask[target_y0 : target_y1 + 1, :]
                out_alpha[target_y0 : target_y1 + 1, :][band_slice] = clean_alpha[
                    target_y0 : target_y1 + 1, :
                ][band_slice]

        if int(np.count_nonzero(out_alpha > 25)) >= 80:
            return out_alpha
        return clean_alpha

    @staticmethod
    def _separate_by_ink_density(alpha, norm_dark):
        """
        Cuando el sello es gris/tenue y la firma manuscrita tiene mayor densidad
        de tinta, aisla los trazos oscuros mediante reconstruccion por conectividad.
        """
        ink_mask = alpha > 25
        total_ink = int(np.count_nonzero(ink_mask))
        if total_ink < 150:
            return alpha, False

        vals = norm_dark[ink_mask]
        p30 = float(np.percentile(vals, 30))
        p90 = float(np.percentile(vals, 90))

        if (p90 - p30) < 45.0 or p90 < 145.0:
            return alpha, False

        dark_thresh = max(p30 + 0.45 * (p90 - p30), 115.0)
        seed = ink_mask & (norm_dark >= dark_thresh)
        if int(np.count_nonzero(seed)) < 80:
            return alpha, False

        bin_ink = (alpha > 30).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_ink, 8)
        if num_labels <= 1:
            return alpha, False

        seed_dilated = (
            cv2.dilate(
                seed.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            > 0
        )

        out_alpha = np.zeros_like(alpha)
        for i in range(1, num_labels):
            area = int(stats[i][4])
            if area < 8:
                continue
            comp_mask = labels == i
            seed_hits = int(np.count_nonzero(seed & comp_mask))
            if seed_hits == 0:
                continue
            if seed_hits >= max(12, int(area * 0.22)) or (area <= 1500 and seed_hits >= 10):
                out_alpha[comp_mask] = alpha[comp_mask]
            elif seed_hits >= 40:
                local_keep = comp_mask & seed_dilated
                out_alpha[local_keep] = alpha[local_keep]

        surviving = int(np.count_nonzero(out_alpha > 25))
        min_keep = max(120, int(alpha.shape[0] * alpha.shape[1] * 0.002))
        if surviving >= min_keep and surviving <= int(total_ink * 0.88):
            return out_alpha, True
        return alpha, False

    @staticmethod
    def _find_horizontal_bands(bin_img):
        """Segmenta una mascara binaria en bandas horizontales usando valles de proyeccion."""
        h, w = bin_img.shape[:2]
        row_counts = np.sum(bin_img > 0, axis=1)
        empty_thresh = max(1, int(w * 0.002))

        bands = []
        in_band = False
        start_y = 0
        for y in range(h):
            if row_counts[y] > empty_thresh and not in_band:
                in_band = True
                start_y = y
            elif row_counts[y] <= empty_thresh and in_band:
                if y - start_y >= 6:
                    bands.append((start_y, y))
                in_band = False
        if in_band and h - start_y >= 6:
            bands.append((start_y, h))
        return bands

    def _separate_by_stamp_structure(self, alpha):
        """
        Fallback estructural para sellos sin subrayados apilados: descarta bandas
        tipograficas de cabecera/pie y etiquetas impresas para aislar manuscrito.
        """
        h, w = alpha.shape[:2]
        if h < 80 or w < 120:
            return alpha

        bin_ink = (alpha > 25).astype(np.uint8)
        total_ink = int(np.count_nonzero(bin_ink))
        if total_ink < 150:
            return alpha

        bands = self._find_horizontal_bands(bin_ink)
        if len(bands) < 3:
            return alpha

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_ink, 8)
        if num_labels <= 1:
            return alpha

        band_infos: list[_StampBand] = []
        for y0, y1 in bands:
            comps: list[_StampComponent] = []
            for i in range(1, num_labels):
                cx, cy, cw, ch, area = stats[i]
                if area < 8:
                    continue
                mid_y = cy + ch / 2.0
                if y0 <= mid_y < y1:
                    comps.append(_StampComponent(i, int(cx), int(cy), int(cw), int(ch), int(area)))
            if not comps:
                continue

            max_cw = max(c.w for c in comps)
            band_infos.append(_StampBand(y0, y1, (y0 + y1) / 2.0, comps, max_cw))

        if len(band_infos) < 2:
            return alpha

        kept_bands: list[_StampBand] = []
        for b in band_infos:
            rel_mid = b.mid / float(h)
            has_wide_handwriting = b.max_cw >= max(36, int(w * 0.08))
            is_header_printed = (
                rel_mid < 0.28 and not has_wide_handwriting and len(b.comps) >= 4
            )
            is_footer_legal = (
                rel_mid > 0.72 and not has_wide_handwriting and len(b.comps) >= 5
            )
            if is_header_printed or is_footer_legal:
                continue
            kept_bands.append(b)

        if not kept_bands:
            return alpha

        out_alpha = np.zeros_like(alpha)
        for b in kept_bands:
            comps = b.comps
            large_comps = [
                c
                for c in comps
                if c.w >= max(24, int(w * 0.025)) or c.h >= max(22, int(h * 0.055))
            ]
            if not large_comps:
                continue

            right_hand_comps = [c for c in large_comps if c.x >= int(w * 0.14)]
            ms_start_x = min(c.x for c in right_hand_comps) if right_hand_comps else 0

            for comp in comps:
                if (
                    ms_start_x >= int(w * 0.16)
                    and (comp.x + comp.w) < (ms_start_x - max(8, int(w * 0.015)))
                    and comp.h <= max(26, int(h * 0.06))
                    and comp.w <= max(40, int(w * 0.06))
                ):
                    continue
                out_alpha[labels == comp.label] = alpha[labels == comp.label]

        surviving = int(np.count_nonzero(out_alpha > 25))
        if surviving >= max(120, int(total_ink * 0.08)):
            return out_alpha
        return alpha

    @staticmethod
    def _detect_layout_b_band(
        all_lines: list[tuple[float, int, int]],
        interior_lines: list[tuple[float, int, int]],
        h: int,
        w: int,
    ) -> _StampSignatureBand | None:
        if len(interior_lines) < 4:
            return None
        l0, l1, l2, l3 = interior_lines[:4]
        x0_spread = max(ln[1] for ln in (l0, l1, l2, l3)) - min(
            ln[1] for ln in (l0, l1, l2, l3)
        )
        diffs = [l1[0] - l0[0], l2[0] - l1[0], l3[0] - l2[0]]
        dy = float(np.median(diffs))
        if not (
            x0_spread <= w * 0.12
            and (h * 0.055) <= dy <= (h * 0.18)
            and min(diffs) >= dy * 0.60
        ):
            return None
        y_base = None
        for ln in all_lines:
            if (l3[0] + 0.65 * dy) <= ln[0] <= (l3[0] + 1.35 * dy):
                y_base = int(round(ln[0]))
                break
        if y_base is None:
            y_base = int(round(l3[0] + dy))

        y_top = max(0, int(round(l3[0] + 2)))
        y_bot = min(h - 1, int(round(y_base + max(4.0, dy * 0.14))))
        min_x0 = min(ln[1] for ln in (l0, l1, l2, l3))
        x_min = max(0, int(round(min_x0 - w * 0.032)))
        return _StampSignatureBand("layout_b", y_top, y_bot, y_base, x_min, dy)

    @staticmethod
    def _detect_layout_a_band(
        interior_lines: list[tuple[float, int, int]], h: int, w: int
    ) -> _StampSignatureBand | None:
        cand_a = [
            idx for idx, ln in enumerate(interior_lines) if (h * 0.14) <= ln[0] <= (h * 0.44)
        ]
        if not cand_a:
            return None
        chosen_idx = None
        for idx in cand_a:
            if idx + 1 < len(interior_lines):
                gap_next = interior_lines[idx + 1][0] - interior_lines[idx][0]
                if (h * 0.055) <= gap_next <= (h * 0.14):
                    chosen_idx = idx
                    break
        if chosen_idx is None:
            for idx in cand_a:
                if interior_lines[idx][0] >= (h * 0.22):
                    chosen_idx = idx
                    break
        if chosen_idx is None:
            return None
        l0 = interior_lines[chosen_idx]
        if chosen_idx + 1 < len(interior_lines) and (
            (h * 0.055) <= (interior_lines[chosen_idx + 1][0] - l0[0]) <= (h * 0.16)
        ):
            dy = float(interior_lines[chosen_idx + 1][0] - l0[0])
        else:
            dy = float(h * 0.082)
        y_base = int(round(l0[0]))
        y_top = max(0, int(round(y_base - 1.40 * dy)))
        y_bot = min(h - 1, int(round(y_base + 0.24 * dy)))
        min_interior_x0 = min(ln[1] for ln in interior_lines[chosen_idx:])
        x_min = max(0, int(round(min(min_interior_x0, w * 0.25) - w * 0.005)))
        return _StampSignatureBand("layout_a", y_top, y_bot, y_base, x_min, dy)

    @classmethod
    def _detect_stamp_signature_band(cls, alpha) -> _StampSignatureBand | None:
        """
        Detecta deterministicamente la banda (layout, y_top, y_bot, y_base, x_min, dy)
        de la fila de firma usando los subrayados horizontales impresos del sello original.
        """
        h, w = alpha.shape[:2]
        if h < 120 or w < 180:
            return None

        bin_ink = (alpha > 25).astype(np.uint8)
        kh = max(55, int(w * 0.14))
        hlines = cls._detect_horizontal_lines_mask(bin_ink, kh)
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(hlines, 8)
        segs = []
        min_lw = int(w * 0.16)
        for i in range(1, num_l):
            lx, ly, lw, lh, area = stats[i]
            # Tolerar lineas ligeramente inclinadas (<= 6.5 grados) con grosor fino de subrayado
            if (
                lw >= min_lw
                and lh <= max(12, int(lw * 0.14))
                and (area / float(max(1, lw))) <= 8.0
            ):
                segs.append((float(ly + lh / 2.0), int(lx), int(lx + lw)))

        if not segs:
            return None
        segs.sort(key=lambda s: s[0])

        # Agrupar segmentos horizontales cercanos verticalmente (<= 10px)
        all_lines: list[tuple[float, int, int]] = []
        for y_c, x0, x1 in segs:
            if all_lines and abs(y_c - all_lines[-1][0]) <= 10.0:
                prev_y, prev_x0, prev_x1 = all_lines[-1]
                all_lines[-1] = ((prev_y + y_c) * 0.5, min(prev_x0, x0), max(prev_x1, x1))
            else:
                all_lines.append((y_c, x0, x1))

        interior_lines = [
            ln
            for ln in all_lines
            if ln[1] >= int(w * 0.12) and int(h * 0.14) <= ln[0] <= int(h * 0.92)
        ]

        # Caso 1: Layout B (RECIBI CONFORME): >= 4 subrayados interiores alineados a la izquierda
        layout_b = cls._detect_layout_b_band(all_lines, interior_lines, h, w)
        if layout_b is not None:
            return layout_b

        # Caso 2: Layout A (ENTREGADO EN DOMICILIO): primera linea que forme pila de formulario
        return cls._detect_layout_a_band(interior_lines, h, w)

    @staticmethod
    def _erase_baseline_underline(alpha, y_base):
        """
        Elimina fragmentos horizontales residuales sobre la linea base y_base +- 2px
        preservando los trazos manuscritos que la cruzan o descansan sobre ella.
        """
        h, w = alpha.shape[:2]
        y0 = max(0, int(y_base) - 2)
        y1 = min(h, int(y_base) + 3)
        if y0 >= y1:
            return alpha

        bin_ink = (alpha > 25).astype(np.uint8)
        outside_ink = bin_ink.copy()
        outside_ink[y0:y1, :] = 0
        crossing_guard = (
            cv2.dilate(
                outside_ink,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)),
            )
            > 0
        )

        out = alpha.copy()
        erase_band = (~crossing_guard[y0:y1, :]) & (bin_ink[y0:y1, :] > 0)
        out[y0:y1, :][erase_band] = 0
        return out

    @staticmethod
    def _extract_band_from_mask(alpha, y_top, y_bot, x_min=0, hard_y_top=None, hard_y_bot=None):
        """
        Extrae los componentes de tinta pertenecientes a [y_top, y_bot] y x >= x_min,
        protegiendo ascendentes/descendentes y aplicando limites verticales estrictos.
        """
        h, w = alpha.shape[:2]
        y_top = max(0, int(y_top))
        y_bot = min(h - 1, int(y_bot))
        x_min = max(0, min(w - 1, int(x_min)))
        if y_top >= y_bot:
            return alpha

        bin_ink = (alpha > 25).astype(np.uint8)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_ink, 8)
        if num_l <= 1:
            return alpha

        band_h = max(1, y_bot - y_top + 1)
        max_comp_h = max(int(band_h * 1.65), int(h * 0.28))
        out = np.zeros_like(alpha)

        for i in range(1, num_l):
            cx, _, cw, ch, area = stats[i]
            if area < 6:
                continue
            if (cx + cw) <= x_min or (cx + cw / 2.0) < x_min:
                continue
            comp_mask = labels == i
            in_band = int(np.count_nonzero(comp_mask[y_top : y_bot + 1, x_min:]))
            if in_band == 0:
                continue
            frac = in_band / float(area)
            if frac >= 0.70 and ch <= max_comp_h:
                out[comp_mask] = alpha[comp_mask]
            else:
                band_slice = comp_mask[y_top : y_bot + 1, x_min:]
                out[y_top : y_bot + 1, x_min:][band_slice] = alpha[y_top : y_bot + 1, x_min:][
                    band_slice
                ]

        if x_min > 0:
            out[:, :x_min] = 0
        if hard_y_top is not None and int(hard_y_top) > 0:
            out[: int(hard_y_top), :] = 0
        if hard_y_bot is not None and int(hard_y_bot) + 1 < h:
            out[int(hard_y_bot) + 1 :, :] = 0
        return out

    def _isolate_layout_b_band(
        self, alpha: np.ndarray, anchor: _StampSignatureBand
    ) -> np.ndarray | None:
        clean = self._remove_residual_underlines(alpha)
        clean = self._erase_baseline_underline(clean, anchor.y_base)
        clean = self._erase_baseline_underline(clean, anchor.y_top)
        band_alpha = np.zeros_like(alpha)
        band_alpha[anchor.y_top : anchor.y_bot + 1, anchor.x_min :] = clean[
            anchor.y_top : anchor.y_bot + 1, anchor.x_min :
        ]
        band_alpha = self._remove_residual_underlines(band_alpha)
        if int(np.count_nonzero(band_alpha > 25)) >= 120:
            return band_alpha
        return None

    def _isolate_with_neural(
        self,
        roi: np.ndarray,
        alpha: np.ndarray,
        norm_dark: np.ndarray,
        neural_separator,
        anchor: _StampSignatureBand | None,
    ) -> np.ndarray | None:
        hw_alpha, ok = neural_separator.predict_handwriting_mask(
            roi,
            alpha,
            norm_dark,
            high_thresh=0.40,
            low_thresh=0.18,
        )
        if not ok:
            return None
        hw_clean = self._remove_residual_underlines(hw_alpha)
        if anchor is None:
            return self.select_signature_row_from_handwriting(hw_clean)

        h_img = alpha.shape[0]
        y_pure_top = max(0, int(round(anchor.y_base - 1.02 * anchor.dy)))
        hard_y_top = max(0, int(round(anchor.y_base - 1.50 * anchor.dy)))
        hard_y_bot = min(h_img - 1, int(round(anchor.y_base + max(8.0, anchor.dy * 0.28))))
        raw_clean = self._erase_baseline_underline(
            self._remove_residual_underlines(alpha), anchor.y_base
        )
        hw_clean = self._erase_baseline_underline(hw_clean, anchor.y_base)
        merged = hw_clean.copy()
        y_pure_bot = min(h_img, anchor.y_base + 5)
        if y_pure_top < y_pure_bot:
            merged[y_pure_top:y_pure_bot, anchor.x_min :] = np.maximum(
                merged[y_pure_top:y_pure_bot, anchor.x_min :],
                raw_clean[y_pure_top:y_pure_bot, anchor.x_min :],
            )
        for candidate in (merged, raw_clean):
            band_alpha = self._extract_band_from_mask(
                candidate,
                anchor.y_top,
                anchor.y_bot,
                x_min=anchor.x_min,
                hard_y_top=hard_y_top,
                hard_y_bot=hard_y_bot,
            )
            if int(np.count_nonzero(band_alpha > 25)) >= 120:
                return band_alpha
        return self.select_signature_row_from_handwriting(hw_clean)

    def isolate_handwriting_in_stamp(self, roi, alpha, norm_dark, neural_separator=None):
        """
        Aisla exclusivamente los trazos manuscritos dentro de un sello.
        Ancla la fila de firma usando la geometria de subrayados del sello original
        cuando esta disponible, combinada con la mascara neuronal de tinta manuscrita.
        """
        anchor = self._detect_stamp_signature_band(alpha)

        if anchor is not None and anchor.layout == "layout_b":
            band_alpha = self._isolate_layout_b_band(alpha, anchor)
            if band_alpha is not None:
                return band_alpha

        if neural_separator is not None and neural_separator.is_available():
            neural_out = self._isolate_with_neural(roi, alpha, norm_dark, neural_separator, anchor)
            if neural_out is not None:
                return neural_out

        step1 = self.suppress_colored_stamp(roi, alpha, norm_dark)
        step3, density_applied = self._separate_by_ink_density(step1, norm_dark)
        out = self._separate_by_stamp_structure(step3 if density_applied else step1)
        if anchor is not None:
            hard_y_top = max(0, int(round(anchor.y_base - 1.50 * anchor.dy)))
            hard_y_bot = min(
                alpha.shape[0] - 1, int(round(anchor.y_base + max(11.0, anchor.dy * 0.40)))
            )
            out = self._remove_residual_underlines(out)
            out = self._erase_baseline_underline(out, anchor.y_base)
            band_out = self._extract_band_from_mask(
                out,
                anchor.y_top,
                anchor.y_bot,
                x_min=anchor.x_min,
                hard_y_top=hard_y_top,
                hard_y_bot=hard_y_bot,
            )
            if int(np.count_nonzero(band_out > 25)) >= 120:
                return band_out
        return out
