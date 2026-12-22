"""Normalizacion de orientacion de paginas (0, 90, 180, 270 grados)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from app.application.ports import SignatureDetectorPort
from app.domain import geometry
from app.domain.models import DetectionCandidate, OrientationOutcome

_SIGNATURE_LIKE = ("firma", "sello", "datos_manuscritos")


class OrientationNormalizer:
    """
    Detecta y normaliza la orientacion de paginas de documentos (0, 90, 180, 270 grados)
    para que las actas y facturas se procesen siempre en orientacion de lectura horizontal
    estandar. Implementa `OrientationNormalizerPort`.
    """

    @staticmethod
    def is_sideways(detections: Sequence[DetectionCandidate], image_shape) -> bool:
        """
        Retorna True si las detecciones indican que el documento esta escaneado
        en vertical-apaisado (rotado 90 o 270 grados).
        """
        img_h, img_w = image_shape[:2]
        has_vertical_signature = False
        has_sideways_acta = False

        for d in detections:
            cls = d.class_key
            _, _, w, h = d.bbox
            # Firmas, sellos o manuscritos con orientacion vertical invertida (h > w)
            if cls in _SIGNATURE_LIKE and h >= 80 and (h / max(1, w)) >= 1.35:
                has_vertical_signature = True
            # Acta de entrega con aspecto vertical anomalo
            if cls == "acta_entrega" and (w / max(1, h)) <= 0.88 and img_h >= img_w:
                has_sideways_acta = True

        return has_vertical_signature or has_sideways_acta

    @staticmethod
    def is_upside_down(detections: Sequence[DetectionCandidate], image_shape) -> bool:
        """
        Retorna True si las detecciones indican que el documento esta de cabeza (180 grados).
        En actas estandar, la firma/sello siempre reside en la mitad inferior (rel_y > 0.50).
        Si solo aparece en la franja superior (rel_y < 0.35) y no hay nada abajo, el documento
        esta invertido.
        """
        acta = [d for d in detections if d.class_key == "acta_entrega"]
        if acta:
            _, ay, _, ah = acta[0].bbox
        else:
            _, ay, _, ah = 0, 0, image_shape[1], image_shape[0]

        signatures = [
            d
            for d in detections
            if d.class_key in ("firma", "sello") and d.confidence >= 0.15
        ]
        if not signatures:
            return False

        # Si todas las firmas detectadas estan en el primer tercio superior de la pagina
        all_top = all((s.bbox.y - ay) < (ah * 0.35) for s in signatures)
        # Y no hay ninguna firma en el cuadrante inferior
        none_bottom = not any((s.bbox.y - ay) > (ah * 0.55) for s in signatures)

        return all_top and none_bottom

    @staticmethod
    def _has_horizontal_content(detections: Sequence[DetectionCandidate]) -> bool:
        """Retorna True si existe al menos una firma, sello o manuscrito horizontal valido."""
        for det in detections:
            if det.class_key not in _SIGNATURE_LIKE:
                continue
            if det.confidence < 0.15:
                continue
            _, _, bw, bh = det.bbox
            if (bw / max(1, bh)) >= 0.80:
                return True
        return False

    def normalize(
        self, image_rgb: np.ndarray, detector: SignatureDetectorPort
    ) -> OrientationOutcome:
        """
        Evalua si la imagen necesita rotacion y retorna la imagen rotada junto con las
        detecciones optimizadas en la orientacion correcta.
        """
        raw_dets = detector.detect(image_rgb)

        rotations_to_test = []

        if self.is_sideways(raw_dets, image_rgb.shape):
            rotations_to_test = [
                (cv2.ROTATE_90_CLOCKWISE, 90),
                (cv2.ROTATE_90_COUNTERCLOCKWISE, 270),
            ]
        elif self.is_upside_down(raw_dets, image_rgb.shape):
            rotations_to_test = [(cv2.ROTATE_180, 180)]

        if not rotations_to_test:
            return OrientationOutcome(image_rgb, tuple(raw_dets), 0)

        has_upright_acta = any(
            d.class_key == "acta_entrega" and d.confidence >= 0.50
            for d in raw_dets
        )
        best_img = image_rgb
        best_dets = raw_dets
        best_angle = 0
        best_score = self._evaluate_detections_quality(raw_dets, image_rgb.shape)

        for rot_code, angle in rotations_to_test:
            cand_img = cv2.rotate(image_rgb, rot_code)
            cand_dets = detector.detect(cand_img)
            if has_upright_acta and not self._has_horizontal_content(cand_dets):
                continue
            cand_score = self._evaluate_detections_quality(cand_dets, cand_img.shape)

            if cand_score > best_score:
                best_score = cand_score
                best_img = cand_img
                best_dets = cand_dets
                best_angle = angle

        return OrientationOutcome(best_img, tuple(best_dets), best_angle)

    @staticmethod
    def _containment_in_any(box, targets) -> float:
        best = 0.0
        for target in targets:
            best = max(best, geometry.containment_ratio(box, target))
        return best

    @staticmethod
    def _sorted_by_class(
        detections: Sequence[DetectionCandidate], class_key: str
    ) -> list[DetectionCandidate]:
        return sorted(
            (d for d in detections if d.class_key == class_key),
            key=lambda d: d.confidence,
            reverse=True,
        )

    @staticmethod
    def _relative_center_y(bbox, ay: int, ah: int) -> float:
        _, by, _, bh = bbox
        return (by + bh * 0.5 - ay) / max(1.0, float(ah))

    @classmethod
    def _score_firmas(
        cls,
        firmas: Sequence[DetectionCandidate],
        sellos: Sequence[DetectionCandidate],
        ay: int,
        ah: int,
    ) -> float:
        sello_boxes = [s.bbox for s in sellos]
        kept_firmas: list[DetectionCandidate] = []
        for f in firmas:
            if any(geometry.compute_iou(f.bbox, kf.bbox) >= 0.40 for kf in kept_firmas):
                continue
            kept_firmas.append(f)
            if len(kept_firmas) >= 2:
                break

        score = 0.0
        for f in kept_firmas:
            conf = f.confidence
            _, _, bw, bh = f.bbox
            ratio = bw / max(1, bh)
            rel_y = cls._relative_center_y(f.bbox, ay, ah)
            contained = cls._containment_in_any(f.bbox, sello_boxes) >= 0.70

            if conf < 0.22 and contained:
                score += conf * 1.5
                continue

            scale = min(1.0, conf / 0.22)
            score += conf * 3.0
            if ratio >= 1.5:
                score += 2.0 * scale
            elif ratio < 0.8:
                score -= 2.0

            if ratio >= 0.8:
                if rel_y >= 0.48:
                    score += 1.5 * scale
                elif rel_y < 0.35:
                    score -= 1.0
        return score

    @classmethod
    def _score_sello(cls, sellos: Sequence[DetectionCandidate], ay: int, ah: int) -> float:
        if not sellos:
            return 0.0
        s0 = sellos[0]
        s_conf = s0.confidence
        s_rel_y = cls._relative_center_y(s0.bbox, ay, ah)
        score = s_conf * 1.6
        if s_rel_y >= 0.45:
            score += 0.4
        elif s_conf < 0.20 and s_rel_y < 0.40:
            score -= 0.5
        return score

    @classmethod
    def _score_manuscritos(
        cls, manuscritos: Sequence[DetectionCandidate], ay: int, ah: int
    ) -> float:
        if not manuscritos:
            return 0.0
        m0 = manuscritos[0]
        m_rel_y = cls._relative_center_y(m0.bbox, ay, ah)
        score = m0.confidence * 1.5
        if m_rel_y >= 0.48:
            score += 1.2
        elif m_rel_y < 0.40:
            score -= 0.8

        extra_bottom = 0
        for m in manuscritos[1:]:
            if cls._relative_center_y(m.bbox, ay, ah) >= 0.48:
                score += 0.25
                extra_bottom += 1
                if extra_bottom >= 2:
                    break
        return score

    @classmethod
    def _evaluate_detections_quality(
        cls, detections: Sequence[DetectionCandidate], image_shape
    ) -> float:
        """Puntua que tan valida y natural es la orientacion de las detecciones."""
        score = 0.0
        h, w = image_shape[:2]

        actas = cls._sorted_by_class(detections, "acta_entrega")
        if actas:
            _, ay, aw, ah = actas[0].bbox
            a_conf = actas[0].confidence
            a_ratio = aw / max(1, ah)
            score += a_conf * 2.0 + (1.0 if 1.1 <= a_ratio <= 1.6 else 0.0)
        else:
            _, ay, _, ah = 0, 0, w, h

        firmas = cls._sorted_by_class(detections, "firma")
        sellos = cls._sorted_by_class(detections, "sello")
        manuscritos = cls._sorted_by_class(detections, "datos_manuscritos")

        score += cls._score_firmas(firmas, sellos, ay, ah)
        score += cls._score_sello(sellos, ay, ah)
        score += cls._score_manuscritos(manuscritos, ay, ah)
        return score
