"""Scoring, region gating and conservative merging of immutable detections."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from app.domain.enums import (
    FORM_CLASSES,
    HANDWRITTEN_CLASSES,
    SIGNATURE_AND_STAMP_CLASSES,
    SIGNATURE_CLASSES,
    STAMP_CLASSES,
    DetectionDecision,
)
from app.domain.geometry import (
    bbox_area,
    compute_iou,
    containment_ratio,
    relative_center_in_container,
)
from app.domain.models import DecisionOutcome, DetectionCandidate


@dataclass(frozen=True, slots=True)
class DecisionPolicyConfig:
    confidence_threshold: float = 0.15
    decision_score_threshold: float = 0.60
    duplicate_iou_threshold: float = 0.50
    duplicate_containment_threshold: float = 0.75
    form_min_confidence: float = 0.60
    form_min_containment: float = 0.70
    form_margin_ratio: float = 0.03
    form_lower_band: float = 0.88


def order_for_export(detections: Sequence[DetectionCandidate]) -> list[DetectionCandidate]:
    return [d for d in detections if d.class_key in SIGNATURE_CLASSES] + [
        d for d in detections if d.class_key in STAMP_CLASSES
    ]


def select_primary(detections: Sequence[DetectionCandidate]) -> DetectionCandidate | None:
    ordered = order_for_export(detections)
    return ordered[0] if ordered else None


class DecisionPolicy:
    def __init__(self, config: DecisionPolicyConfig | None = None) -> None:
        self.config = config or DecisionPolicyConfig()

    @staticmethod
    def _clamp01(value: float) -> float:
        return float(max(0.0, min(1.0, value)))

    @staticmethod
    def _aspect_ratio_score(aspect_ratio: float) -> float:
        if 2.0 <= aspect_ratio <= 6.0:
            return 1.0
        if aspect_ratio < 2.0:
            return max(0.0, 1.0 - ((2.0 - aspect_ratio) / 1.5))
        return max(0.0, 1.0 - ((aspect_ratio - 6.0) / 4.0))

    def _geometry_score(self, detection: DetectionCandidate) -> float:
        _, _, width, height = detection.bbox
        if width <= 0 or height <= 0:
            return 0.0
        aspect_score = self._aspect_ratio_score(width / height)
        if detection.class_key not in STAMP_CLASSES and width > 1500:
            width_penalty = min(0.60, (width - 1500) / 1500)
            aspect_score = max(0.0, aspect_score - width_penalty)
        area_score = self._clamp01(bbox_area(detection.bbox) / 120000)
        return self._clamp01((aspect_score * 0.6) + (area_score * 0.4))

    def score_candidate(self, detection: DetectionCandidate, quality_score: float) -> float:
        return round(
            detection.confidence * 0.65
            + quality_score * 0.25
            + self._geometry_score(detection) * 0.10,
            4,
        )

    def _score(self, detection: DetectionCandidate, quality: float) -> DetectionCandidate:
        score = self.score_candidate(detection, quality)
        return replace(
            detection,
            confidence=round(detection.confidence, 4),
            final_score=score,
            decision=(
                DetectionDecision.ACCEPTED
                if score >= self.config.decision_score_threshold
                else DetectionDecision.REVIEW_REQUIRED
            ),
        )

    def _duplicate_reason(self, candidate: DetectionCandidate, selected: DetectionCandidate):
        iou = compute_iou(candidate.bbox, selected.bbox)
        containment = max(
            containment_ratio(candidate.bbox, selected.bbox),
            containment_ratio(selected.bbox, candidate.bbox),
        )
        if iou >= self.config.duplicate_iou_threshold:
            return f"same_class_iou_{iou:.2f}"
        if containment >= self.config.duplicate_containment_threshold:
            return f"same_class_contained_{containment:.2f}"
        return None

    @staticmethod
    def _merge(target: DetectionCandidate, source: DetectionCandidate) -> DetectionCandidate:
        polygon = target.polygon + source.polygon if target.polygon and source.polygon else None
        return replace(target, bbox=target.bbox.union(source.bbox), polygon=polygon)

    @staticmethod
    def _suppress(
        detection: DetectionCandidate,
        reason: str,
        box=None,
        *,
        decision: DetectionDecision = DetectionDecision.SUPPRESSED_DUPLICATE,
    ) -> DetectionCandidate:
        return replace(
            detection,
            suppression_reason=reason,
            suppressed_by=box,
            decision=decision,
        )

    @staticmethod
    def _spurious(detection):
        bw, bh = detection.bbox.width, detection.bbox.height
        if detection.class_key in SIGNATURE_AND_STAMP_CLASSES:
            if bw < 70 or bh < 18 or bbox_area(detection.bbox) < 1500:
                return f"spurious_micro_fragment_{bw}x{bh}"
            if detection.class_key in SIGNATURE_CLASSES and bh >= 120 and bw / max(1, bh) < 0.35:
                return f"spurious_vertical_strip_{bw}x{bh}"
        return None

    def _expanded_form_box(self, form):
        x, y, w, h = form.bbox
        margin = self.config.form_margin_ratio
        return (x - w * margin, y - h * margin, w * (1 + 2 * margin), h * (1 + 2 * margin))

    def _trusted_forms(self, detections):
        forms = [
            d
            for d in detections
            if d.class_key in FORM_CLASSES
            and d.confidence >= self.config.form_min_confidence
            and d.bbox.height > 0
            and 0.9 <= d.bbox.width / d.bbox.height <= 2.2
        ]
        return sorted(forms, key=lambda d: d.confidence, reverse=True)

    def _region_filter(self, detections, forms, anchors):
        if not forms:
            return list(detections), []

        form_regions = []
        for form in forms:
            expanded = self._expanded_form_box(form)
            has_upper = any(
                d.class_key in SIGNATURE_CLASSES
                and not self._spurious(d)  # un microfragmento no ancla la regla B (M-06)
                and containment_ratio(d.bbox, expanded) >= self.config.form_min_containment
                and 0.45
                <= relative_center_in_container(d.bbox, form.bbox)[1]
                <= self.config.form_lower_band
                for d in anchors
            )
            form_regions.append((form, expanded, has_upper))

        inside, outside = [], []
        for d in detections:
            if d.class_key not in SIGNATURE_CLASSES | HANDWRITTEN_CLASSES:
                inside.append(d)
                continue
            accepted_in_form = any(
                containment_ratio(d.bbox, expanded) >= self.config.form_min_containment
                and not (
                    has_upper
                    and relative_center_in_container(d.bbox, form.bbox)[1]
                    > self.config.form_lower_band
                )
                for form, expanded, has_upper in form_regions
            )
            if accepted_in_form:
                inside.append(d)
            else:
                outside.append(
                    self._suppress(
                        d,
                        "out_of_form_region",
                        decision=DetectionDecision.SUPPRESSED_OUT_OF_FORM_REGION,
                    )
                )
        return inside, outside

    def evaluate(
        self,
        detections: Sequence[DetectionCandidate],
        quality_score: float,
        support_detections: Sequence[DetectionCandidate] = (),
        *,
        restrict_to_form: bool = True,
    ) -> DecisionOutcome:
        scored = [
            self._score(d, quality_score)
            for d in detections
            if d.confidence >= self.config.confidence_threshold
        ]
        forms = self._trusted_forms(scored) if restrict_to_form else []
        inside, outside = self._region_filter(scored, forms, scored)
        support, _ = self._region_filter(
            [self._score(d, quality_score) for d in support_detections], forms, scored
        )
        out_of_region = []
        for d in sorted(outside, key=lambda d: d.final_score, reverse=True):
            if d.class_key not in SIGNATURE_CLASSES or self._spurious(d):
                continue
            if not any(self._duplicate_reason(d, kept) for kept in out_of_region):
                out_of_region.append(d)
        selected, suppressed = self._deduplicate(inside, support, forms)
        return DecisionOutcome(tuple(selected), tuple(outside + suppressed), tuple(out_of_region))

    def _deduplicate(self, detections, support, forms):
        selected, suppressed = self._resolve_initial_duplicates(detections)
        self._promote_manuscript_fallback(selected, suppressed, forms)
        selected = self._absorb_manuscript_blocks(selected, suppressed)
        self._absorb_enclosing_support(selected, support, suppressed)
        kept = self._deduplicate_post_merge_signatures(selected, suppressed)
        non_sigs = [cand for cand in selected if cand.class_key not in SIGNATURE_CLASSES]
        return sorted(non_sigs + kept, key=lambda s: s.final_score, reverse=True), suppressed

    def _find_conflict(
        self, candidate: DetectionCandidate, selected: Sequence[DetectionCandidate]
    ) -> tuple[DetectionCandidate | None, int | None, str | None]:
        key = candidate.class_key
        is_signature = key in SIGNATURE_AND_STAMP_CLASSES
        for index, accepted in enumerate(selected):
            accepted_key = accepted.class_key
            reason = self._duplicate_reason(candidate, accepted) if key == accepted_key else None
            if not reason and key in SIGNATURE_CLASSES and accepted_key in STAMP_CLASSES:
                containment = containment_ratio(candidate.bbox, accepted.bbox)
                if containment >= 0.70 and (
                    candidate.confidence < 0.40 or candidate.final_score < 0.65
                ):
                    reason = f"signature_contained_in_stamp_{containment:.2f}"
            if not reason and is_signature and accepted_key in HANDWRITTEN_CLASSES:
                iou = compute_iou(candidate.bbox, accepted.bbox)
                containment = containment_ratio(candidate.bbox, accepted.bbox)
                if iou >= 0.30 or containment >= 0.50:
                    has_sig = any(s.class_key in SIGNATURE_CLASSES for s in selected)
                    if has_sig or (candidate.confidence < 0.20 and accepted.confidence >= 0.50):
                        reason = f"cross_class_conflict_manuscript_iou_{iou:.2f}"
            if reason:
                return accepted, index, reason
        return None, None, None

    def _merge_compatible_duplicate(
        self, duplicate: DetectionCandidate, candidate: DetectionCandidate
    ) -> DetectionCandidate | None:
        acc_key, cand_key = duplicate.class_key, candidate.class_key
        if not (
            acc_key == cand_key
            or (acc_key in SIGNATURE_CLASSES and cand_key in HANDWRITTEN_CLASSES)
        ):
            return None
        dup_box, cand_box = duplicate.bbox, candidate.bbox
        within = dup_box.union(cand_box).width <= dup_box.width * 1.25
        encloses = acc_key == cand_key and containment_ratio(dup_box, cand_box) >= 0.80
        if encloses and within:
            min_conf = (
                max(self.config.confidence_threshold, duplicate.confidence * 0.75)
                if duplicate.confidence < 0.22
                else max(0.18, duplicate.confidence * 0.60)
            )
        else:
            min_conf = max(0.25, duplicate.confidence * 0.70)
        if within and compute_iou(cand_box, dup_box) >= 0.35 and candidate.confidence >= min_conf:
            return self._merge(duplicate, candidate)
        return None

    def _resolve_initial_duplicates(
        self, detections: Sequence[DetectionCandidate]
    ) -> tuple[list[DetectionCandidate], list[DetectionCandidate]]:
        selected: list[DetectionCandidate] = []
        suppressed: list[DetectionCandidate] = []
        for candidate in sorted(detections, key=lambda d: d.final_score, reverse=True):
            spurious_reason = self._spurious(candidate)
            if spurious_reason:
                suppressed.append(self._suppress(candidate, spurious_reason, candidate.bbox))
                continue
            duplicate, duplicate_index, reason = self._find_conflict(candidate, selected)
            if duplicate is None or duplicate_index is None or reason is None:
                selected.append(candidate)
                continue
            merged = self._merge_compatible_duplicate(duplicate, candidate)
            if merged is not None:
                duplicate = merged
                selected[duplicate_index] = merged
            suppressed.append(self._suppress(candidate, reason, duplicate.bbox))
        return selected, suppressed

    def _promote_manuscript_fallback(
        self,
        selected: list[DetectionCandidate],
        suppressed: list[DetectionCandidate],
        forms: Sequence[DetectionCandidate],
    ) -> None:
        if any(s.class_key in SIGNATURE_AND_STAMP_CLASSES for s in selected):
            return
        manuscripts = []
        for manuscript in selected[:]:
            if manuscript.class_key not in HANDWRITTEN_CLASSES:
                continue
            if forms:
                enclosing = max(
                    forms,
                    key=lambda f: containment_ratio(manuscript.bbox, self._expanded_form_box(f)),
                )
                if relative_center_in_container(manuscript.bbox, enclosing.bbox)[1] < 0.35:
                    selected.remove(manuscript)
                    suppressed.append(
                        self._suppress(manuscript, "manuscript_outside_signature_zone")
                    )
                    continue
            if manuscript.bbox.width >= 120 and manuscript.bbox.height >= 22:
                manuscripts.append(manuscript)
        if not manuscripts:
            return
        actas = [s for s in selected if s.class_key in FORM_CLASSES]
        if actas and len(manuscripts) >= 2 and bbox_area(actas[0].bbox) > 0:
            in_zone = [
                m
                for m in manuscripts
                if 0.45 <= relative_center_in_container(m.bbox, actas[0].bbox)[1] <= 0.78
            ]
            if in_zone:
                manuscripts = in_zone
                center = [
                    m
                    for m in manuscripts
                    if m.bbox.width >= 200
                    and 0.25 <= relative_center_in_container(m.bbox, actas[0].bbox)[0] <= 0.62
                ]
                if center:
                    manuscripts = center
        best = max(manuscripts, key=lambda m: m.final_score)
        selected[selected.index(best)] = replace(
            best,
            class_name="Firma",
            decision=(
                DetectionDecision.ACCEPTED
                if best.final_score >= 0.35
                else DetectionDecision.REVIEW_REQUIRED
            ),
        )

    def _absorb_manuscript_blocks(
        self,
        selected: list[DetectionCandidate],
        suppressed: list[DetectionCandidate],
    ) -> list[DetectionCandidate]:
        absorbed: set[int] = set()
        for index, signature in enumerate(selected):
            if signature.class_key not in SIGNATURE_CLASSES:
                continue
            for manu_index, manuscript in enumerate(selected):
                if manuscript.class_key in HANDWRITTEN_CLASSES and (
                    self._can_absorb_manuscript_block(signature.bbox, manuscript.bbox)
                ):
                    signature = self._merge(signature, manuscript)
                    selected[index] = signature
                    absorbed.add(manu_index)
                    suppressed.append(
                        self._suppress(
                            manuscript,
                            "absorbed_into_contiguous_signature_row",
                            signature.bbox,
                        )
                    )
        return [s for i, s in enumerate(selected) if i not in absorbed]

    def _absorb_enclosing_support(
        self,
        selected: list[DetectionCandidate],
        support: Sequence[DetectionCandidate],
        suppressed: list[DetectionCandidate],
    ) -> None:
        for index, signature in enumerate(selected):
            if signature.class_key not in SIGNATURE_CLASSES:
                continue
            for candidate in support:
                if (
                    candidate.class_key not in SIGNATURE_CLASSES | HANDWRITTEN_CLASSES
                    or candidate.confidence < 0.10
                    or candidate.confidence >= self.config.confidence_threshold
                ):
                    continue
                sx, _sy, sw, sh = signature.bbox
                cx, _cy, cw, ch = candidate.bbox
                if (
                    min(sw, sh, cw, ch) <= 0
                    or containment_ratio(signature.bbox, candidate.bbox) < 0.85
                ):
                    continue
                if cx < sx - 25 or cx + cw > sx + sw + 35:
                    continue
                if signature.bbox.union(candidate.bbox).width > sw * 1.15 or ch < sh * 1.35:
                    continue
                signature = self._merge(signature, candidate)
                selected[index] = signature
                suppressed.append(
                    self._suppress(candidate, "absorbed_enclosing_support", signature.bbox)
                )

    def _deduplicate_post_merge_signatures(
        self,
        selected: Sequence[DetectionCandidate],
        suppressed: list[DetectionCandidate],
    ) -> list[DetectionCandidate]:
        kept: list[DetectionCandidate] = []
        for candidate in sorted(
            (s for s in selected if s.class_key in SIGNATURE_CLASSES),
            key=lambda s: s.final_score,
            reverse=True,
        ):
            for previous in kept:
                reason = self._duplicate_reason(candidate, previous)
                if reason:
                    suppressed.append(
                        self._suppress(candidate, f"post_merge_{reason}", previous.bbox)
                    )
                    break
            else:
                kept.append(candidate)
        actas = [s for s in selected if s.class_key in FORM_CLASSES]
        if not actas or len(kept) < 2 or actas[0].bbox.height <= 0:
            return kept
        box = actas[0].bbox
        bottom = [
            s
            for s in kept
            if relative_center_in_container(s.bbox, box)[1] >= 0.45
            and s.bbox.width >= 200
            and s.bbox.width / max(1, s.bbox.height) >= 1.8
        ]
        if not bottom:
            return kept
        best = max(bottom, key=lambda s: bbox_area(s.bbox))
        filtered: list[DetectionCandidate] = []
        for candidate in kept:
            bw, bh = candidate.bbox.width, candidate.bbox.height
            if (
                candidate not in bottom
                and relative_center_in_container(candidate.bbox, box)[1] < 0.35
                and bw < 160
                and bw / max(1, bh) < 1.45
                and bbox_area(candidate.bbox) < bbox_area(best.bbox) * 0.35
            ):
                suppressed.append(
                    self._suppress(
                        candidate, "top_corner_rubric_superseded_by_signature", best.bbox
                    )
                )
            else:
                filtered.append(candidate)
        return filtered

    @staticmethod
    def _can_absorb_manuscript_block(sig_box, manu_box):
        """Permite conservar manuscritos del mismo renglon o del renglon apilado de firma."""
        sx, sy, sw, sh = sig_box
        mx, my, mw, mh = manu_box
        if sw <= 0 or sh <= 0 or mw <= 0 or mh <= 0:
            return False

        v_overlap = max(0, min(sy + sh, my + mh) - max(sy, my))
        h_overlap = max(0, min(sx + sw, mx + mw) - max(sx, mx))
        gap_x = max(0, max(sx, mx) - min(sx + sw, mx + mw))

        # 1. Mismo renglon horizontal (ej. 'Jose David' + 'Garcia')
        same_row = (
            my <= (sy + int(sh * 0.50))
            and (v_overlap / min(sh, mh)) >= 0.50
            and (h_overlap > 0 or gap_x <= max(80, int(sh * 0.40)))
        )
        if same_row:
            return True

        # Segundo renglon apilado debajo o solapando la mitad inferior (cedula + nombre).
        gap_y = my - (sy + sh)
        union_w = max(sx + sw, mx + mw) - min(sx, mx)
        aligned_h_ratio = h_overlap / min(sw, mw)
        extends_lower_block = (
            my >= (sy + int(sh * 0.25))
            and (my + mh) >= (sy + sh - 4)
            and -int(sh * 0.65) <= gap_y <= max(18, int(sh * 0.30))
        )
        return (
            extends_lower_block
            and mh <= max(80, int(sh * 1.40))
            and aligned_h_ratio >= 0.55
            and union_w <= (sw * 1.25)
        )
