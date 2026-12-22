from app.domain.decision_policy import DecisionPolicy, DecisionPolicyConfig
from app.domain.models import BoundingBox, DetectionCandidate


def _det(class_name, confidence, bbox):
    return DetectionCandidate(
        class_name=class_name,
        class_id=1 if class_name == "Firma" else 0,
        confidence=confidence,
        bbox=BoundingBox.from_xywh(bbox),
        polygon=None,
    )


def test_suppresses_contained_signature_duplicate():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Firma", 0.8, [100, 100, 300, 100]),
        _det("Firma", 0.55, [180, 110, 120, 70]),
    ]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 1
    assert len(suppressed) == 1
    assert suppressed[0].decision == "SUPPRESSED_DUPLICATE"
    assert suppressed[0].suppression_reason.startswith("same_class_contained")


def test_does_not_suppress_different_classes():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Acta_Entrega", 0.9, [100, 100, 300, 200]),
        _det("Firma", 0.8, [130, 130, 180, 80]),
    ]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 2
    assert suppressed == []


def test_suppresses_high_iou_same_class_duplicate():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [_det("Firma", 0.9, [50, 50, 200, 80]), _det("Firma", 0.85, [60, 55, 195, 82])]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 1
    assert len(suppressed) == 1
    assert suppressed[0].suppression_reason.startswith("same_class_iou")


def test_select_primary_detection_prioritizes_firma_over_sello():
    from app.domain.decision_policy import select_primary

    ranked_detections = [
        DetectionCandidate(
            class_name="Sello", confidence=0.95, final_score=0.9, bbox=BoundingBox(0, 0, 0, 0)
        ),
        DetectionCandidate(
            class_name="Firma", confidence=0.25, final_score=0.3, bbox=BoundingBox(0, 0, 0, 0)
        ),
    ]
    primary = select_primary(ranked_detections)
    assert primary is not None
    assert primary.class_name == "Firma"
    assert primary.confidence == 0.25


def test_select_primary_detection_falls_back_to_sello_when_no_firma():
    from app.domain.decision_policy import select_primary

    ranked_detections = [
        DetectionCandidate(
            class_name="Sello", confidence=0.85, final_score=0.8, bbox=BoundingBox(0, 0, 0, 0)
        )
    ]
    primary = select_primary(ranked_detections)
    assert primary is not None
    assert primary.class_name == "Sello"


def test_select_primary_detection_returns_none_for_non_signatures():
    from app.domain.decision_policy import select_primary

    ranked_detections = [
        DetectionCandidate(
            class_name="Acta_Entrega",
            confidence=0.99,
            final_score=0.95,
            bbox=BoundingBox(0, 0, 0, 0),
        ),
        DetectionCandidate(
            class_name="Datos_Manuscritos",
            confidence=0.7,
            final_score=0.65,
            bbox=BoundingBox(0, 0, 0, 0),
        ),
    ]
    primary = select_primary(ranked_detections)
    assert primary is None


def test_suppresses_weak_signature_overlapping_manuscript_block():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Firma", 0.85, [50, 50, 200, 80]),
        _det("Datos_Manuscritos", 0.65, [200, 200, 400, 80]),
        _det("Firma", 0.22, [210, 205, 380, 70]),
    ]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 2
    selected_classes = [s.class_name for s in selected]
    assert "Firma" in selected_classes
    assert "Datos_Manuscritos" in selected_classes
    assert len(suppressed) == 1
    assert suppressed[0].class_name == "Firma"
    assert suppressed[0].confidence == 0.22
    assert suppressed[0].decision == "SUPPRESSED_DUPLICATE"
    assert "cross_class_conflict_manuscript" in suppressed[0].suppression_reason


def test_suppresses_spurious_micro_fragment():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [_det("Firma", 0.65, [100, 100, 50, 12]), _det("Firma", 0.85, [200, 200, 250, 80])]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 1
    assert selected[0].bbox == BoundingBox(200, 200, 250, 80)
    assert len(suppressed) == 1
    assert suppressed[0].decision == "SUPPRESSED_DUPLICATE"
    assert "spurious_micro_fragment" in suppressed[0].suppression_reason


def test_adopts_manuscript_endorsement_when_no_signature_present():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [_det("Datos_Manuscritos", 0.75, [150, 400, 220, 45])]
    outcome = engine.evaluate(detections, 1.0)
    selected, _suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 1
    assert selected[0].class_name == "Firma"
    assert selected[0].decision == "ACCEPTED"


def test_merges_contiguous_manuscript_row_into_signature():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Datos_Manuscritos", 0.7, [100, 200, 250, 60]),
        _det("Firma", 0.65, [300, 202, 280, 65]),
    ]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 1
    assert selected[0].class_name == "Firma"
    assert selected[0].bbox.x == 100
    assert selected[0].bbox.width == 480
    assert len(suppressed) == 1
    assert suppressed[0].suppression_reason == "absorbed_into_contiguous_signature_row"


def test_weak_outlier_duplicate_does_not_expand_bbox_or_destroy_polygon():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    poly = [[100, 100], [300, 100], [300, 180], [100, 180]]
    detections = [
        DetectionCandidate(
            class_name="Firma",
            class_id=2,
            confidence=0.42,
            bbox=BoundingBox.from_xywh([100, 100, 200, 80]),
            polygon=tuple(tuple(p) for p in poly),
        ),
        DetectionCandidate(
            class_name="Firma",
            class_id=2,
            confidence=0.16,
            bbox=BoundingBox.from_xywh([20, 102, 260, 82]),
            polygon=tuple(tuple(p) for p in [[20, 102], [280, 102], [280, 184], [20, 184]]),
        ),
    ]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 1
    assert selected[0].bbox == BoundingBox(100, 100, 200, 80)
    assert selected[0].polygon == tuple(tuple(p) for p in poly)
    assert len(suppressed) == 1


def test_post_merge_deduplication_suppresses_identical_merged_signatures():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Firma", 0.43, [400, 200, 220, 60]),
        _det("Firma", 0.28, [260, 202, 220, 60]),
        _det("Datos_Manuscritos", 0.25, [240, 200, 380, 62]),
    ]
    outcome = engine.evaluate(detections, 1.0)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    firmas = [s for s in selected if s.class_name == "Firma"]
    assert len(firmas) == 1
    assert any(s.suppression_reason.startswith("post_merge_") for s in suppressed)


def test_suppresses_reverse_contained_signature_duplicate():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Firma", 0.242, [896, 1281, 579, 170]),
        _det("Firma", 0.174, [723, 1294, 1035, 182]),
    ]
    outcome = engine.evaluate(detections, 0.94)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    firmas = [s for s in selected if s.class_name == "Firma"]
    assert len(firmas) == 1
    assert len(suppressed) == 1
    assert suppressed[0].suppression_reason.startswith("same_class_contained")


def test_suppresses_top_corner_rubric_when_bottom_signature_exists():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Acta_Entrega", 0.993, [90, 856, 1987, 1152]),
        _det("Firma", 0.639, [1493, 1002, 117, 111]),
        _det("Firma", 0.395, [733, 1637, 549, 115]),
    ]
    outcome = engine.evaluate(detections, 0.93)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    firmas = [s for s in selected if s.class_name == "Firma"]
    assert len(firmas) == 1
    assert firmas[0].bbox == BoundingBox(733, 1637, 549, 115)
    assert any(
        s.suppression_reason == "top_corner_rubric_superseded_by_signature" for s in suppressed
    )


def test_suppresses_spurious_vertical_strip_signature():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Acta_Entrega", 0.96, [13, 0, 2186, 1700]),
        _det("Firma", 0.202, [920, 458, 76, 785]),
    ]
    outcome = engine.evaluate(detections, 0.94)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert all(s.class_name != "Firma" for s in selected)
    assert any(s.suppression_reason.startswith("spurious_vertical_strip") for s in suppressed)


def test_adopts_center_manuscript_endorsement_over_right_date():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Acta_Entrega", 0.985, [248, 382, 2098, 1358]),
        _det("Datos_Manuscritos", 0.429, [1584, 1294, 221, 48]),
        _det("Datos_Manuscritos", 0.189, [957, 1264, 290, 50]),
    ]
    outcome = engine.evaluate(detections, 0.93)
    selected, _ = (list(outcome.selected), list(outcome.suppressed))
    firmas = [s for s in selected if s.class_name == "Firma"]
    assert len(firmas) == 1
    assert firmas[0].bbox == BoundingBox(957, 1264, 290, 50)


def test_merges_enclosing_same_class_duplicate_and_stacked_manuscript_row():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Firma", 0.309, [782, 941, 340, 61]),
        _det("Firma", 0.2, [743, 945, 373, 100]),
        _det("Datos_Manuscritos", 0.156, [746, 1005, 278, 42]),
    ]
    outcome = engine.evaluate(detections, 0.92)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    firmas = [s for s in selected if s.class_name == "Firma"]
    assert len(firmas) == 1
    x, y, w, h = firmas[0].bbox
    assert x <= 746
    assert y <= 945
    assert y + h >= 1045
    assert all(s.class_name != "Datos_Manuscritos" for s in selected)
    assert len(suppressed) == 2


def test_absorbs_stacked_manuscript_row_even_without_enclosing_firma():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.1))
    detections = [
        _det("Firma", 0.309, [782, 941, 340, 61]),
        _det("Datos_Manuscritos", 0.156, [746, 1005, 278, 42]),
    ]
    outcome = engine.evaluate(detections, 0.92)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    firmas = [s for s in selected if s.class_name == "Firma"]
    assert len(firmas) == 1
    assert firmas[0].bbox == BoundingBox(746, 941, 376, 106)
    assert len(suppressed) == 1
    assert suppressed[0].suppression_reason == "absorbed_into_contiguous_signature_row"


def test_expands_low_conf_endorsement_and_absorbs_enclosing_support_row():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.15))
    detections = [
        _det("Datos_Manuscritos", 0.1665, [774, 994, 287, 44]),
        _det("Datos_Manuscritos", 0.1598, [733, 998, 358, 54]),
    ]
    support = [
        _det("Datos_Manuscritos", 0.1298, [731, 943, 387, 105]),
        _det("Firma", 0.135, [1285, 950, 290, 120]),
    ]
    outcome = engine.evaluate(detections, 0.93, support_detections=support)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    firmas = [s for s in selected if s.class_name == "Firma"]
    assert len(firmas) == 1
    x, y, w, h = firmas[0].bbox
    assert x == 731
    assert y == 943
    assert x + w == 1118
    assert y + h >= 1048
    assert any(s.suppression_reason == "absorbed_enclosing_support" for s in suppressed)


def test_geometry_score_treats_single_line_and_compact_signatures_fairly():
    engine = DecisionPolicy()
    single_line = _det("Firma", 0.5, [630, 943, 592, 102])
    compact_multi = _det("Firma", 0.5, [664, 1760, 522, 140])
    extreme_strip = _det("Firma", 0.5, [100, 100, 1700, 80])
    single_score = engine._geometry_score(single_line)
    compact_score = engine._geometry_score(compact_multi)
    strip_score = engine._geometry_score(extreme_strip)
    assert single_score >= 0.75
    assert compact_score >= 0.75
    assert strip_score < single_score


def test_absorbs_lower_overlapping_manuscript_id_block():
    engine = DecisionPolicy(DecisionPolicyConfig(confidence_threshold=0.15))
    detections = [
        _det("Firma", 0.91, [698, 946, 459, 91]),
        _det("Datos_Manuscritos", 0.29, [710, 996, 289, 55]),
    ]
    outcome = engine.evaluate(detections, 0.95)
    selected, suppressed = (list(outcome.selected), list(outcome.suppressed))
    assert len(selected) == 1
    assert selected[0].class_name == "Firma"
    assert selected[0].bbox == BoundingBox(698, 946, 459, 105)
    assert len(suppressed) == 1
    assert suppressed[0].suppression_reason == "absorbed_into_contiguous_signature_row"
