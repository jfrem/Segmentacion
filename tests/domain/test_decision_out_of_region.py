from dataclasses import replace

import pytest

from app.domain.decision_policy import DecisionPolicy, DecisionPolicyConfig, order_for_export
from app.domain.enums import DetectionDecision
from app.domain.models import BoundingBox, DetectionCandidate


def det(name, confidence, box):
    return DetectionCandidate(name, confidence, BoundingBox(*box))


def annotations():
    return [
        det("Acta_Entrega", 0.95, [60, 250, 1580, 1040]),
        det("Firma", 0.90, [580, 875, 560, 112]),
        det("Firma", 0.60, [140, 1390, 640, 230]),
        det("Firma", 0.44, [150, 1700, 500, 120]),
    ]


def test_annotations_below_form():
    inputs = annotations()
    before = tuple(inputs)
    result = DecisionPolicy().evaluate(inputs, 0.9)
    assert len(order_for_export(result.selected)) == 1
    assert len(result.out_of_region) == 2
    assert all(d.suppression_reason == "out_of_form_region" for d in result.out_of_region)
    assert all(
        d.decision is DetectionDecision.SUPPRESSED_OUT_OF_FORM_REGION for d in result.out_of_region
    )
    assert tuple(inputs) == before


def test_lower_band_with_upper_signature():
    inputs = annotations()[:2]
    inputs[0] = replace(inputs[0], bbox=BoundingBox(60, 250, 1580, 1500))
    inputs.append(det("Firma", 0.60, [140, 1600, 640, 120]))
    result = DecisionPolicy().evaluate(inputs, 0.9)
    assert len(result.out_of_region) == 1
    assert result.out_of_region[0].bbox == inputs[2].bbox


def test_lower_band_without_upper_signature():
    inputs = [
        det("Acta_Entrega", 0.95, [60, 250, 1580, 1500]),
        det("Firma", 0.60, [140, 1600, 640, 120]),
    ]
    result = DecisionPolicy().evaluate(inputs, 0.9)
    assert not result.out_of_region
    assert len(order_for_export(result.selected)) == 1


def test_spurious_fragment_cannot_anchor_lower_band_rule():
    """M-06: un microfragmento en la banda media no debe descartar la unica firma real."""
    inputs = [
        det("Acta_Entrega", 0.95, [60, 250, 1580, 1500]),
        det("Firma", 0.80, [140, 1600, 640, 120]),  # rel_y 0.94: banda inferior
        det("Firma", 0.16, [600, 1000, 40, 12]),  # rel_y 0.50, microfragmento
    ]
    result = DecisionPolicy().evaluate(inputs, 0.9)

    assert not result.out_of_region
    assert [d.bbox for d in order_for_export(result.selected)] == [inputs[1].bbox]


def test_spurious_vertical_strip_cannot_anchor_lower_band_rule():
    inputs = [
        det("Acta_Entrega", 0.95, [60, 250, 1580, 1500]),
        det("Firma", 0.80, [140, 1600, 640, 120]),
        det("Firma", 0.30, [800, 800, 40, 400]),  # tira vertical (40/400 < 0.35), rel_y ~0.6
    ]
    result = DecisionPolicy().evaluate(inputs, 0.9)

    assert not result.out_of_region
    assert inputs[1].bbox in [d.bbox for d in order_for_export(result.selected)]


def test_real_upper_signature_still_anchors_lower_band_rule():
    """Regresion: una firma valida arriba sigue suprimiendo la de la banda inferior."""
    inputs = [
        det("Acta_Entrega", 0.95, [60, 250, 1580, 1500]),
        det("Firma", 0.90, [580, 875, 560, 112]),
        det("Firma", 0.60, [140, 1600, 640, 120]),
    ]
    result = DecisionPolicy().evaluate(inputs, 0.9)
    assert [d.bbox for d in result.out_of_region] == [inputs[2].bbox]


def test_unreliable_form_disables_gate():
    inputs = annotations()
    inputs[0] = replace(inputs[0], confidence=0.40)
    assert not DecisionPolicy().evaluate(inputs, 0.9).out_of_region


def test_external_duplicate_counted_once():
    inputs = annotations() + [det("Firma", 0.30, [150, 1395, 620, 220])]
    result = DecisionPolicy().evaluate(inputs, 0.9)
    assert len(result.out_of_region) == 2


def test_restrict_to_form_false_keeps_signatures_outside_form_region():
    inputs = annotations()
    result = DecisionPolicy().evaluate(inputs, 0.9, restrict_to_form=False)
    assert not result.out_of_region
    assert not result.suppressed
    assert len(order_for_export(result.selected)) == 3


def test_header_manuscript_not_promoted():
    inputs = [annotations()[0], det("Datos_Manuscritos", 0.60, [100, 300, 300, 60])]
    result = DecisionPolicy().evaluate(inputs, 0.9)
    assert not order_for_export(result.selected)
    assert result.suppressed[0].suppression_reason == "manuscript_outside_signature_zone"


@pytest.mark.parametrize("name", ["Acta_Entrega", "Acta_Momentos"])
def test_form_classes_and_support_gate(name):
    inputs = annotations()[:2]
    inputs[0] = replace(inputs[0], class_name=name)
    support = [det("Firma", 0.12, [580, 800, 560, 1700])]
    result = DecisionPolicy().evaluate(inputs, 0.9, support)
    assert order_for_export(result.selected)[0].bbox == inputs[1].bbox


def test_external_microfragment_excluded_from_report():
    result = DecisionPolicy().evaluate(annotations() + [det("Firma", 0.8, [0, 1800, 30, 10])], 0.9)
    assert len(result.out_of_region) == 2
    assert len(result.suppressed) == 3


def test_filter_uses_original_confidence_before_rounding():
    result = DecisionPolicy().evaluate([det("Firma", 0.14999, [0, 0, 200, 50])], 0.9)
    assert not result.selected
    assert DecisionPolicyConfig().confidence_threshold == 0.15


def test_export_group_order_is_stable():
    inputs = [
        det("Sello", 0.9, [0, 0, 200, 50]),
        det("Firma", 0.5, [300, 0, 200, 50]),
        det("Firma", 0.4, [600, 0, 200, 50]),
        annotations()[0],
    ]
    assert order_for_export(inputs) == [inputs[1], inputs[2], inputs[0]]


def test_signature_inside_second_trusted_form_is_accepted():
    inputs = [
        det("Acta_Entrega", 0.914, [27, 1279, 1730, 1116]),
        det("Acta_Entrega", 0.796, [0, 43, 1760, 1417]),
        det("Firma", 0.807, [696, 1051, 459, 115]),
    ]
    result = DecisionPolicy().evaluate(inputs, 0.95)
    assert not result.out_of_region
    exported = order_for_export(result.selected)
    assert len(exported) == 1
    assert exported[0].bbox == inputs[2].bbox


def test_annotation_outside_all_trusted_forms_still_suppressed():
    inputs = [
        det("Acta_Entrega", 0.92, [60, 1200, 1580, 1040]),
        det("Acta_Entrega", 0.80, [60, 50, 1580, 1040]),
        det("Firma", 0.75, [580, 2320, 400, 100]),
    ]
    result = DecisionPolicy().evaluate(inputs, 0.95)
    assert not order_for_export(result.selected)
    assert len(result.out_of_region) == 1
    assert result.out_of_region[0].suppression_reason == "out_of_form_region"
