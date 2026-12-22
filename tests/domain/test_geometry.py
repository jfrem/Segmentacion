import pytest

from app.domain.geometry import (
    bbox_area,
    compute_iou,
    containment_ratio,
    intersection_area,
    relative_center_in_container,
)
from app.domain.models import BoundingBox


def test_zero_areas():
    box = BoundingBox(0, 0, 0, 0)
    assert bbox_area(box) == 0
    assert bbox_area([0, 0, -1, 2]) == 0
    assert compute_iou(box, box) == 0
    assert containment_ratio(box, box) == 0


def test_non_overlapping_boxes():
    a, b = BoundingBox(0, 0, 10, 10), BoundingBox(10, 10, 5, 5)
    assert intersection_area(a, b) == 0
    assert compute_iou(a, b) == 0
    assert containment_ratio(a, b) == 0


def test_containment_and_partial_overlap():
    a, b = BoundingBox(0, 0, 10, 10), BoundingBox(2, 2, 5, 5)
    assert containment_ratio(b, a) == 1
    assert containment_ratio(a, b) == 0.25
    assert compute_iou(a, b) == 0.25
    assert intersection_area(a, BoundingBox(5, 5, 10, 10)) == 25


def test_relative_center_and_invalid_container():
    assert relative_center_in_container([10, 20, 20, 20], [0, 0, 40, 60]) == (0.5, 0.5)
    assert relative_center_in_container([100, 100, 20, 20], [0, 0, 10, 10]) == (11, 11)
    with pytest.raises(ValueError):
        relative_center_in_container([0, 0, 1, 1], [0, 0, 0, 10])
