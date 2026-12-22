"""Unica implementacion de aritmetica de cajas [x, y, ancho, alto]. CONTRATO CONGELADO.

Las funciones aceptan cualquier iterable de cuatro numeros: BoundingBox, lista o tupla.
"""

from collections.abc import Iterable

type BoxLike = Iterable[float]


def bbox_area(box: BoxLike) -> float:
    """Area de la caja; las dimensiones negativas cuentan como cero."""
    _, _, width, height = box
    return max(0, width) * max(0, height)


def intersection_area(a: BoxLike, b: BoxLike) -> float:
    """Area compartida por ambas cajas."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap_w = min(ax + aw, bx + bw) - max(ax, bx)
    overlap_h = min(ay + ah, by + bh) - max(ay, by)
    return max(0, overlap_w) * max(0, overlap_h)


def compute_iou(a: BoxLike, b: BoxLike) -> float:
    """Interseccion sobre union en [0, 1]; 0.0 si la union es vacia."""
    box_a, box_b = tuple(a), tuple(b)
    intersection = intersection_area(box_a, box_b)
    union = bbox_area(box_a) + bbox_area(box_b) - intersection
    return intersection / union if union > 0 else 0.0


def containment_ratio(candidate: BoxLike, container: BoxLike) -> float:
    """Fraccion del area de candidate que cae dentro de container, en [0, 1]."""
    box = tuple(candidate)
    area = bbox_area(box)
    return intersection_area(box, container) / area if area > 0 else 0.0


def relative_center_in_container(box: BoxLike, container: BoxLike) -> tuple[float, float]:
    """Centro (x, y) de box relativo a container.

    (0, 0) es la esquina superior izquierda de container y (1, 1) la inferior derecha; los
    valores fuera de [0, 1] indican un centro exterior. Lanza ValueError si container no
    tiene area.
    """
    x, y, width, height = box
    cx, cy, cw, ch = container
    if cw <= 0 or ch <= 0:
        raise ValueError("container debe tener ancho y alto positivos")
    return (x + width * 0.5 - cx) / cw, (y + height * 0.5 - cy) / ch
