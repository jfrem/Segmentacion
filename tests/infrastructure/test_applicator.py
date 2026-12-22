import cv2
import numpy as np
import pymupdf
import pytest

from app.infrastructure.pdf.signature_applicator import SignatureApplicator


def test_stamp_on_image(tmp_path):
    # Firma sintetica RGBA (100x40)
    sig = np.zeros((40, 100, 4), dtype=np.uint8)
    sig[15:25, 20:80, :3] = (10, 10, 10)
    sig[15:25, 20:80, 3] = 255
    sig_path = tmp_path / "test_sig.png"
    cv2.imwrite(str(sig_path), sig)

    # Imagen base blanca (300x200)
    target = np.full((200, 300, 3), 255, dtype=np.uint8)

    applicator = SignatureApplicator()
    stamped = applicator.stamp_on_image(target, sig_path, x=50, y=50)

    assert stamped.shape == (200, 300, 3)
    # La zona donde se estampo tiene tinta oscura
    assert np.any(stamped[65:75, 70:130] < 50)
    # Las esquinas siguen siendo blancas
    assert np.all(stamped[0:10, 0:10] == 255)


def _marked_signature(tmp_path, name="sig.png"):
    """Firma 40x100 opaca: mitad izquierda negra, mitad derecha roja."""
    sig = np.zeros((40, 100, 4), dtype=np.uint8)
    sig[:, :50] = (0, 0, 0, 255)  # BGRA negro
    sig[:, 50:] = (0, 0, 255, 255)  # BGRA rojo
    path = tmp_path / name
    assert cv2.imwrite(str(path), sig)
    return path


def test_stamp_on_image_negative_x_crops_the_left_part_of_the_signature(tmp_path):
    """B-11: con x negativo se pierde el borde izquierdo de la firma, no el derecho."""
    sig_path = _marked_signature(tmp_path)
    target = np.full((100, 200, 3), 255, dtype=np.uint8)

    stamped = SignatureApplicator.stamp_on_image(target, sig_path, x=-50, y=10)

    # Quedan visibles los 50 px de la derecha (rojo en RGB), anclados a x=0.
    assert tuple(stamped[30, 0]) == (255, 0, 0)
    assert tuple(stamped[30, 49]) == (255, 0, 0)
    assert tuple(stamped[30, 50]) == (255, 255, 255)
    assert not np.any(np.all(stamped == 0, axis=2))  # nada de la mitad negra


def test_stamp_on_image_negative_y_crops_the_top_part_of_the_signature(tmp_path):
    sig = np.zeros((40, 100, 4), dtype=np.uint8)
    sig[:20] = (0, 0, 0, 255)  # arriba negro
    sig[20:] = (0, 255, 0, 255)  # abajo verde (BGRA)
    sig_path = tmp_path / "sig_v.png"
    assert cv2.imwrite(str(sig_path), sig)
    target = np.full((100, 200, 3), 255, dtype=np.uint8)

    stamped = SignatureApplicator.stamp_on_image(target, sig_path, x=10, y=-20)

    assert tuple(stamped[0, 20]) == (0, 255, 0)
    assert tuple(stamped[19, 20]) == (0, 255, 0)
    assert tuple(stamped[20, 20]) == (255, 255, 255)
    assert not np.any(np.all(stamped == 0, axis=2))


def test_stamp_on_image_partially_outside_right_and_bottom(tmp_path):
    sig_path = _marked_signature(tmp_path)
    target = np.full((60, 120, 3), 255, dtype=np.uint8)

    stamped = SignatureApplicator.stamp_on_image(target, sig_path, x=70, y=40)

    assert tuple(stamped[40, 70]) == (0, 0, 0)  # esquina superior izquierda de la firma
    assert stamped.shape == (60, 120, 3)


def test_stamp_on_image_fully_outside_returns_copy(tmp_path):
    sig_path = _marked_signature(tmp_path)
    target = np.full((60, 120, 3), 255, dtype=np.uint8)

    stamped = SignatureApplicator.stamp_on_image(target, sig_path, x=-500, y=-500)

    assert np.array_equal(stamped, target)


def test_stamp_on_image_reads_signature_from_non_ascii_path(tmp_path):
    """B-11: cv2.imread falla con rutas no ASCII en Windows; se decodifica desde bytes."""
    folder = tmp_path / "firmás_ñandú"
    folder.mkdir()
    sig_path = folder / "firma_áéí.png"
    sig = np.zeros((10, 20, 4), dtype=np.uint8)
    sig[:] = (0, 0, 0, 255)
    sig_path.write_bytes(cv2.imencode(".png", sig)[1].tobytes())
    target = np.full((30, 40, 3), 255, dtype=np.uint8)

    stamped = SignatureApplicator.stamp_on_image(target, sig_path, x=5, y=5)

    assert tuple(stamped[10, 10]) == (0, 0, 0)


def test_stamp_on_image_invalid_signature_raises_value_error(tmp_path):
    target = np.full((30, 40, 3), 255, dtype=np.uint8)
    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"no es un png")
    with pytest.raises(ValueError):
        SignatureApplicator.stamp_on_image(target, garbage, x=0, y=0)
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        SignatureApplicator.stamp_on_image(target, empty, x=0, y=0)
    with pytest.raises(ValueError):
        SignatureApplicator.stamp_on_image(target, tmp_path / "missing.png", x=0, y=0)


def test_stamp_on_pdf(tmp_path):
    # PDF sintetico de 1 pagina en blanco
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)  # A4
    base_pdf = tmp_path / "base.pdf"
    doc.save(str(base_pdf))
    doc.close()

    # Firma PNG transparente
    sig = np.zeros((50, 150, 4), dtype=np.uint8)
    sig[10:40, 10:140, :3] = (0, 0, 128)  # Azul
    sig[10:40, 10:140, 3] = 255
    sig_path = tmp_path / "signature.png"
    cv2.imwrite(str(sig_path), sig)

    out_pdf = tmp_path / "stamped.pdf"
    applicator = SignatureApplicator()
    res = applicator.stamp_on_pdf(
        target_pdf_path=base_pdf,
        signature_png_path=sig_path,
        output_pdf_path=out_pdf,
        page_index=0,
        rect=(300, 700, 500, 780),
    )

    assert res["status"] == "STAMPED_SUCCESS"
    assert out_pdf.exists()

    # El PDF resultante tiene la imagen incrustada
    verify_doc = pymupdf.open(str(out_pdf))
    assert len(verify_doc) == 1
    image_list = verify_doc[0].get_images()
    assert len(image_list) >= 1
    verify_doc.close()
