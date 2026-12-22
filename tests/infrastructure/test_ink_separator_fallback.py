"""B-2: un archivo de pesos danado degrada a "sin red neuronal" en vez de fallar la pagina."""

import numpy as np
import pytest

from app.domain.enums import ModelState
from app.domain.errors import ModelUnavailableError
from app.infrastructure.ml import ink_separator
from app.infrastructure.ml.ink_separator import UNetInkSeparator


@pytest.fixture(autouse=True)
def _clean_cache():
    with ink_separator._CACHE_LOCK:
        saved = dict(ink_separator._MODEL_CACHE)
        ink_separator._MODEL_CACHE.clear()
    yield
    with ink_separator._CACHE_LOCK:
        ink_separator._MODEL_CACHE.clear()
        ink_separator._MODEL_CACHE.update(saved)


def _predict(separator: UNetInkSeparator):
    roi = np.full((64, 64, 3), 255, dtype=np.uint8)
    alpha = np.zeros((64, 64), dtype=np.uint8)
    norm_dark = np.zeros((64, 64), dtype=np.float32)
    return separator.predict_handwriting_mask(roi, alpha, norm_dark)


def test_corrupt_weights_degrade_to_no_result_and_are_not_retried(tmp_path, monkeypatch):
    weights = tmp_path / "ink.pt"
    weights.write_bytes(b"esto no es un checkpoint")
    loads = {"n": 0}
    real_load = ink_separator.torch.load

    def counting_load(*args, **kwargs):
        loads["n"] += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(ink_separator.torch, "load", counting_load)
    separator = UNetInkSeparator(weights)

    assert _predict(separator) == (None, False)
    assert separator.state() == ModelState.ERROR
    assert _predict(separator) == (None, False)
    assert _predict(separator) == (None, False)
    assert loads["n"] == 1  # el fallo se recuerda: no se relee el archivo en cada llamada


def test_warm_up_still_reports_corrupt_weights(tmp_path):
    weights = tmp_path / "ink.pt"
    weights.write_bytes(b"esto no es un checkpoint")
    with pytest.raises(ModelUnavailableError):
        UNetInkSeparator(weights).warm_up()


def test_missing_weights_still_return_no_result(tmp_path):
    assert _predict(UNetInkSeparator(tmp_path / "missing.pt")) == (None, False)
