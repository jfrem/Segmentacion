"""Separador neuronal de tinta manuscrita (U-Net ligera, inferencia en CPU)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.domain.enums import ModelState
from app.domain.errors import ModelUnavailableError

logger = logging.getLogger(__name__)


class _ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation=1):
        super().__init__()
        padding = dilation
        self.net = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, kernel_size=3, padding=padding, dilation=dilation, bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class InkSeparatorUNet(nn.Module):
    """
    U-Net ligera (~260K params) a nivel de pixel para separar trazos manuscritos
    reales de texto impreso, lineas de tabla y sellos superpuestos.
    Entrada: 4 canales [norm_dark, gray, hsv_sat, sobel_edge].

    Los nombres de las capas son las claves del state_dict: no se renombran.
    """

    def __init__(self, in_channels=4):
        super().__init__()
        self.enc1 = _ConvBlock(in_channels, 16)
        self.enc2 = _ConvBlock(16, 32)
        self.enc3 = _ConvBlock(32, 64)
        self.enc4 = _ConvBlock(64, 96)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = _ConvBlock(96, 128, dilation=2)

        self.dec4 = _ConvBlock(128 + 96, 96)
        self.dec3 = _ConvBlock(96 + 64, 64)
        self.dec2 = _ConvBlock(64 + 32, 32)
        self.dec1 = _ConvBlock(32 + 16, 16)

        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = F.interpolate(b, size=e4.shape[2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = F.interpolate(d4, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


def build_ink_features(roi_rgb, norm_dark):
    """
    Construye el tensor de 4 canales normalizados [norm_dark, gray, hsv_sat, sobel]
    con forma (4, H, W) float32 en [0, 1].
    """
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0

    nd_f = norm_dark.astype(np.float32) / 255.0
    gx = cv2.Sobel(nd_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(nd_f, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.hypot(gx, gy) * 0.5, 0.0, 1.0)

    return np.stack([np.clip(nd_f, 0.0, 1.0), gray, sat, edge], axis=0).astype(np.float32)


_MODEL_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


class UNetInkSeparator:
    """Inferencia CPU con cache thread-safe e histeresis geodesica.

    Implementa `InkSeparatorPort`. Solo la cache de modelos lleva candado: la inferencia
    de PyTorch con `no_grad` es segura entre hilos.
    """

    def __init__(self, model_path: Path | str, *, max_side: int = 768) -> None:
        self.model_path = Path(model_path)
        self.max_side = max_side
        self._model = None
        self._load_failed = False

    @property
    def model_version(self) -> str:
        return self.model_path.stem

    def is_available(self) -> bool:
        return self.model_path.exists()

    def state(self) -> ModelState:
        """Estado actual sin provocar la carga."""
        if not self.model_path.exists():
            return ModelState.MISSING
        if self._model is not None:
            return ModelState.LOADED
        with _CACHE_LOCK:
            if str(self.model_path.resolve()) in _MODEL_CACHE:
                return ModelState.LOADED
        return ModelState.ERROR if self._load_failed else ModelState.NOT_LOADED

    def warm_up(self) -> None:
        """Carga los pesos si hace falta. Lanza `ModelUnavailableError`."""
        if not self.model_path.exists():
            raise ModelUnavailableError("Modelo separador de tinta no disponible")
        self._get_model()

    def _get_model(self):
        if self._model is not None:
            return self._model
        if not self.model_path.exists():
            return None

        key = str(self.model_path.resolve())
        with _CACHE_LOCK:
            if key not in _MODEL_CACHE:
                try:
                    torch.set_num_threads(min(8, torch.get_num_threads() or 8))
                    ckpt = torch.load(key, map_location="cpu", weights_only=True)
                    state = (
                        ckpt["model_state_dict"]
                        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                        else ckpt
                    )
                    model = InkSeparatorUNet(in_channels=4)
                    model.load_state_dict(state)
                    model.eval()
                except Exception as exc:
                    self._load_failed = True
                    logger.error(
                        "model_load_failed",
                        extra={"service": "ink_separator", "error_type": type(exc).__name__},
                    )
                    raise ModelUnavailableError(
                        "No se pudo cargar el modelo separador de tinta"
                    ) from exc
                _MODEL_CACHE[key] = model
            self._model = _MODEL_CACHE[key]
            self._load_failed = False
        return self._model

    def predict_handwriting_mask(
        self,
        roi_rgb,
        alpha_local,
        norm_dark,
        high_thresh=0.50,
        low_thresh=0.28,
    ):
        """
        Predice la mascara de tinta manuscrita y filtra alpha_local mediante
        histeresis geodesica sin alterar ni reconstruir los pixeles originales.
        """
        # Un archivo de pesos danado degrada a "sin red neuronal" (como si faltara) y no se
        # reintenta la carga en cada llamada; `warm_up` si la reintenta.
        if self._load_failed:
            return None, False
        try:
            model = self._get_model()
        except ModelUnavailableError:
            return None, False
        if model is None:
            return None, False

        h, w = roi_rgb.shape[:2]
        if h < 16 or w < 16:
            return None, False

        scale = 1.0
        if max(h, w) > self.max_side:
            scale = self.max_side / float(max(h, w))
            rw = max(16, int(round(w * scale)))
            rh = max(16, int(round(h * scale)))
            roi_in = cv2.resize(roi_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
            nd_in = cv2.resize(norm_dark.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            rh, rw = h, w
            roi_in = roi_rgb
            nd_in = norm_dark

        pad_h = (16 - (rh % 16)) % 16
        pad_w = (16 - (rw % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            roi_in = cv2.copyMakeBorder(roi_in, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            nd_in = cv2.copyMakeBorder(nd_in, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

        feats = build_ink_features(roi_in, nd_in)
        tensor = torch.from_numpy(feats).unsqueeze(0)

        with torch.no_grad():
            logits = model(tensor)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

        prob = prob[:rh, :rw]
        if scale != 1.0:
            prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)

        ink_valid = alpha_local > 25
        seed = ink_valid & (prob >= high_thresh)
        cand = ink_valid & (prob >= low_thresh)

        if not np.any(seed):
            return None, False

        num_l, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
        if num_l <= 1:
            return None, False

        seed_labels = np.unique(labels[seed])
        seed_labels = seed_labels[seed_labels > 0]
        if seed_labels.size == 0:
            return None, False

        keep_mask = np.isin(labels, seed_labels)
        filtered_alpha = np.where(keep_mask, alpha_local, 0).astype(np.uint8)

        if int(np.count_nonzero(filtered_alpha > 25)) < 80:
            return None, False

        return filtered_alpha, True
