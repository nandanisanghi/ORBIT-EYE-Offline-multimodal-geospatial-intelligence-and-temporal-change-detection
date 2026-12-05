"""Rendering of imagery, masks and change evidence to PNG (fixed stretches so that
different dates are visually comparable)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from . import spectral

CLASS_COLORS = {
    spectral.NODATA: (20, 20, 24), spectral.WATER: (40, 110, 200), spectral.VEG: (60, 150, 70),
    spectral.BARE: (190, 160, 110), spectral.BUILT: (220, 70, 70), spectral.CLOUD: (235, 235, 240),
    spectral.SHADOW: (70, 60, 110),
}
CHANGE_COLORS = {
    "new_construction": (255, 60, 60), "road_expansion": (255, 170, 0), "water_contraction": (0, 220, 255),
    "water_expansion": (60, 90, 255), "vegetation_clearing": (190, 255, 0), "demolition": (255, 0, 200),
}
STATUS_ALPHA = {"reported": 200, "review": 150, "suppressed": 90}


def true_color(refl: np.ndarray) -> np.ndarray:
    rgb = np.stack([refl[2], refl[1], refl[0]], -1)
    rgb = np.clip(rgb / 0.24, 0, 1) ** (1 / 1.5)
    return (rgb * 255).astype(np.uint8)


def false_color(refl: np.ndarray) -> np.ndarray:
    rgb = np.stack([refl[3], refl[2], refl[1]], -1)
    rgb = np.clip(rgb / np.array([0.45, 0.24, 0.24]), 0, 1) ** (1 / 1.4)
    return (rgb * 255).astype(np.uint8)


def ndvi_color(ndvi: np.ndarray) -> np.ndarray:
    t = np.clip((ndvi + 0.2) / 1.0, 0, 1)
    r = np.clip(1.6 - 1.8 * t, 0, 1)
    g = np.clip(0.2 + 1.2 * t, 0, 1) * np.where(t < 0.2, 0.6, 1)
    b = np.clip(0.4 - t, 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def class_color(cls: np.ndarray) -> np.ndarray:
    out = np.zeros(cls.shape + (3,), np.uint8)
    for k, c in CLASS_COLORS.items():
        out[cls == k] = c
    return out


def overlay(base_rgb: np.ndarray, layers: list[tuple[np.ndarray, tuple, int]]) -> np.ndarray:
    out = base_rgb.astype(np.float32).copy()
    for mask, color, alpha in layers:
        a = alpha / 255.0
        out[mask] = out[mask] * (1 - a) + np.array(color, np.float32) * a
    return out.clip(0, 255).astype(np.uint8)


def outline(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    return mask & ~ndi.binary_erosion(mask)


def png(arr: np.ndarray, size: int | None = None) -> bytes:
    img = Image.fromarray(arr)
    if size and max(img.size) != size:
        scale = size / max(img.size)
        img = img.resize((max(1, int(img.size[0] * scale)), max(1, int(img.size[1] * scale))),
                         Image.NEAREST if scale > 1 else Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False)
    return buf.getvalue()
