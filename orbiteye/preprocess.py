"""Geospatial preprocessing: loading, CRS validation, QA masking, co-registration,
relative radiometric normalisation and tiling."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import geo, spectral
from .geotiff import read_geotiff


@dataclass
class Scene:
    path: str
    refl: np.ndarray          # (5, H, W) float32 surface reflectance
    valid: np.ndarray         # bool: has data
    transform: tuple
    epsg: int
    sensor: str
    date: str
    meta: dict

    @property
    def shape(self):
        return self.refl.shape[1:]


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_scene(path: str | Path) -> Scene:
    r = read_geotiff(path)
    geo.validate_epsg(r.epsg)
    sensor = spectral.detect_sensor(r.metadata, r.band_names)
    refl, valid = spectral.to_reflectance(r.data, r.band_names, sensor, r.metadata, r.nodata)
    date = r.metadata.get("ACQUISITION_DATE") or r.metadata.get("DATE_ACQUIRED") or _date_from_name(Path(path).name)
    return Scene(str(path), refl, valid, r.transform, r.epsg, sensor, date, r.metadata)


def _date_from_name(name: str) -> str:
    import re

    m = re.search(r"(20\d{2})(\d{2})(\d{2})", name)
    if not m:
        raise ValueError(f"Cannot determine acquisition date for {name}; add ACQUISITION_DATE metadata")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


@lru_cache(maxsize=12)
def cached_scene(path: str) -> Scene:
    return load_scene(path)


# ------------------------------------------------------------------ QA masking
def quality_masks(scene: Scene) -> dict:
    cloud = spectral.cloud_mask(scene.refl, scene.valid)
    shadow, offset = spectral.shadow_mask(scene.refl, cloud, scene.valid)
    return {"cloud": cloud, "shadow": shadow, "shadow_offset_px": offset,
            "clear": scene.valid & ~cloud & ~shadow}


# ------------------------------------------------------------------ registration
def phase_correlation(ref: np.ndarray, mov: np.ndarray, ref_ok=None, mov_ok=None) -> tuple[float, float, float]:
    """Sub-pixel translation (dy, dx) that maps `mov` onto `ref` + peak confidence."""
    def prep(a, ok):
        a = a.astype(np.float64).copy()
        if ok is not None and (~ok).any():
            a[~ok] = np.median(a[ok]) if ok.any() else 0
        a = ndi.gaussian_gradient_magnitude(a, 1.0)  # edge-based: robust to radiometry
        a -= a.mean()
        win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
        return a * win

    fa, fb = np.fft.fft2(prep(ref, ref_ok)), np.fft.fft2(prep(mov, mov_ok))
    cross = fa * np.conj(fb)
    cross /= np.maximum(np.abs(cross), 1e-12)
    corr = np.real(np.fft.ifft2(cross))
    corr = np.fft.fftshift(corr)
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    peak = corr[py, px]

    def sub(c_m, c_0, c_p):
        d = c_m - 2 * c_0 + c_p
        return 0.0 if abs(d) < 1e-12 else 0.5 * (c_m - c_p) / d

    h, w = corr.shape
    dy = py - h // 2 + sub(corr[(py - 1) % h, px], peak, corr[(py + 1) % h, px])
    dx = px - w // 2 + sub(corr[py, (px - 1) % w], peak, corr[py, (px + 1) % w])
    second = np.partition(corr.ravel(), -20)[-20]
    conf = float(np.clip(1 - second / max(peak, 1e-9), 0, 1))
    return float(dy), float(dx), conf


def apply_shift(scene_refl: np.ndarray, mask: np.ndarray, dy: float, dx: float):
    if abs(dy) < 0.05 and abs(dx) < 0.05:
        return scene_refl, mask
    refl = np.stack([ndi.shift(b, (dy, dx), order=1, mode="constant", cval=0) for b in scene_refl])
    m = ndi.shift(mask.astype(np.float32), (dy, dx), order=1, mode="constant", cval=0) > 0.99
    return refl.astype(np.float32), m


# ------------------------------------------------------ radiometric normalisation
def relative_normalisation(ref: np.ndarray, mov: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, list]:
    """Pseudo-invariant-feature normalisation of `mov` to `ref` (per band, robust
    linear fit). Vegetation is excluded from the PIF set so crop phenology cannot
    bias the fit; the most change-like pixels are iteratively discarded."""
    ndvi_r = spectral.indices(ref)["ndvi"]
    ndvi_m = spectral.indices(mov)["ndvi"]
    pif = ok & (ndvi_r < 0.3) & (ndvi_m < 0.3)
    if pif.sum() < 500:
        pif = ok
    sub = np.flatnonzero(pif.ravel())
    if sub.size > 60000:
        sub = np.random.default_rng(0).choice(sub, 60000, replace=False)
    params = []
    out = np.empty_like(mov)
    # Physical baseline model: one illumination gain shared by all bands (estimated on the
    # haze-insensitive NIR/SWIR bands) + a per-band additive path-radiance offset. Medians make
    # it robust to up to ~50% genuinely changed pixels among the PIF candidates.
    xs = mov[[3, 4]].reshape(2, -1)[:, sub]
    ys = ref[[3, 4]].reshape(2, -1)[:, sub]
    g = float(np.clip(np.median(ys / np.maximum(xs, 1e-4)), 0.5, 2.0))
    for b in range(ref.shape[0]):
        x = mov[b].ravel()[sub]
        y = ref[b].ravel()[sub]
        c0 = float(np.median(y - g * x))
        mad0 = float(np.median(np.abs(y - (g * x + c0))))
        a, c, model = g, c0, "common-gain"
        # per-band regression only when the PIF set spans enough brightness to constrain a slope
        if np.subtract(*np.percentile(x, [90, 10])) > 0.04:
            keep = np.ones_like(x, bool)
            for _ in range(3):
                a1, c1 = np.polyfit(x[keep], y[keep], 1)
                res = np.abs(y - (a1 * x + c1))
                keep = res <= np.quantile(res, 0.6)
            if 0.5 <= a1 <= 2.0 and np.median(res) < 0.9 * mad0:
                a, c, model = float(a1), float(c1), "per-band"
        out[b] = mov[b] * a + c
        params.append({"band": spectral.CANONICAL[b], "gain": round(a, 4), "offset": round(c, 5), "model": model})
    return np.clip(out, 0, 1.5), params


# ----------------------------------------------------------------------- tiling
def tile_grid(shape, tile: int):
    h, w = shape
    for r in range(0, h - tile + 1, tile):
        for c in range(0, w - tile + 1, tile):
            yield r // tile, c // tile, r, c
