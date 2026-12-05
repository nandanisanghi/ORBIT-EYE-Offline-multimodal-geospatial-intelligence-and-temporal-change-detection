"""Scene understanding products and tile-level representations.

For every scene we derive a semantic product stack (land cover, rivers vs lakes,
linear infrastructure, proximity to water) and, per tile:

* `concepts`  – interpretable scores in [0,1] used for natural-language search
* `ms_feat`   – multispectral + texture descriptor (image-to-image similarity)
* `rgb_feat`  – the same descriptor computed only from the rendered RGB chip, so
                analysts can upload an ordinary picture as a query.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import spectral
from .spectral import BARE, BUILT, VEG, WATER

CONCEPTS = ["water", "river", "lake", "vegetation", "dense_vegetation", "agriculture", "bare_soil",
            "built_up", "dense_urban", "road", "near_water", "near_river", "near_lake", "cloudy"]
CHANGE_CONCEPTS = ["new_construction", "road_expansion", "water_contraction", "water_expansion",
                   "vegetation_clearing", "demolition", "any_change"]


def scene_products(refl: np.ndarray, qa: dict, res: float) -> dict:
    idx = spectral.indices(refl)
    cls = spectral.classify(refl, idx)
    clear = qa["clear"]
    cls_q = cls.copy()
    cls_q[qa["cloud"]] = spectral.CLOUD
    cls_q[qa["shadow"]] = spectral.SHADOW
    cls_q[~qa["cloud"] & ~qa["shadow"] & ~clear] = spectral.NODATA
    water = (cls == WATER) & clear
    river, lake = spectral.water_bodies(water, res)
    built = (cls == BUILT) & clear
    road = spectral.linear_structures(built)
    d_water = ndi.distance_transform_edt(~water) * res if water.any() else np.full(cls.shape, 1e6)
    d_river = ndi.distance_transform_edt(~river) * res if river.any() else np.full(cls.shape, 1e6)
    d_lake = ndi.distance_transform_edt(~lake) * res if lake.any() else np.full(cls.shape, 1e6)
    return {"cls": cls_q, "river": river, "lake": lake, "road": road, "ndvi": idx["ndvi"],
            "d_water": d_water.astype(np.float32), "d_river": d_river.astype(np.float32),
            "d_lake": d_lake.astype(np.float32)}


def _prox(d, near_m):
    return float(np.clip(1.0 - (np.percentile(d, 25) - near_m * 0.25) / near_m, 0, 1))


def tile_concepts(prod: dict, sl, near_m: float) -> dict:
    cls = prod["cls"][sl]
    n = cls.size
    clear = np.isin(cls, [WATER, VEG, BARE, BUILT])
    nc = max(int(clear.sum()), 1)
    f = {k: float((cls == v).sum()) / nc for k, v in (("w", WATER), ("v", VEG), ("b", BARE), ("u", BUILT))}
    ndvi = prod["ndvi"][sl][clear] if clear.any() else np.zeros(1)
    dense = float((ndvi > 0.65).mean())
    road = float(prod["road"][sl].sum()) / nc
    built_or_land = (cls != WATER) & clear
    c = {
        "water": min(1.0, f["w"] / 0.25),
        "river": min(1.0, prod["river"][sl].sum() / nc / 0.15),
        "lake": min(1.0, prod["lake"][sl].sum() / nc / 0.25),
        "vegetation": min(1.0, f["v"] / 0.6),
        "dense_vegetation": min(1.0, dense / 0.5),
        "agriculture": min(1.0, 4 * f["v"] * f["b"] / 0.6) * (1 - min(1.0, f["u"] / 0.2)),
        "bare_soil": min(1.0, f["b"] / 0.5),
        "built_up": min(1.0, f["u"] / 0.15),
        "dense_urban": min(1.0, f["u"] / 0.4),
        "road": min(1.0, road / 0.05),
        "cloudy": 1.0 - clear.sum() / n,
    }
    for key, dkey in (("near_water", "d_water"), ("near_river", "d_river"), ("near_lake", "d_lake")):
        d = prod[dkey][sl][built_or_land] if built_or_land.any() else prod[dkey][sl].ravel()
        c[key] = _prox(d, near_m)
    return {k: round(float(v), 4) for k, v in c.items()}


# -------------------------------------------------------------- descriptors
def _texture(gray: np.ndarray) -> list[float]:
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    hist, _ = np.histogram(ang, bins=8, range=(0, np.pi), weights=mag)
    hist = hist / max(hist.sum(), 1e-9)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    h, w = gray.shape
    yy, xx = np.mgrid[-h // 2:h - h // 2, -w // 2:w - w // 2]
    rad = np.hypot(yy, xx) / (min(h, w) / 2)
    bands = [spec[(rad >= a) & (rad < b)].sum() for a, b in
             ((0.02, 0.08), (0.08, 0.16), (0.16, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 1.0))]
    bands = np.log1p(np.array(bands)) / max(np.log1p(spec.sum()), 1e-9)
    edge = float((mag > np.percentile(mag, 75) * 1.5).mean())
    return [float(mag.mean()), float(mag.std()), edge, *hist.tolist(), *bands.tolist()]


def ms_descriptor(refl_tile: np.ndarray, cls_tile: np.ndarray) -> np.ndarray:
    ok = np.isin(cls_tile, [WATER, VEG, BARE, BUILT])
    if ok.sum() < 0.1 * ok.size:
        ok = np.ones_like(ok)
    px = refl_tile[:, ok]
    idx = spectral.indices(refl_tile)
    feats = [*px.mean(1), *px.std(1)]
    for k in ("ndvi", "ndwi", "mndwi", "ndbi"):
        v = idx[k][ok]
        feats += [float(v.mean()), float(v.std()), float(np.percentile(v, 10)), float(np.percentile(v, 90))]
    nc = max(ok.sum(), 1)
    feats += [float((cls_tile == c).sum()) / nc for c in (WATER, VEG, BARE, BUILT)]
    gray = refl_tile[[1, 2, 3]].mean(0)
    feats += _texture(gray)
    return np.asarray(feats, np.float32)


def rgb_descriptor(rgb: np.ndarray) -> np.ndarray:
    """rgb: (H, W, 3) uint8 display chip."""
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    gray = x.mean(-1)
    exg = 2 * g - r - b
    feats = [*x.reshape(-1, 3).mean(0), *x.reshape(-1, 3).std(0),
             float(exg.mean()), float(exg.std()), float((exg > 0.08).mean()),
             float((b > r).mean()), float(np.percentile(gray, 10)), float(np.percentile(gray, 50)),
             float(np.percentile(gray, 90))]
    feats += _texture(gray)
    return np.asarray(feats, np.float32)
