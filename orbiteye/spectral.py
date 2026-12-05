"""Sensor profiles, spectral indices and rule-based land-cover classification."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

CANONICAL = ["blue", "green", "red", "nir", "swir"]
B, G, R, N, S = range(5)

SENSORS = {
    "sentinel-2": {
        "aliases": {"blue": ["B02", "B2"], "green": ["B03", "B3"], "red": ["B04", "B4"],
                    "nir": ["B08", "B8"], "swir": ["B11"]},
        "scale": 1e-4, "offset": 0.0, "gsd": 10.0,
    },
    "landsat-8/9": {
        "aliases": {"blue": ["SR_B2", "B2"], "green": ["SR_B3", "B3"], "red": ["SR_B4", "B4"],
                    "nir": ["SR_B5", "B5"], "swir": ["SR_B6", "B6"]},
        "scale": 2.75e-5, "offset": -0.2, "gsd": 30.0,
    },
}

NODATA, WATER, VEG, BARE, BUILT, CLOUD, SHADOW = 0, 1, 2, 3, 4, 5, 6
CLASS_NAMES = {NODATA: "nodata", WATER: "water", VEG: "vegetation", BARE: "bare soil",
               BUILT: "built-up", CLOUD: "cloud", SHADOW: "shadow"}


def detect_sensor(meta: dict, band_names: list[str]) -> str:
    s = (meta.get("SENSOR") or meta.get("SPACECRAFT_NAME") or "").lower()
    if "landsat" in s or any(b.startswith("SR_B") for b in band_names):
        return "landsat-8/9"
    return "sentinel-2"


def to_reflectance(data: np.ndarray, band_names: list[str], sensor: str, meta: dict,
                   nodata: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary band order to canonical [blue, green, red, nir, swir] reflectance."""
    prof = SENSORS[sensor]
    order = []
    upper = [b.upper() for b in band_names]
    for i, canon in enumerate(CANONICAL):
        idx = next((upper.index(a.upper()) for a in prof["aliases"][canon] if a.upper() in upper), None)
        if idx is None:
            idx = next((upper.index(canon.upper()) for _ in [0] if canon.upper() in upper), None)
        if idx is None:
            if data.shape[0] < 5:
                raise ValueError(f"Missing band '{canon}' (bands present: {band_names})")
            idx = i  # assume canonical order
        order.append(idx)
    raw = data[order].astype(np.float32)
    valid = np.ones(raw.shape[1:], bool)
    if nodata is not None:
        valid &= ~np.any(raw == nodata, axis=0)
    offset = float(meta.get("BOA_ADD_OFFSET", 0.0)) * prof["scale"] + prof["offset"]
    refl = raw * prof["scale"] + offset
    refl[:, ~valid] = 0
    return np.clip(refl, 0, 1.5), valid


def _nd(a, b):
    return (a - b) / np.maximum(a + b, 1e-6)


def indices(refl: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "ndvi": _nd(refl[N], refl[R]),
        "ndwi": _nd(refl[G], refl[N]),     # McFeeters
        "mndwi": _nd(refl[G], refl[S]),    # Xu
        "ndbi": _nd(refl[S], refl[N]),
        "bright": refl[[B, G, R]].mean(0),
        "blue_red": refl[B] / np.maximum(refl[R], 1e-4),
    }


def classify(refl: np.ndarray, idx: dict | None = None) -> np.ndarray:
    """Physically motivated land-cover rules (water / vegetation / bare / built-up)."""
    idx = idx or indices(refl)
    cls = np.full(refl.shape[1:], BARE, np.uint8)
    veg = idx["ndvi"] > 0.42
    water = (idx["ndwi"] > 0.12) & (idx["mndwi"] > 0.2) & (refl[N] < 0.13)
    built = (~veg) & (~water) & (idx["ndvi"] < 0.3) & (idx["blue_red"] > 0.78) & (idx["bright"] > 0.11)
    cls[veg] = VEG
    cls[built] = BUILT
    cls[water] = WATER
    return cls


def cloud_mask(refl: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Bright/white + haze-optimised-transform test, cleaned and buffered."""
    b, g, r, n, s = refl
    vis_min = np.minimum(np.minimum(b, g), r)
    vis_mean = (b + g + r) / 3
    whiteness = (np.abs(b - vis_mean) + np.abs(g - vis_mean) + np.abs(r - vis_mean)) / np.maximum(vis_mean, 1e-4)
    hot = b - 0.5 * r - 0.08
    core = (vis_min > 0.2) & (whiteness < 0.35) & (n > 0.18)
    thin = (hot > 0.04) & (vis_mean > 0.17) & (whiteness < 0.5)
    m = (core | thin) & valid
    m = ndi.binary_opening(m, iterations=1)
    m = ndi.binary_dilation(m, iterations=4)
    return m & valid


def shadow_mask(refl: np.ndarray, cloud: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, tuple]:
    """Project the cloud mask along candidate sun azimuths / heights and keep the
    displacement whose footprint best coincides with relatively dark pixels."""
    if cloud.sum() < 30:
        return np.zeros_like(cloud), (0, 0)
    bright = refl[[N, S]].mean(0)
    clear = valid & ~cloud
    # Darkness relative to the scene-wide typical brightness of the same
    # (illumination-invariant, ratio-based) land-cover class.
    cls = classify(refl)
    ref = np.ones_like(bright)
    for c in (VEG, BARE, BUILT):
        m = clear & (cls == c)
        if m.sum() > 100:
            ref[cls == c] = np.median(bright[m])
    rel = bright / np.maximum(ref, 1e-4)
    water = (indices(refl)["ndwi"] > 0.12) | (cls == WATER)
    dark = (rel < 0.62) & clear & ~water

    f = 4  # search on a decimated grid
    cs, ds = cloud[::f, ::f], dark[::f, ::f]
    best, best_d = 0.0, (0, 0)
    for az in np.deg2rad(np.arange(0, 360, 22.5)):
        for dist in range(2, 26, 2):
            dy, dx = int(round(-np.cos(az) * dist)), int(round(np.sin(az) * dist))
            proj = np.roll(np.roll(cs, dy, 0), dx, 1) & ~cs
            area = proj.sum()
            if area < 5:
                continue
            score = (proj & ds).sum() / area
            if score > best:
                best, best_d = score, (dy * f, dx * f)
    if best < 0.25:
        return np.zeros_like(cloud), (0, 0)
    proj = np.roll(np.roll(cloud, best_d[0], 0), best_d[1], 1)
    proj = ndi.binary_dilation(proj, iterations=6)
    shadow = proj & (rel < 0.8) & clear & ~water
    shadow = ndi.binary_closing(shadow, iterations=2) & clear
    return ndi.binary_dilation(shadow, iterations=2) & clear, best_d


def otsu(values: np.ndarray, bins: int = 256) -> float:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return 0.0
    hist, edges = np.histogram(v, bins=bins)
    p = hist.astype(float) / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    mt = mu[-1]
    sb = (mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(edges[np.argmax(sb) + 1])


def linear_structures(mask: np.ndarray, length: int = 21, wide: int = 11) -> np.ndarray:
    """Thin elongated structures (roads, runways, canals) via oriented line openings."""
    lines = np.zeros_like(mask)
    k = length
    se_h = np.ones((1, k), bool)
    se_v = np.ones((k, 1), bool)
    se_d1 = np.eye(k, dtype=bool)
    se_d2 = np.fliplr(se_d1)
    for se in (se_h, se_v, se_d1, se_d2):
        lines |= ndi.binary_opening(mask, structure=se)
    blobs = ndi.binary_opening(mask, structure=np.ones((wide, wide), bool))
    return lines & ~ndi.binary_dilation(blobs, iterations=2)


def water_bodies(water: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray]:
    """Split water into rivers (elongated) vs lakes/reservoirs (compact)."""
    lab, n = ndi.label(ndi.binary_opening(water, iterations=1))
    river = np.zeros_like(water)
    lake = np.zeros_like(water)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = lab[sl] == i
        area = comp.sum()
        if area * res * res < 5000:
            continue
        ys, xs = np.nonzero(comp)
        cov = np.cov(np.vstack([ys, xs])) if area > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        elong = np.sqrt(ev[0] / max(ev[1], 1e-6))
        # thickness: area / skeleton length proxy
        thickness = area / max(np.sqrt(ev[0]) * 4, 1)
        target = river if (elong > 3.0 or thickness < 12) else lake
        target[sl] |= comp
    return river, lake
