"""Multi-temporal change detection with multi-stage false-alarm suppression.

Pipeline (pair A=before, B=after, both on the AOI reference grid):

  1. residual co-registration (phase correlation, sub-pixel)
  2. cloud / shadow / no-data masking of both dates
  3. relative radiometric normalisation (pseudo-invariant features)
  4. misregistration-tolerant change magnitude (3x3 neighbourhood-min CVA)
  5. semantic transition test (land-cover class must actually change)
  6. boundary-ambiguity test (target class absent from the before-neighbourhood)
  7. seasonal / phenology test using the archive's temporal context
  8. spatial consistency (morphology + minimum mapping unit)
  9. per-object confidence (magnitude, area, spectral evidence, QA, registration,
     analyst-feedback reliability) -> reported / review / suppressed

Every pixel a naive differencing approach would flag is attributed to the first
stage that explains it away, giving an auditable suppression funnel.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import geo, spectral
from .preprocess import apply_shift, phase_correlation, relative_normalisation
from .spectral import BARE, BUILT, VEG, WATER

CATEGORIES = ["new_construction", "road_expansion", "water_contraction", "water_expansion",
              "vegetation_clearing", "demolition"]
CAT_CODE = {c: i + 1 for i, c in enumerate(CATEGORIES)}
CAT_LABEL = {"new_construction": "New construction", "road_expansion": "Road / linear expansion",
             "water_contraction": "Water body contraction", "water_expansion": "Water expansion / flooding",
             "vegetation_clearing": "Vegetation clearing", "demolition": "Demolition / removal"}
REASONS = ["cloud", "cloud_shadow", "misregistration", "illumination_atmosphere", "edge_misalignment",
           "no_landcover_transition", "boundary_ambiguity", "seasonal_vegetation", "speckle",
           "low_confidence"]
REASON_CODE = {r: i + 1 for i, r in enumerate(REASONS)}
REASON_LABEL = {"cloud": "Cloud cover", "cloud_shadow": "Cloud shadow", "misregistration": "Image misregistration",
                "illumination_atmosphere": "Illumination / atmosphere", "edge_misalignment": "Residual edge misalignment",
                "no_landcover_transition": "Spectral change without land-cover change",
                "boundary_ambiguity": "Class-boundary ambiguity", "seasonal_vegetation": "Seasonal vegetation (phenology)",
                "speckle": "Below minimum mapping unit", "low_confidence": "Low confidence"}


def _dist(a, b):
    return np.sqrt(((a - b) ** 2).sum(0))


def _nbr_min_dist(a, b, r=1):
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = _dist(a, np.roll(np.roll(b, dy, 1), dx, 2))
            best = d if best is None else np.minimum(best, d)
    return best


def _object_shape(comp):
    ys, xs = np.nonzero(comp)
    if len(ys) < 3:
        return 1.0, 1.0
    ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([ys, xs]))))[::-1]
    elong = float(np.sqrt(ev[0] / max(ev[1], 1e-6)))
    length = 4 * np.sqrt(ev[0])
    return elong, float(len(ys) / max(length, 1))


def _hull_lonlat(comp, r0, c0, transform, epsg):
    from scipy.spatial import ConvexHull

    ys, xs = np.nonzero(comp)
    pts = np.concatenate([np.stack([ys + dy, xs + dx], 1) for dy in (0, 1) for dx in (0, 1)]).astype(float)
    try:
        hull = ConvexHull(pts)
        ring = pts[hull.vertices]
    except Exception:
        ring = np.array([[ys.min(), xs.min()], [ys.min(), xs.max() + 1], [ys.max() + 1, xs.max() + 1], [ys.max() + 1, xs.min()]], float)
    coords = [list(map(lambda v: round(v, 7), geo.pixel_to_lonlat(transform, epsg, r0 + p[0], c0 + p[1]))) for p in ring]
    coords.append(coords[0])
    return coords


def detect(A: np.ndarray, B: np.ndarray, okA: np.ndarray, okB: np.ndarray, qaA: dict, qaB: dict,
           B_raw: np.ndarray, okB_raw: np.ndarray, history: list[tuple[np.ndarray, np.ndarray]],
           transform, epsg: int, res: float, cfg, reliability: dict | None = None) -> dict:
    reliability = reliability or {}
    prov = []

    # 1. residual registration of B to A
    okA_c = okA & ~qaA["cloud"] & ~qaA["shadow"]
    okB_c = okB & ~qaB["cloud"] & ~qaB["shadow"]
    dy, dx, rconf = phase_correlation(A[3], B[3], okA_c, okB_c)
    if np.hypot(dy, dx) > 8:  # implausible -> ignore
        dy, dx = 0.0, 0.0
    B_reg, okB_reg = apply_shift(B, okB, dy, dx)
    cloudB = apply_shift(qaB["cloud"][None].astype(np.float32), np.ones_like(okB), dy, dx)[0][0] > 0.5
    shadowB = apply_shift(qaB["shadow"][None].astype(np.float32), np.ones_like(okB), dy, dx)[0][0] > 0.5
    prov.append({"step": "residual_coregistration", "method": "edge phase correlation",
                 "shift_px": [round(dy, 3), round(dx, 3)], "confidence": round(rconf, 3)})

    # 2. joint validity
    border = np.zeros_like(okA)
    border[3:-3, 3:-3] = True
    clear = okA_c & okB_reg & border & ~cloudB & ~shadowB
    prov.append({"step": "quality_masking", "clear_fraction": round(float(clear.mean()), 4),
                 "cloud_fraction_before": round(float(qaA["cloud"].mean()), 4),
                 "cloud_fraction_after": round(float(cloudB.mean()), 4),
                 "shadow_fraction_after": round(float(shadowB.mean()), 4)})

    # 3. radiometric normalisation
    Bn, norm = relative_normalisation(A, B_reg, clear)
    prov.append({"step": "radiometric_normalisation", "method": "PIF robust linear regression", "bands": norm})

    # 4. magnitudes
    m_naive = _dist(A, B_raw)
    m_reg = _dist(A, B_reg)
    m_norm = _dist(A, Bn)
    m_rob = _nbr_min_dist(A, Bn, 1)
    thr = max(spectral.otsu(m_rob[clear]), 0.08)
    prov.append({"step": "change_magnitude", "method": "3x3 neighbourhood-min change-vector analysis",
                 "threshold_reflectance": round(thr, 4), "threshold_method": "Otsu (floor 0.08 reflectance)"})

    # 5. semantic transitions
    iA, iB = spectral.indices(A), spectral.indices(Bn)
    cA, cB = spectral.classify(A, iA), spectral.classify(Bn, iB)
    # illumination-only differences (cloud shadow, terrain/sun-angle) preserve the spectral
    # shape: small spectral angle + large brightness ratio => not a material change
    dot = (A * Bn).sum(0)
    na, nb = np.sqrt((A ** 2).sum(0)), np.sqrt((Bn ** 2).sum(0))
    sam = np.arccos(np.clip(dot / np.maximum(na * nb, 1e-9), -1, 1))
    ratio = nb / np.maximum(na, 1e-6)
    illum_only = (sam < 0.1) & ((ratio < 0.7) | (ratio > 1.43))
    # residual thin cloud / haze missed by the single-date mask: mixing towards a white cloud
    # raises blue AND red together without lowering NIR (construction/clearing lower NIR,
    # construction on bare soil barely changes red)
    def _thin(x, y):
        d = y - x
        return (d[0] > 0.05) & (d[2] > 0.6 * d[0]) & (d[3] > -0.04)
    thin_cloud = _thin(A, Bn) | _thin(Bn, A)
    cand = clear & (m_rob > thr) & ~illum_only & ~thin_cloud
    transition = cand & (cA != cB)

    cat = np.zeros(cA.shape, np.uint8)
    to_built = transition & (cB == BUILT) & np.isin(cA, [VEG, BARE])
    cat[to_built] = CAT_CODE["new_construction"]
    cat[transition & (cA == WATER) & (cB != WATER)] = CAT_CODE["water_contraction"]
    cat[transition & (cA != WATER) & (cB == WATER)] = CAT_CODE["water_expansion"]
    cat[transition & (cA == VEG) & (cB == BARE)] = CAT_CODE["vegetation_clearing"]
    cat[transition & (cA == BUILT) & np.isin(cB, [VEG, BARE])] = CAT_CODE["demolition"]
    regrowth = transition & (cA == BARE) & (cB == VEG)

    # 6. boundary ambiguity: target class already present in the before-neighbourhood
    ambiguous = np.zeros_like(cand)
    for k in (WATER, VEG, BARE, BUILT):
        near_k = ndi.maximum_filter((cA == k).astype(np.uint8), size=3).astype(bool)
        ambiguous |= (cat > 0) & (cB == k) & near_k & (ndi.uniform_filter((cA == k).astype(np.float32), 3) > 0.34)
    cat[ambiguous] = 0

    # 7. seasonal vegetation using archive context
    ndvi_obs = [iA["ndvi"]] + [h[0] for h in history]
    ok_obs = [clear] + [h[1] for h in history]
    # demolition must remove a *persistent* structure (built in every clear prior observation)
    if history:
        was_built = np.ones_like(clear)
        for h in history:
            was_built &= ~h[1] | (h[2] == BUILT)
        cat[(cat == CAT_CODE["demolition"]) & ~was_built] = 0
    stack = np.stack(ndvi_obs)
    oks = np.stack(ok_obs)
    hi = np.where(oks, stack, -9).max(0)
    lo = np.where(oks, stack, 9).min(0)
    n_obs = oks.sum(0)
    # genuine clearing = loss of *persistently dense* vegetation (>= 2 clear observations, NDVI never < 0.6)
    stable_dense = (n_obs >= 2) & (lo >= 0.6)
    veg_cat = cat == CAT_CODE["vegetation_clearing"]
    seasonal = (veg_cat & ~stable_dense) | regrowth
    cat[seasonal] = 0
    prov.append({"step": "seasonal_context", "observations_used": int(len(ndvi_obs)),
                 "rule": "vegetation loss reported only for persistently dense vegetation (>=2 clear obs, min NDVI >= 0.6)",
                 "pixels_without_history": int((veg_cat & (n_obs < 2)).sum())})

    # 8. objects
    res2 = res * res
    min_px = cfg.min_change_area_px
    objects = []
    obj_id = np.zeros(cat.shape, np.int32)
    status_map = np.zeros(cat.shape, np.uint8)
    speckle = np.zeros_like(cand)
    lowconf = np.zeros_like(cand)
    lin_before = spectral.linear_structures(cA == BUILT)
    water_any = (cA == WATER) | (cB == WATER)
    d_water = ndi.distance_transform_edt(~water_any) * res if water_any.any() else np.full(cat.shape, 1e6)
    invalid = ~clear
    d_invalid = ndi.distance_transform_edt(~invalid)
    final_cat = np.zeros_like(cat)
    for code in range(1, len(CATEGORIES) + 1):
        m = cat == code
        if not m.any():
            continue
        # remove isolated pixels but keep thin linear structures (road widening is often 1-3 px)
        nbrs = ndi.convolve(m.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - m
        cleaned = m & (nbrs >= 2)
        cleaned = ndi.binary_opening(cleaned, structure=ndi.generate_binary_structure(2, 1)) |             (cleaned & spectral.linear_structures(cleaned | (cB == BUILT), length=11, wide=5))
        # group fragments (e.g. individual buildings of one development) within ~50 m
        lab, n = ndi.label(ndi.binary_dilation(cleaned, iterations=4), structure=np.ones((3, 3)))
        lab = lab * cleaned
        speckle |= m & ~cleaned
        for i, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None:
                continue
            comp = lab[sl] == i
            # recover object edges lost to the opening (only pixels that passed every test)
            comp = m[sl] & ndi.binary_dilation(comp, iterations=2) & ((lab[sl] == 0) | (lab[sl] == i))
            area = int(comp.sum())
            if area < min_px:
                speckle[sl] |= comp
                continue
            category = CATEGORIES[code - 1]
            elong, thick = _object_shape(comp)
            if category == "new_construction":
                lin_after = spectral.linear_structures((cB[sl] == BUILT), length=15, wide=9)
                adj_road = ndi.binary_dilation(lin_before[sl], iterations=2)
                if (lin_after[comp].mean() > 0.5 or (elong > 4 and thick < 9) or adj_road[comp].mean() > 0.6):
                    category = "road_expansion"
            mag = float(m_rob[sl][comp].mean())
            dndvi = float((iB["ndvi"] - iA["ndvi"])[sl][comp].mean())
            dndwi = float((iB["ndwi"] - iA["ndwi"])[sl][comp].mean())
            dndbi = float((iB["ndbi"] - iA["ndbi"])[sl][comp].mean())
            dbr = float((iB["blue_red"] - iA["blue_red"])[sl][comp].mean())
            spec_ev = {
                "new_construction": max(-dndvi / 0.3, dbr / 0.3), "road_expansion": max(-dndvi / 0.3, dbr / 0.3),
                "water_contraction": -dndwi / 0.3, "water_expansion": dndwi / 0.3,
                "vegetation_clearing": -dndvi / 0.4, "demolition": dndvi / 0.2 + -dbr / 0.3,
            }[category]
            s_mag = float(np.clip((mag / thr - 1) / 1.5, 0, 1))
            s_area = float(np.clip(np.log(area / min_px) / np.log(25), 0, 1))
            s_spec = float(np.clip(spec_ev, 0, 1))
            ring = ndi.binary_dilation(comp, iterations=4) & ~comp
            s_qa = float(1 - invalid[sl][ring].mean()) if ring.any() else 1.0
            s_qa = min(s_qa, float(np.clip(d_invalid[sl][comp].min() / 6, 0, 1)) * 0.5 + 0.5)
            rel = float(reliability.get(category, 1.0))
            conf = (0.32 * s_mag + 0.2 * s_area + 0.28 * s_spec + 0.2 * s_qa) * (0.85 + 0.15 * rconf) * rel
            conf *= 0.5 + 0.5 * s_qa  # evidence next to cloud/shadow is inherently less certain
            reasons = []
            if s_qa < 0.7:
                reasons.append("adjacent to cloud/shadow/no-data")
            if rel < 0.95:
                reasons.append(f"category reliability adjusted by analyst feedback (x{rel:.2f})")
            conf = float(np.clip(conf, 0, 1))
            if conf >= cfg.report_confidence:
                status = "reported"
            elif conf >= cfg.review_confidence:
                status = "review"
            else:
                status = "suppressed"
                reasons.append("confidence below review threshold")
                lowconf[sl] |= comp
            oid = len(objects) + 1
            obj_id[sl][comp] = oid
            status_map[sl][comp] = {"reported": 1, "review": 2, "suppressed": 3}[status]
            final_cat[sl][comp] = CAT_CODE[category]
            ys, xs = np.nonzero(comp)
            r0, c0 = sl[0].start, sl[1].start
            cy, cx = r0 + ys.mean(), c0 + xs.mean()
            lon, lat = geo.pixel_to_lonlat(transform, epsg, cy + 0.5, cx + 0.5)
            bb = [int(r0 + ys.min()), int(c0 + xs.min()), int(r0 + ys.max() + 1), int(c0 + xs.max() + 1)]
            ll0 = geo.pixel_to_lonlat(transform, epsg, bb[2], bb[1])
            ll1 = geo.pixel_to_lonlat(transform, epsg, bb[0], bb[3])
            objects.append({
                "oid": oid, "category": category, "status": status, "confidence": round(conf, 3),
                "area_m2": round(area * res2, 1), "area_px": area, "lon": round(lon, 6), "lat": round(lat, 6),
                "bbox_px": bb, "bbox_lonlat": [round(ll0[0], 6), round(ll0[1], 6), round(ll1[0], 6), round(ll1[1], 6)],
                "polygon": _hull_lonlat(comp, r0, c0, transform, epsg),
                "near_water_m": round(float(d_water[sl][comp].min()), 1),
                "reasons": reasons,
                "metrics": {"magnitude": round(mag, 4), "threshold": round(thr, 4), "d_ndvi": round(dndvi, 3),
                            "d_ndwi": round(dndwi, 3), "d_ndbi": round(dndbi, 3), "elongation": round(elong, 2),
                            "s_magnitude": round(s_mag, 3), "s_area": round(s_area, 3), "s_spectral": round(s_spec, 3),
                            "s_quality": round(s_qa, 3), "registration_conf": round(rconf, 3),
                            "feedback_reliability": round(rel, 3),
                            "from_class": spectral.CLASS_NAMES[int(np.bincount(cA[sl][comp]).argmax())],
                            "to_class": spectral.CLASS_NAMES[int(np.bincount(cB[sl][comp]).argmax())]},
            })

    # 9. suppression funnel (attribution of naive detections)
    naive = (m_naive > thr) & okA & okB_raw & border
    reason = np.zeros(cat.shape, np.uint8)
    unexplained = naive.copy()

    def attribute(mask, key):
        nonlocal unexplained
        hit = unexplained & mask
        reason[hit] = REASON_CODE[key]
        unexplained &= ~hit

    attribute(qaA["cloud"] | cloudB, "cloud")
    attribute(qaA["shadow"] | shadowB | illum_only, "cloud_shadow")
    attribute(~clear | thin_cloud, "cloud")
    attribute(m_reg <= thr, "misregistration")
    attribute(m_norm <= thr, "illumination_atmosphere")
    attribute(m_rob <= thr, "edge_misalignment")
    attribute(cA == cB, "no_landcover_transition")
    attribute(ambiguous, "boundary_ambiguity")
    attribute(seasonal, "seasonal_vegetation")
    attribute(speckle, "speckle")
    attribute(lowconf, "low_confidence")
    attribute((cat == 0) & (status_map == 0), "no_landcover_transition")
    n_naive = int(naive.sum())
    funnel = {r: int((reason == REASON_CODE[r]).sum()) for r in REASONS}
    funnel["retained_reported"] = int((unexplained & (status_map == 1)).sum())
    funnel["retained_review"] = int((unexplained & (status_map == 2)).sum())
    stats = {
        "naive_changed_px": n_naive,
        "naive_changed_pct": round(100 * n_naive / naive.size, 3),
        "suppressed_px": int(sum(funnel[r] for r in REASONS)),
        "funnel_px": funnel,
        "objects": {s: sum(o["status"] == s for o in objects) for s in ("reported", "review", "suppressed")},
        "by_category": {c: sum(o["category"] == c and o["status"] != "suppressed" for o in objects) for c in CATEGORIES},
        "threshold": round(thr, 4),
        "clear_fraction": round(float(clear.mean()), 4),
    }
    rasters = {"category": final_cat, "status": status_map, "object": obj_id, "reason": reason,
               "clear": clear, "naive": naive, "cls_a": cA, "cls_b": cB}
    return {"objects": objects, "stats": stats, "provenance": prov, "rasters": rasters,
            "B_aligned": Bn, "shift": (dy, dx, rconf)}
