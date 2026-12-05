"""Synthetic Sentinel-2-like archive with exact ground truth.

Produces realistic multi-date 5-band (B02, B03, B04, B08, B11) L2A GeoTIFFs in
WGS84/UTM 44N for two areas of interest, with *real* land-cover changes
(construction, road expansion, water contraction/expansion, forest clearing)
and *nuisance* variation that must NOT be reported (clouds, cloud shadows,
haze, illumination differences, crop phenology, sub-pixel misregistration).
Ground-truth land cover and cloud/shadow masks are written separately so the
platform can be evaluated reproducibly. All imagery is clearly tagged SYNTHETIC.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .geotiff import Raster, write_geotiff

# Extended ground-truth classes
G_WATER, G_FOREST, G_CROP, G_BARE, G_BUILT, G_ROAD = 1, 2, 3, 4, 5, 6
GT_NAMES = {G_WATER: "water", G_FOREST: "forest", G_CROP: "cropland", G_BARE: "bare",
            G_BUILT: "built", G_ROAD: "road"}

SIG = {  # surface reflectance  blue, green, red, nir, swir1
    G_WATER: (0.055, 0.07, 0.045, 0.03, 0.015),
    G_FOREST: (0.03, 0.06, 0.035, 0.32, 0.16),
    "crop_green": (0.04, 0.085, 0.05, 0.38, 0.20),
    "crop_fallow": (0.09, 0.12, 0.15, 0.22, 0.30),
    G_BARE: (0.09, 0.12, 0.17, 0.24, 0.33),
    G_BUILT: (0.16, 0.17, 0.18, 0.21, 0.25),
    G_ROAD: (0.13, 0.14, 0.15, 0.18, 0.22),
    "cloud": (0.46, 0.46, 0.47, 0.49, 0.38),
}

SIZE = 768
RES = 10.0
EPSG = 32644  # WGS 84 / UTM zone 44N


def noise(shape, rng, beta=3.0):
    white = rng.standard_normal(shape)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    spec = np.fft.fft2(white) / f ** (beta / 2)
    spec[0, 0] = 0
    out = np.real(np.fft.ifft2(spec))
    out -= out.min()
    return out / out.max()


def _line(mask, p0, p1, width):
    rr, cc = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    (r0, c0), (r1, c1) = p0, p1
    d = np.array([r1 - r0, c1 - c0], float)
    L = np.hypot(*d)
    d /= L
    t = (rr - r0) * d[0] + (cc - c0) * d[1]
    dist = np.abs((rr - r0) * d[1] - (cc - c0) * d[0])
    mask |= (t >= 0) & (t <= L) & (dist <= width / 2)
    return mask


def _ellipse(shape, center, axes, angle=0.0):
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    a = np.deg2rad(angle)
    y, x = rr - center[0], cc - center[1]
    u = x * np.cos(a) + y * np.sin(a)
    v = -x * np.sin(a) + y * np.cos(a)
    return (u / axes[1]) ** 2 + (v / axes[0]) ** 2 <= 1


def _blocks(lc, r0, r1, c0, c1, rng, period=(13, 12), size=(9, 8), dropout=0.12, street=True):
    for r in range(r0, r1, period[0]):
        for c in range(c0, c1, period[1]):
            if rng.random() < dropout:
                continue
            h = size[0] + rng.integers(-2, 2)
            w = size[1] + rng.integers(-2, 2)
            lc[r:r + h, c:c + w] = G_BUILT
    if street:
        for r in range(r0 + size[0] + 1, r1, period[0]):
            lc[r:r + 2, c0:c1] = np.where(lc[r:r + 2, c0:c1] == G_WATER, G_WATER, G_ROAD)


@dataclass
class SceneSpec:
    day: date
    illum: float = 1.0
    haze: float = 0.0
    cloud: float = 0.0
    shift: tuple = (0.0, 0.0)
    sun_az: float = 140.0
    events: list = field(default_factory=list)


# ------------------------------------------------------------------- AOI layouts
def _aoi_a(rng):
    lc = np.full((SIZE, SIZE), G_CROP, np.uint8)
    n = noise((SIZE, SIZE), rng, 3.2)
    lc[n > 0.66] = G_FOREST
    lc[n < 0.2] = G_BARE
    rows = np.arange(SIZE)
    centre = 430 + 60 * np.sin(rows / 130) + 25 * np.sin(rows / 47 + 1)
    width = 20 + 6 * np.sin(rows / 90)
    cc = np.arange(SIZE)[None, :]
    river = np.abs(cc - centre[:, None]) < width[:, None] / 2
    lake = _ellipse(lc.shape, (520, 165), (62, 95), 20)
    town_c0 = int(centre[280]) + 35
    _blocks(lc, 205, 355, town_c0, town_c0 + 150, rng)
    _blocks(lc, 600, 650, 120, 200, rng, dropout=0.3, street=False)  # village
    roads = np.zeros_like(river)
    _line(roads, (0, 60), (767, 700), 5)
    _line(roads, (282, 240), (282, town_c0 + 150), 4)
    lc[roads] = G_ROAD
    lc[lake] = G_WATER
    lc[river] = G_WATER
    bridge = np.zeros_like(river)
    _line(bridge, (282, 240), (282, town_c0), 4)
    lc[bridge & river] = G_ROAD
    ctx = {"centre": centre, "lake": ((520, 165), (62, 95), 20)}
    return lc, ctx


def _aoi_b(rng):
    lc = np.full((SIZE, SIZE), G_CROP, np.uint8)
    n = noise((SIZE, SIZE), rng, 3.0)
    lc[n > 0.58] = G_FOREST
    lc[n < 0.3] = G_BARE
    cols = np.arange(SIZE)
    centre = 300 + 40 * np.sin(cols / 100)
    rr = np.arange(SIZE)[:, None]
    stream = np.abs(rr - centre[None, :]) < 5
    lake = _ellipse(lc.shape, (560, 250), (80, 110), -10)
    _blocks(lc, 170, 230, 120, 190, rng, period=(12, 12), size=(8, 8), dropout=0.2)
    _blocks(lc, 430, 480, 590, 650, rng, period=(12, 12), size=(8, 8), dropout=0.2)
    roads = np.zeros_like(stream)
    _line(roads, (0, 380), (767, 380), 4)
    _line(roads, (200, 190), (470, 300), 4)
    lc[roads] = G_ROAD
    lc[lake] = G_WATER
    lc[stream] = G_WATER
    return lc, {"centre": centre, "lake": ((560, 250), (80, 110), -10)}


def _ev_construction(r0, r1, c0, c1, seed, street=True):
    def f(lc, ctx):
        _blocks(lc, r0, r1, c0, c1, np.random.default_rng(seed), dropout=0.1, street=street)
    return f


def _ev_road(p0, p1, width):
    def f(lc, ctx):
        m = _line(np.zeros(lc.shape, bool), p0, p1, width)
        lc[m & (lc != G_WATER)] = G_ROAD
    return f


def _ev_lake(scale, fill=G_BARE):
    def f(lc, ctx):
        c, ax, ang = ctx["lake"]
        full = _ellipse(lc.shape, c, ax, ang)
        new = _ellipse(lc.shape, c, (ax[0] * scale, ax[1] * scale), ang)
        lc[full & ~new & (lc == G_WATER)] = fill
        lc[new] = G_WATER
    return f


def _ev_clear(r0, r1, c0, c1):
    def f(lc, ctx):
        sub = lc[r0:r1, c0:c1]
        sub[sub == G_FOREST] = G_BARE
        sub[sub == G_CROP] = G_BARE
    return f


def _ev_flood(c0, c1, half_width):
    def f(lc, ctx):
        centre = ctx["centre"]
        rr = np.arange(SIZE)[:, None]
        m = np.abs(rr - centre[None, :]) < half_width
        m[:, :c0] = False
        m[:, c1:] = False
        lc[m & (lc != G_ROAD)] = G_WATER
    return f


def _forest_patch(lc, rng):
    lab, n = ndi.label(lc == G_FOREST)
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
    i = int(np.argsort(sizes)[-2]) + 1  # second-largest forest stand
    sl = ndi.find_objects(lab)[i - 1]
    r0 = sl[0].start + (sl[0].stop - sl[0].start) // 3
    c0 = sl[1].start + (sl[1].stop - sl[1].start) // 3
    return r0, r0 + 45, c0, c0 + 55


AOIS = {
    "AOI-A": {"x0": 712000.0, "y0": 2808000.0, "seed": 11, "layout": _aoi_a,
              "name": "River confluence sector (synthetic)"},
    "AOI-B": {"x0": 402000.0, "y0": 2562000.0, "seed": 23, "layout": _aoi_b,
              "name": "Plateau reservoir sector (synthetic)"},
}


def _schedule(aoi, lc0, ctx, rng):
    if aoi == "AOI-A":
        cx = int(ctx["centre"][445])
        fr = _forest_patch(lc0, rng)
        return [
            SceneSpec(date(2026, 1, 15), illum=1.0, haze=0.0, cloud=0.0),
            SceneSpec(date(2026, 4, 18), illum=1.04, haze=0.2, cloud=0.03,
                      events=[_ev_construction(420, 470, cx + 22, cx + 85, 5),
                              _ev_road((470, cx + 60), (600, cx + 150), 4)]),
            SceneSpec(date(2026, 4, 28), illum=0.9, haze=0.5, cloud=0.12, shift=(0.7, 1.4), sun_az=150),
            SceneSpec(date(2026, 7, 22), illum=1.13, haze=0.8, cloud=0.22, shift=(1.6, -2.3), sun_az=120,
                      events=[_ev_construction(118, 158, 560, 625, 7)]),
            SceneSpec(date(2026, 10, 14), illum=0.96, haze=0.1, cloud=0.02,
                      events=[_ev_lake(0.74), _ev_road((300, 255), (680, 619), 11),
                              _ev_clear(*fr)]),
        ]
    return [
        SceneSpec(date(2026, 2, 10), illum=1.0, haze=0.1, cloud=0.0),
        SceneSpec(date(2026, 6, 5), illum=1.1, haze=0.3, cloud=0.05, shift=(-1.2, 0.8),
                  events=[_ev_lake(0.82), _ev_construction(170, 230, 192, 250, 9)]),
        SceneSpec(date(2026, 11, 1), illum=0.93, haze=0.4, cloud=0.15, shift=(0.5, -0.9), sun_az=160,
                  events=[_ev_flood(100, 400, 13), _ev_lake(0.95, G_BARE),
                          _ev_construction(470, 500, 330, 380, 13, street=False)]),
    ]


# ------------------------------------------------------------------- rendering
def render(lc, day: date, spec: SceneSpec, fields, phases, rng):
    h, w = lc.shape
    refl = np.zeros((5, h, w), np.float32)
    doy = day.timetuple().tm_yday
    for cls in (G_WATER, G_FOREST, G_BARE, G_BUILT, G_ROAD):
        m = lc == cls
        refl[:, m] = np.array(SIG[cls], np.float32)[:, None]
    # crop phenology: each field has its own phase on a ~6-month (two-season) cycle
    green = 0.5 + 0.5 * np.sin(2 * np.pi * doy / 182.0 + phases[fields])
    crop = lc == G_CROP
    g = green[crop][None, :]
    refl[:, crop] = (np.array(SIG["crop_green"])[:, None] * g + np.array(SIG["crop_fallow"])[:, None] * (1 - g))
    # forest seasonality (mild)
    forest = lc == G_FOREST
    refl[3, forest] *= 0.92 + 0.08 * np.sin(2 * np.pi * (doy - 100) / 365)
    # texture
    tex = 1 + 0.05 * (noise((h, w), rng, 1.6) - 0.5) * 2
    built = (lc == G_BUILT)
    roof = 1 + 0.12 * rng.standard_normal((h, w))
    refl *= tex[None]
    refl[:, built] *= np.clip(roof[built], 0.75, 1.25)[None, :]
    # water turbidity
    water = lc == G_WATER
    refl[:3, water] *= 1 + 0.15 * (noise((h, w), rng, 2.5)[water] - 0.5)

    gt_cloud = np.zeros((h, w), bool)
    gt_shadow = np.zeros((h, w), bool)
    # haze (wavelength dependent, additive)
    if spec.haze:
        hz = spec.haze * noise((h, w), rng, 3.5)
        for i, k in enumerate((0.03, 0.022, 0.016, 0.008, 0.002)):
            refl[i] += k * hz
    refl *= spec.illum
    if spec.cloud:
        cn = noise((h, w), rng, 3.4)
        thr = np.quantile(cn, 1 - spec.cloud)
        alpha = np.clip((cn - thr) / 0.06, 0, 1)
        gt_cloud = alpha > 0.15
        az = np.deg2rad(spec.sun_az)
        dy, dx = int(round(np.cos(az) * 60)), int(round(-np.sin(az) * 60))
        sh_alpha = np.roll(np.roll(alpha, dy, 0), dx, 1) * (alpha < 0.05)
        gt_shadow = sh_alpha > 0.2
        refl *= (1 - 0.65 * sh_alpha)[None]
        cloud = np.array(SIG["cloud"], np.float32)[:, None, None]
        refl = refl * (1 - alpha[None]) + cloud * alpha[None]
    if spec.shift != (0.0, 0.0):
        refl = np.stack([ndi.shift(b, spec.shift, order=1, mode="nearest") for b in refl])
        gt_cloud = ndi.shift(gt_cloud.astype(np.uint8), spec.shift, order=0, mode="nearest").astype(bool)
        gt_shadow = ndi.shift(gt_shadow.astype(np.uint8), spec.shift, order=0, mode="nearest").astype(bool)
    refl += rng.normal(0, 0.003, refl.shape).astype(np.float32)
    dn = np.clip(refl * 10000, 1, 65535).astype(np.uint16)
    return dn, gt_cloud, gt_shadow


def _fields(shape, rng):
    fid = np.zeros(shape, np.int32)
    k = 0
    r = 0
    while r < shape[0]:
        hh = int(rng.integers(22, 46))
        c = 0
        while c < shape[1]:
            ww = int(rng.integers(22, 52))
            fid[r:r + hh, c:c + ww] = k
            k += 1
            c += ww
        r += hh
    return fid, rng.uniform(0, 2 * np.pi, k)


def generate(out_dir: Path, gt_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for aoi, cfg in AOIS.items():
        rng = np.random.default_rng(cfg["seed"])
        lc, ctx = cfg["layout"](rng)
        fields, phases = _fields(lc.shape, rng)
        transform = (cfg["x0"], RES, 0.0, cfg["y0"], 0.0, -RES)
        for spec in _schedule(aoi, lc, ctx, rng):
            for ev in spec.events:
                ev(lc, ctx)
            dn, gtc, gts = render(lc, spec.day, spec, fields, phases, rng)
            stamp = spec.day.strftime("%Y%m%d")
            name = f"S2_SYN_{aoi}_{stamp}_L2A"
            meta = {
                "ACQUISITION_DATE": spec.day.isoformat(), "SENSOR": "Sentinel-2 MSI (synthetic)",
                "PROCESSING_LEVEL": "L2A", "AOI_NAME": f"{aoi} {cfg['name']}", "SYNTHETIC": "true",
                "CLOUDY_PIXEL_PERCENTAGE": f"{100 * gtc.mean():.1f}", "BOA_ADD_OFFSET": "0",
            }
            write_geotiff(out_dir / f"{name}.tif",
                          Raster(dn, transform, EPSG, 0, ["B02", "B03", "B04", "B08", "B11"], meta))
            qa = np.zeros(lc.shape, np.uint8)
            qa[gts] = 2
            qa[gtc] = 1
            lc_shifted = lc if spec.shift == (0.0, 0.0) else ndi.shift(lc, spec.shift, order=0, mode="nearest")
            write_geotiff(gt_dir / f"{name}_landcover.tif",
                          Raster(lc.copy(), transform, EPSG, None, ["landcover_true_geometry"], {"CLASSES": json.dumps(GT_NAMES)}))
            write_geotiff(gt_dir / f"{name}_qa.tif", Raster(qa, transform, EPSG, None, ["qa"], {"CODES": "0 clear,1 cloud,2 shadow"}))
            del lc_shifted
            manifest.append({"scene": name, "aoi": aoi, "date": spec.day.isoformat(),
                             "injected_shift_px": list(spec.shift), "illumination": spec.illum,
                             "haze": spec.haze, "cloud_fraction": round(float(gtc.mean()), 4),
                             "shadow_fraction": round(float(gts.mean()), 4)})
    (gt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
