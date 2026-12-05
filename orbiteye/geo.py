"""Coordinate handling: affine transforms, UTM <-> WGS84, footprints, distances.

Pure-math implementations (Krüger series) so no PROJ/pyproj install is required.
Supported CRSs: EPSG:4326 and WGS84 / UTM (EPSG:326xx north, 327xx south),
which covers Sentinel-2 L1C/L2A and Landsat Collection-2 products.
"""
from __future__ import annotations

import math

_A = 6378137.0
_F = 1 / 298.257223563
_K0 = 0.9996
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)


class CRSError(ValueError):
    pass


def validate_epsg(epsg: int) -> str:
    if epsg == 4326:
        return "WGS 84 (geographic)"
    if 32601 <= epsg <= 32660:
        return f"WGS 84 / UTM zone {epsg - 32600}N"
    if 32701 <= epsg <= 32760:
        return f"WGS 84 / UTM zone {epsg - 32700}S"
    raise CRSError(f"EPSG:{epsg} is not supported (use EPSG:4326 or WGS84/UTM)")


def utm_to_lonlat(x: float, y: float, epsg: int) -> tuple[float, float]:
    if epsg == 4326:
        return x, y
    zone = epsg % 100
    south = epsg >= 32700
    x -= 500000.0
    if south:
        y -= 10000000.0
    m = y / _K0
    mu = m / (_A * (1 - _E2 / 4 - 3 * _E2 ** 2 / 64 - 5 * _E2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - _E2)) / (1 + math.sqrt(1 - _E2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu) + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    n1 = _A / math.sqrt(1 - _E2 * math.sin(phi1) ** 2)
    t1 = math.tan(phi1) ** 2
    c1 = _EP2 * math.cos(phi1) ** 2
    r1 = _A * (1 - _E2) / (1 - _E2 * math.sin(phi1) ** 2) ** 1.5
    d = x / (n1 * _K0)
    lat = phi1 - (n1 * math.tan(phi1) / r1) * (
        d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * _EP2) * d ** 4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * _EP2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6
           + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * _EP2 + 24 * t1 ** 2) * d ** 5 / 120) / math.cos(phi1)
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    return math.degrees(lon0 + lon), math.degrees(lat)


def lonlat_to_utm(lon: float, lat: float, epsg: int) -> tuple[float, float]:
    if epsg == 4326:
        return lon, lat
    zone = epsg % 100
    south = epsg >= 32700
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    phi, lam = math.radians(lat), math.radians(lon)
    n = _A / math.sqrt(1 - _E2 * math.sin(phi) ** 2)
    t = math.tan(phi) ** 2
    c = _EP2 * math.cos(phi) ** 2
    a = math.cos(phi) * (lam - lon0)
    m = _A * ((1 - _E2 / 4 - 3 * _E2 ** 2 / 64 - 5 * _E2 ** 3 / 256) * phi
              - (3 * _E2 / 8 + 3 * _E2 ** 2 / 32 + 45 * _E2 ** 3 / 1024) * math.sin(2 * phi)
              + (15 * _E2 ** 2 / 256 + 45 * _E2 ** 3 / 1024) * math.sin(4 * phi)
              - (35 * _E2 ** 3 / 3072) * math.sin(6 * phi))
    x = _K0 * n * (a + (1 - t + c) * a ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * _EP2) * a ** 5 / 120) + 500000.0
    y = _K0 * (m + n * math.tan(phi) * (a ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * a ** 4 / 24
                                        + (61 - 58 * t + t ** 2 + 600 * c - 330 * _EP2) * a ** 6 / 720))
    if south:
        y += 10000000.0
    return x, y


def pixel_to_world(transform, row: float, col: float) -> tuple[float, float]:
    x0, sx, _, y0, _, sy = transform
    return x0 + col * sx, y0 + row * sy


def world_to_pixel(transform, x: float, y: float) -> tuple[float, float]:
    x0, sx, _, y0, _, sy = transform
    return (y - y0) / sy, (x - x0) / sx


def pixel_to_lonlat(transform, epsg: int, row: float, col: float) -> tuple[float, float]:
    x, y = pixel_to_world(transform, row, col)
    return utm_to_lonlat(x, y, epsg)


def bounds(transform, rows: int, cols: int) -> tuple[float, float, float, float]:
    x0, sx, _, y0, _, sy = transform
    xs = (x0, x0 + cols * sx)
    ys = (y0, y0 + rows * sy)
    return min(xs), min(ys), max(xs), max(ys)


def lonlat_bounds(transform, epsg: int, rows: int, cols: int) -> list[float]:
    pts = [pixel_to_lonlat(transform, epsg, r, c) for r in (0, rows) for c in (0, cols)]
    lons, lats = zip(*pts)
    return [min(lons), min(lats), max(lons), max(lats)]


def bbox_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def haversine_m(lon1, lat1, lon2, lat2) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))
