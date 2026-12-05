"""Dependency-free GeoTIFF / Cloud-Optimised GeoTIFF I/O.

Reads striped or tiled TIFFs (uncompressed or DEFLATE, horizontal predictor,
chunky or planar layout, 8/16/32/64-bit int/float) and their GeoTIFF keys.
Writes standards-compliant multi-band GeoTIFFs that GDAL/QGIS open directly.
When rasterio is importable it is used as a fallback for exotic codecs (LZW,
JPEG, ...); on machines where native DLLs are blocked this module alone
is enough.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

# TIFF field types -> (struct code, size)
_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1),
          7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8),
          16: ("Q", 8)}

T_WIDTH, T_LENGTH, T_BITS, T_COMPRESSION, T_PHOTOMETRIC = 256, 257, 258, 259, 262
T_STRIP_OFFSETS, T_SPP, T_ROWS_PER_STRIP, T_STRIP_BYTES = 273, 277, 278, 279
T_PLANAR, T_PREDICTOR, T_EXTRA, T_SAMPLE_FORMAT = 284, 317, 338, 339
T_TILE_W, T_TILE_L, T_TILE_OFFSETS, T_TILE_BYTES = 322, 323, 324, 325
T_PIXEL_SCALE, T_TIEPOINT, T_GEOKEYS, T_GDAL_META, T_GDAL_NODATA = 33550, 33922, 34735, 42112, 42113


@dataclass
class Raster:
    """In-memory raster: (bands, rows, cols) array + georeferencing."""

    data: np.ndarray
    transform: tuple  # (x0, pixel_w, 0, y0, 0, -pixel_h)  GDAL order
    epsg: int
    nodata: float | None = None
    band_names: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.data.shape

    @property
    def res(self) -> float:
        return float(self.transform[1])


# --------------------------------------------------------------------------- read
class _Reader:
    def __init__(self, buf: bytes):
        self.buf = buf
        bo = buf[:2]
        if bo == b"II":
            self.e = "<"
        elif bo == b"MM":
            self.e = ">"
        else:
            raise ValueError("Not a TIFF file")
        magic = struct.unpack(self.e + "H", buf[2:4])[0]
        if magic == 42:
            self.big = False
            self.ifd = struct.unpack(self.e + "I", buf[4:8])[0]
        elif magic == 43:
            self.big = True
            self.ifd = struct.unpack(self.e + "Q", buf[8:16])[0]
        else:
            raise ValueError("Unsupported TIFF magic")

    def tags(self) -> dict:
        e, buf, off = self.e, self.buf, self.ifd
        if self.big:
            n = struct.unpack(e + "Q", buf[off:off + 8])[0]
            off += 8
            esz, inline = 20, 8
        else:
            n = struct.unpack(e + "H", buf[off:off + 2])[0]
            off += 2
            esz, inline = 12, 4
        out = {}
        for i in range(n):
            ent = off + i * esz
            tag, typ = struct.unpack(e + "HH", buf[ent:ent + 4])
            if self.big:
                count = struct.unpack(e + "Q", buf[ent + 4:ent + 12])[0]
                vpos = ent + 12
            else:
                count = struct.unpack(e + "I", buf[ent + 4:ent + 8])[0]
                vpos = ent + 8
            if typ not in _TYPES:
                continue
            code, size = _TYPES[typ]
            total = size * count
            if total > inline:
                ptr = struct.unpack(e + ("Q" if self.big else "I"), buf[vpos:vpos + inline])[0]
            else:
                ptr = vpos
            raw = buf[ptr:ptr + total]
            if typ == 2:
                out[tag] = raw.rstrip(b"\x00").decode("latin-1")
            elif typ in (5, 10):
                vals = struct.unpack(e + code[0] * (2 * count), raw)
                out[tag] = [vals[k] / vals[k + 1] if vals[k + 1] else 0.0 for k in range(0, len(vals), 2)]
            else:
                out[tag] = list(struct.unpack(e + code * count, raw))
        return out


def _dtype(bits: int, fmt: int, endian: str) -> np.dtype:
    kind = {1: "u", 2: "i", 3: "f"}.get(fmt, "u")
    return np.dtype(f"{endian}{kind}{bits // 8}")


def _decode(chunk: bytes, compression: int, predictor: int, dt: np.dtype, shape: tuple) -> np.ndarray:
    if compression == 1:
        raw = chunk
    elif compression in (8, 32946):
        raw = zlib.decompress(chunk)
    else:
        raise NotImplementedError(f"TIFF compression {compression}")
    n = int(np.prod(shape))
    arr = np.frombuffer(raw, dtype=dt, count=n).reshape(shape).copy()
    if predictor == 2:  # horizontal differencing along columns
        arr = np.cumsum(arr, axis=1, dtype=arr.dtype)
    return arr


def _parse_gdal_meta(xml: str) -> tuple[dict, dict]:
    import re

    meta, names = {}, {}
    for m in re.finditer(r'<Item name="([^"]+)"(?: sample="(\d+)")?(?: role="([^"]+)")?>([^<]*)</Item>', xml):
        name, sample, role, value = m.groups()
        if sample is not None and role == "description":
            names[int(sample)] = value
        elif sample is None:
            meta[name] = value
    return meta, names


def read_geotiff(path: str | Path) -> Raster:
    path = Path(path)
    buf = path.read_bytes()
    try:
        return _read_native(buf)
    except NotImplementedError:
        return _read_rasterio(path)


def _read_native(buf: bytes) -> Raster:
    r = _Reader(buf)
    t = r.tags()
    w, h = t[T_WIDTH][0], t[T_LENGTH][0]
    spp = t.get(T_SPP, [1])[0]
    bits = t.get(T_BITS, [8])[0]
    fmt = t.get(T_SAMPLE_FORMAT, [1])[0]
    comp = t.get(T_COMPRESSION, [1])[0]
    pred = t.get(T_PREDICTOR, [1])[0]
    planar = t.get(T_PLANAR, [1])[0]
    if pred not in (1, 2):
        raise NotImplementedError(f"TIFF predictor {pred}")
    dt = _dtype(bits, fmt, r.e)
    out = np.zeros((spp, h, w), dtype=dt.newbyteorder("="))

    if T_TILE_W in t:
        tw, tl = t[T_TILE_W][0], t[T_TILE_L][0]
        offs, cnts = t[T_TILE_OFFSETS], t[T_TILE_BYTES]
        across, down = -(-w // tw), -(-h // tl)
        per_plane = across * down
        for idx, (o, c) in enumerate(zip(offs, cnts)):
            plane, k = (idx // per_plane, idx % per_plane) if planar == 2 else (None, idx)
            ty, tx = divmod(k, across)
            shape = (tl, tw) if planar == 2 else (tl, tw, spp)
            block = _decode(buf[o:o + c], comp, pred, dt, shape)
            y0, x0 = ty * tl, tx * tw
            hh, ww = min(tl, h - y0), min(tw, w - x0)
            if planar == 2:
                out[plane, y0:y0 + hh, x0:x0 + ww] = block[:hh, :ww]
            else:
                out[:, y0:y0 + hh, x0:x0 + ww] = np.moveaxis(block[:hh, :ww], -1, 0)
    else:
        rps = t.get(T_ROWS_PER_STRIP, [h])[0]
        offs, cnts = t[T_STRIP_OFFSETS], t[T_STRIP_BYTES]
        per_plane = -(-h // rps)
        for idx, (o, c) in enumerate(zip(offs, cnts)):
            plane, k = (idx // per_plane, idx % per_plane) if planar == 2 else (None, idx)
            y0 = k * rps
            hh = min(rps, h - y0)
            shape = (hh, w) if planar == 2 else (hh, w, spp)
            block = _decode(buf[o:o + c], comp, pred, dt, shape)
            if planar == 2:
                out[plane, y0:y0 + hh] = block
            else:
                out[:, y0:y0 + hh] = np.moveaxis(block, -1, 0)

    scale = t.get(T_PIXEL_SCALE, [1.0, 1.0, 0.0])
    tie = t.get(T_TIEPOINT, [0, 0, 0, 0.0, 0.0, 0.0])
    x0 = tie[3] - tie[0] * scale[0]
    y0 = tie[4] + tie[1] * scale[1]
    transform = (x0, scale[0], 0.0, y0, 0.0, -scale[1])
    epsg = _epsg_from_geokeys(t.get(T_GEOKEYS, []))
    nodata = None
    if T_GDAL_NODATA in t:
        try:
            nodata = float(t[T_GDAL_NODATA])
        except ValueError:
            nodata = None
    meta, names = _parse_gdal_meta(t.get(T_GDAL_META, ""))
    band_names = [names.get(i, f"band{i + 1}") for i in range(spp)]
    return Raster(out, transform, epsg, nodata, band_names, meta)


def _epsg_from_geokeys(keys: list) -> int:
    if len(keys) < 4:
        return 0
    n = keys[3]
    for i in range(n):
        kid, loc, _cnt, val = keys[4 + 4 * i: 8 + 4 * i]
        if kid in (3072, 2048) and loc == 0:
            return int(val)
    return 0


def _read_rasterio(path: Path) -> Raster:
    try:
        import rasterio  # noqa: WPS433 (optional)
    except Exception as exc:  # ImportError or OS-level DLL blocks
        raise NotImplementedError(f"{path.name}: codec unsupported natively and rasterio unavailable ({exc})")
    with rasterio.open(path) as ds:
        data = ds.read()
        tr = ds.transform
        return Raster(data, (tr.c, tr.a, tr.b, tr.f, tr.d, tr.e), ds.crs.to_epsg() or 0, ds.nodata,
                      list(ds.descriptions or []), dict(ds.tags()))


# -------------------------------------------------------------------------- write
def write_geotiff(path: str | Path, raster: Raster) -> None:
    """Write an uncompressed, band-sequential GeoTIFF (GDAL compatible)."""
    data = np.ascontiguousarray(raster.data)
    if data.ndim == 2:
        data = data[None]
    spp, h, w = data.shape
    dt = data.dtype
    fmt = 3 if dt.kind == "f" else (2 if dt.kind == "i" else 1)
    bits = dt.itemsize * 8
    data = data.astype(dt.newbyteorder("<"), copy=False)

    x0, sx, _, y0, _, sy = raster.transform
    geographic = raster.epsg == 4326 or (4000 <= raster.epsg < 5000)
    geokeys = [1, 1, 0, 3,
               1024, 0, 1, 2 if geographic else 1,
               1025, 0, 1, 1,
               2048 if geographic else 3072, 0, 1, int(raster.epsg)]

    items = "".join(f'<Item name="{escape(str(k))}">{escape(str(v))}</Item>' for k, v in raster.metadata.items())
    items += "".join(f'<Item name="DESCRIPTION" sample="{i}" role="description">{escape(n)}</Item>'
                     for i, n in enumerate(raster.band_names))
    gdal_xml = f"<GDALMetadata>{items}</GDALMetadata>"

    entries = [
        (T_WIDTH, 4, [w]), (T_LENGTH, 4, [h]), (T_BITS, 3, [bits] * spp), (T_COMPRESSION, 3, [1]),
        (T_PHOTOMETRIC, 3, [1]), (T_STRIP_OFFSETS, 4, [0] * spp), (T_SPP, 3, [spp]),
        (T_ROWS_PER_STRIP, 4, [h]), (T_STRIP_BYTES, 4, [h * w * dt.itemsize] * spp), (T_PLANAR, 3, [2]),
    ]
    if spp > 1:
        entries.append((T_EXTRA, 3, [0] * (spp - 1)))
    entries += [
        (T_SAMPLE_FORMAT, 3, [fmt] * spp), (T_PIXEL_SCALE, 12, [sx, -sy, 0.0]),
        (T_TIEPOINT, 12, [0.0, 0.0, 0.0, x0, y0, 0.0]), (T_GEOKEYS, 3, geokeys), (T_GDAL_META, 2, gdal_xml),
    ]
    if raster.nodata is not None:
        entries.append((T_GDAL_NODATA, 2, str(raster.nodata)))
    entries.sort(key=lambda e: e[0])

    ifd_off = 8
    ifd_size = 2 + 12 * len(entries) + 4
    extra = bytearray()
    extra_base = ifd_off + ifd_size

    def encode(typ, vals):
        if typ == 2:
            return vals.encode("latin-1") + b"\x00"
        code, _ = _TYPES[typ]
        return struct.pack("<" + code * len(vals), *vals)

    # strip data placed after IFD + extra; compute extra first with placeholder offsets
    encoded = []
    for tag, typ, vals in entries:
        encoded.append([tag, typ, vals, encode(typ, vals)])
    # first pass to size extra
    extra_len = sum(len(b) + (len(b) & 1) for _, _, _, b in encoded if len(b) > 4)
    data_start = extra_base + extra_len
    band_bytes = h * w * dt.itemsize
    for e in encoded:
        if e[0] == T_STRIP_OFFSETS:
            e[2] = [data_start + i * band_bytes for i in range(spp)]
            e[3] = encode(4, e[2])

    ifd = bytearray(struct.pack("<H", len(encoded)))
    for tag, typ, vals, b in encoded:
        count = len(b) if typ == 2 else len(vals)
        if len(b) <= 4:
            ifd += struct.pack("<HHI", tag, typ, count) + b.ljust(4, b"\x00")
        else:
            ifd += struct.pack("<HHII", tag, typ, count, extra_base + len(extra))
            extra += b
            if len(b) & 1:
                extra += b"\x00"
    ifd += struct.pack("<I", 0)
    assert len(ifd) == ifd_size and extra_base + len(extra) == data_start

    with open(path, "wb") as f:
        f.write(b"II*\x00" + struct.pack("<I", ifd_off))
        f.write(ifd)
        f.write(extra)
        f.write(data.tobytes())
