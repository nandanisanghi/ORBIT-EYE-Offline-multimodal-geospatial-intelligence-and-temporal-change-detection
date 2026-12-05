"""FastAPI service: the analyst workspace back-end. Runs entirely offline."""
from __future__ import annotations

import csv
import io
import json
import platform
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import __version__, change, features, render
from .config import ROOT, settings
from .pipeline import Engine
from .preprocess import sha256
from .search import Searcher

app = FastAPI(title="ORBIT-EYE", version=__version__,
              description="Offline multimodal geospatial intelligence & temporal change detection")
_state: dict = {}
_lock = threading.RLock()
PNG = "image/png"


def eng() -> Engine:
    if "engine" not in _state:
        with _lock:
            if "engine" not in _state:
                _state["engine"] = Engine(settings)
    return _state["engine"]


def searcher() -> Searcher:
    if "searcher" not in _state:
        with _lock:
            if "searcher" not in _state:
                _state["searcher"] = Searcher(eng())
    return _state["searcher"]


def png(data: bytes) -> Response:
    return Response(data, media_type=PNG, headers={"Cache-Control": "max-age=3600"})


def _probe_backends() -> dict:
    import importlib.util

    caps = {}
    for mod in ("rasterio", "faiss", "torch", "open_clip"):
        if importlib.util.find_spec(mod) is None:
            caps[mod] = "not installed (pure-Python fallback in use)"
            continue
        try:
            __import__(mod)
            caps[mod] = "available"
        except Exception as exc:  # e.g. native DLLs blocked by OS policy
            caps[mod] = f"installed but cannot load ({type(exc).__name__}); fallback in use"
    return caps


def _warmup():
    try:
        searcher()
        _state["caps"] = _probe_backends()
        clusters()
    except Exception as exc:  # warm-up must never take the service down
        print("warm-up failed:", exc)


@app.on_event("startup")
def _startup():
    threading.Thread(target=_warmup, daemon=True).start()


# ----------------------------------------------------------------- system
@app.get("/api/system")
def system():
    e = eng()
    caps = _state.get("caps", {"status": "probing optional backends…"})
    n = {k: e.store.one(f"SELECT COUNT(*) n FROM {k}")["n"] for k in ("scenes", "tiles", "change_runs", "changes", "reviews")}
    area = sum(s["rows"] * s["cols"] * s["res"] ** 2 for s in e.store.q("SELECT rows, cols, res FROM scenes")) / 1e6
    return {"product": "ORBIT-EYE", "version": __version__, "mode": "offline (no external network calls)",
            "python": platform.python_version(), "counts": n, "indexed_area_km2": round(area, 1),
            "optional_backends": caps, "vector_backend": searcher().ms.backend,
            "settings": {"tile_px": settings.tile_size, "min_change_area_px": settings.min_change_area_px,
                         "report_confidence": settings.report_confidence, "review_confidence": settings.review_confidence},
            "aois": e.store.q("SELECT * FROM aois ORDER BY id")}


# ----------------------------------------------------------------- scenes
@app.get("/api/scenes")
def scenes(aoi: str | None = None):
    sql = "SELECT id, aoi, date, sensor, epsg, crs_name, rows, cols, res, bounds_lonlat, cloud_pct, shadow_pct, reg_dy, reg_dx, reg_conf, sha256, size_bytes, meta FROM scenes"
    return eng().store.q(sql + (" WHERE aoi=? ORDER BY date" if aoi else " ORDER BY aoi, date"), (aoi,) if aoi else ())


@app.get("/api/scenes/{sid}")
def scene(sid: str):
    try:
        return eng().scene(sid)
    except KeyError:
        raise HTTPException(404, "scene not found")


@app.get("/api/scenes/{sid}/image.png")
def scene_image(sid: str, mode: str = "rgb", size: int = 768):
    e = eng()
    if mode == "rgb" and size <= 1024:
        p = settings.products_dir / sid / "quicklook.png"
        if p.exists() and size == 1024:
            return FileResponse(p, media_type=PNG)
    refl, valid, cloud, shadow = e.aligned(sid)
    if mode == "false":
        img = render.false_color(refl)
    elif mode == "ndvi":
        img = render.ndvi_color(e.products(sid)["ndvi"].astype(np.float32))
    elif mode == "class":
        img = render.class_color(e.products(sid)["cls"])
    elif mode == "qa":
        img = render.overlay(render.true_color(refl), [(cloud, (255, 255, 255), 170), (shadow, (120, 0, 200), 170)])
    else:
        img = render.true_color(refl)
    return png(render.png(img, size))


@app.get("/api/scenes/{sid}/verify")
def verify(sid: str):
    s = eng().scene(sid)
    digest = sha256(s["path"])
    ok = digest == s["sha256"]
    eng().store.audit("analyst", "integrity_check", sid, {"ok": ok})
    return {"scene": sid, "sha256_recorded": s["sha256"], "sha256_now": digest, "intact": ok}


@app.get("/api/scene-tiles/{sid}")
def scene_tiles(sid: str):
    return {f"{t['trow']},{t['tcol']}": t["id"] for t in searcher().tiles.values() if t["scene_id"] == sid}


@app.get("/api/tiles/{tid}")
def tile(tid: int):
    t = searcher().tiles.get(tid)
    if not t:
        raise HTTPException(404)
    return t


@app.get("/api/tiles/{tid}/image.png")
def tile_image(tid: int, mode: str = "rgb", size: int = 192):
    t = searcher().tiles.get(tid)
    if not t:
        raise HTTPException(404)
    data, _ = eng().chip(t["scene_id"], [t["r0"], t["c0"], t["r0"] + t["size"], t["c0"] + t["size"]], size, mode, pad=0, min_side=t["size"])
    return png(data)


# ----------------------------------------------------------------- search
class TextQuery(BaseModel):
    query: str
    k: int = 24
    aoi: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    max_cloud: float | None = None


@app.post("/api/search/text")
def search_text(q: TextQuery):
    t = time.perf_counter()
    out = searcher().text(q.query, q.k, q.aoi, {"date_from": q.date_from, "date_to": q.date_to, "max_cloud": q.max_cloud})
    out["latency_ms"] = round(1000 * (time.perf_counter() - t), 1)
    eng().store.audit("analyst", "search_text", q.query, {"results": out["total"]})
    return out


@app.get("/api/search/similar/{tid}")
def search_similar(tid: int, k: int = 24, other_locations: bool = True, aoi: str | None = None):
    t = time.perf_counter()
    if tid not in searcher().tiles:
        raise HTTPException(404)
    out = searcher().similar(tile_id=tid, k=k, other_locations=other_locations, aoi=aoi)
    out["latency_ms"] = round(1000 * (time.perf_counter() - t), 1)
    return out


@app.post("/api/search/upload")
async def search_upload(file: UploadFile = File(...), k: int = 24):
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((64, 64), Image.BILINEAR)
    except Exception:
        raise HTTPException(400, "Unsupported image")
    feat = features.rgb_descriptor(np.asarray(img))
    out = searcher().similar(rgb_feat=feat, k=k)
    eng().store.audit("analyst", "search_image_upload", file.filename or "upload", {"bytes": len(raw)})
    return out


@app.get("/api/discovery/clusters")
def clusters(min_size: int = 10):
    key = f"clusters{min_size}"
    if key not in _state:
        _state[key] = searcher().clusters(min_size)
    return _state[key]


# ----------------------------------------------------------------- change
class ChangeRequest(BaseModel):
    scene_a: str
    scene_b: str
    force: bool = False


@app.post("/api/change/run")
def change_run(req: ChangeRequest):
    try:
        run = eng().run_change(req.scene_a, req.scene_b, actor="analyst", force=req.force)
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc))
    searcher()._changes = None
    return run_detail(run["id"])


@app.get("/api/change/runs")
def runs(aoi: str | None = None):
    sql = "SELECT * FROM change_runs" + (" WHERE aoi=?" if aoi else "") + " ORDER BY aoi, date_a, date_b"
    return eng().store.q(sql, (aoi,) if aoi else ())


@app.get("/api/change/runs/{rid}")
def run_detail(rid: str):
    r = eng().store.one("SELECT * FROM change_runs WHERE id=?", (rid,))
    if not r:
        raise HTTPException(404)
    r["objects"] = eng().store.q("SELECT * FROM changes WHERE run_id=? ORDER BY status, confidence DESC", (rid,))
    r["reason_labels"] = change.REASON_LABEL
    r["category_labels"] = change.CAT_LABEL
    return r


@app.get("/api/change/runs/{rid}/overlay.png")
def run_overlay(rid: str, layer: str = "changes", base: str = "after", size: int = 768):
    e = eng()
    r = e.store.one("SELECT * FROM change_runs WHERE id=?", (rid,))
    if not r:
        raise HTTPException(404)
    ras = e.run_rasters(rid)
    sid = r["scene_b"] if base == "after" else r["scene_a"]
    refl = e.aligned(sid)[0]
    img = render.true_color(refl)
    if layer == "none":
        return png(render.png(img, size))
    img = (img * 0.75).astype(np.uint8)
    layers = []
    if layer in ("changes", "all"):
        for cat, code in change.CAT_CODE.items():
            col = render.CHANGE_COLORS[cat]
            for st, a in ((1, 210), (2, 140)):
                m = (ras["category"] == code) & (ras["status"] == st)
                if m.any():
                    layers.append((m, col, a))
                    layers.append((render.outline(m), (255, 255, 255), 255 if st == 1 else 140))
    if layer in ("suppressed", "all"):
        pal = [(255, 255, 255), (130, 90, 200), (255, 140, 0), (255, 220, 0), (200, 200, 0), (0, 200, 160),
               (120, 120, 255), (80, 220, 80), (160, 160, 160), (255, 80, 160)]
        for i in range(1, len(change.REASONS) + 1):
            m = ras["reason"] == i
            if m.any():
                layers.append((m, pal[i - 1], 110))
    if layer == "naive":
        layers.append((ras["naive"], (255, 0, 80), 170))
    if layer == "class_a":
        return png(render.png(render.class_color(ras["cls_a"]), size))
    if layer == "class_b":
        return png(render.png(render.class_color(ras["cls_b"]), size))
    return png(render.png(render.overlay(img, layers), size))


@app.get("/api/changes")
def changes(status: str | None = None, review_status: str | None = None, aoi: str | None = None,
            category: str | None = None, limit: int = 500):
    where, args = [], []
    for col, v in (("status", status), ("review_status", review_status), ("aoi", aoi), ("category", category)):
        if v:
            where.append(f"{col}=?")
            args.append(v)
    sql = "SELECT * FROM changes" + (" WHERE " + " AND ".join(where) if where else "")
    sql += " ORDER BY CASE status WHEN 'review' THEN 0 WHEN 'reported' THEN 1 ELSE 2 END, confidence DESC LIMIT ?"
    return eng().store.q(sql, (*args, limit))


@app.get("/api/changes/{cid}")
def change_detail(cid: str):
    c = eng().store.one("SELECT * FROM changes WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404)
    c["run"] = eng().store.one("SELECT id, scene_a, scene_b, provenance, params FROM change_runs WHERE id=?", (c["run_id"],))
    c["reviews"] = eng().store.q("SELECT * FROM reviews WHERE change_id=? ORDER BY id", (cid,))
    c["category_label"] = change.CAT_LABEL[c["category"]]
    return c


@app.get("/api/changes/{cid}/chip.png")
def change_chip(cid: str, which: str = "after", size: int = 224, mode: str = "rgb"):
    e = eng()
    c = e.store.one("SELECT * FROM changes WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404)
    r = e.store.one("SELECT scene_a, scene_b FROM change_runs WHERE id=?", (c["run_id"],))
    sid = r["scene_a"] if which == "before" else r["scene_b"]
    data, sl = e.chip(sid, c["bbox_px"], size, mode)
    if which == "mask":
        ras = e.run_rasters(c["run_id"])
        base = render.true_color(e.aligned(r["scene_b"])[0][:, sl[0], sl[1]])
        m = ras["object"][sl] == c["metrics"]["oid"]
        other = (ras["status"][sl] > 0) & ~m
        img = render.overlay((base * 0.7).astype(np.uint8),
                             [(m, render.CHANGE_COLORS[c["category"]], 200), (render.outline(m), (255, 255, 255), 255),
                              (other, (150, 150, 150), 90)])
        data = render.png(img, size)
    return png(data)


@app.get("/api/changes/{cid}/timeline")
def change_timeline(cid: str):
    try:
        return eng().timeline(cid)
    except KeyError:
        raise HTTPException(404)


class Review(BaseModel):
    decision: str  # confirmed | rejected | uncertain
    analyst: str = "analyst"
    note: str = ""


@app.post("/api/changes/{cid}/review")
def review(cid: str, rv: Review):
    if rv.decision not in ("confirmed", "rejected", "uncertain"):
        raise HTTPException(400, "decision must be confirmed, rejected or uncertain")
    e = eng()
    c = e.store.one("SELECT id FROM changes WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404)
    from .store import now

    e.store.insert("reviews", {"change_id": cid, "decision": rv.decision, "analyst": rv.analyst[:60],
                               "note": rv.note[:2000], "created_at": now()})
    e.store.execute("UPDATE changes SET review_status=? WHERE id=?", (rv.decision, cid))
    e.store.audit(rv.analyst[:60], "review", cid, {"decision": rv.decision, "note": rv.note[:200]})
    return {"ok": True, "reliability": e.reliability()}


# ------------------------------------------------------------- provenance
@app.get("/api/audit")
def audit(limit: int = 200):
    return eng().store.q("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))


@app.post("/api/ingest")
def ingest():
    logs = []
    out = eng().ingest(actor="analyst", log=logs.append)
    _state.pop("searcher", None)
    for k in [k for k in _state if k.startswith("clusters")]:
        _state.pop(k)
    out["log"] = logs
    return out


@app.get("/api/export/changes.geojson")
def export_geojson(status: str | None = None, run_id: str | None = None):
    sql, args = "SELECT * FROM changes WHERE 1=1", []
    if status:
        sql += " AND status=?"
        args.append(status)
    if run_id:
        sql += " AND run_id=?"
        args.append(run_id)
    feats = []
    for c in eng().store.q(sql, args):
        props = {k: c[k] for k in ("id", "run_id", "aoi", "category", "status", "confidence", "area_m2",
                                   "near_water_m", "date_a", "date_b", "review_status")}
        props["evidence"] = c["metrics"]
        props["reasons"] = c["reasons"]
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [c["polygon"]]},
                      "properties": props})
    eng().store.audit("analyst", "export_geojson", run_id or "all", {"features": len(feats)})
    return JSONResponse({"type": "FeatureCollection", "name": "orbiteye_changes", "features": feats},
                        headers={"Content-Disposition": "attachment; filename=orbiteye_changes.geojson"})


@app.get("/api/export/changes.csv")
def export_csv():
    rows = eng().store.q("SELECT * FROM changes ORDER BY run_id, id")
    buf = io.StringIO()
    cols = ["id", "run_id", "aoi", "category", "status", "confidence", "area_m2", "lon", "lat", "near_water_m",
            "date_a", "date_b", "review_status"]
    w = csv.writer(buf)
    w.writerow(cols)
    for r in rows:
        w.writerow([r[c] for c in cols])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=orbiteye_changes.csv"})


@app.get("/api/evaluation")
def evaluation():
    p = settings.reports_dir / "evaluation.json"
    if not p.exists():
        raise HTTPException(404, "Run `python run.py evaluate` first")
    return json.loads(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ web UI
WEB = ROOT / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")
