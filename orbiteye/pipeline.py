"""Orchestration: incremental ingest, AOI co-registration, tiling/indexing,
automatic change runs, temporal look-back and evidence chips."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import __version__, change, features, geo, render, spectral
from .config import Settings
from .preprocess import apply_shift, load_scene, phase_correlation, quality_masks, sha256, tile_grid
from .store import Store, now

AFTER_STATE = {
    "new_construction": lambda c: c == spectral.BUILT,
    "road_expansion": lambda c: c == spectral.BUILT,
    "water_contraction": lambda c: np.isin(c, [spectral.VEG, spectral.BARE, spectral.BUILT]),
    "water_expansion": lambda c: c == spectral.WATER,
    "vegetation_clearing": lambda c: np.isin(c, [spectral.BARE, spectral.BUILT]),
    "demolition": lambda c: np.isin(c, [spectral.VEG, spectral.BARE]),
}
CLEAR_CODES = [spectral.WATER, spectral.VEG, spectral.BARE, spectral.BUILT]


class Engine:
    def __init__(self, cfg: Settings):
        self.cfg = cfg.ensure()
        self.store = Store(cfg.db_path)
        self._aligned = lru_cache(maxsize=10)(self._load_aligned)
        self._products = lru_cache(maxsize=24)(self._load_products)
        self._runs = lru_cache(maxsize=8)(self._load_run)

    # ================================================================ ingest
    def ingest(self, folder: Path | None = None, actor: str = "system", auto_change: bool = True,
               log=print) -> dict:
        folder = Path(folder or self.cfg.incoming_dir)
        files = sorted({p.resolve() for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff")})
        candidates = []
        for p in files:
            digest = sha256(p)
            if self.store.one("SELECT id FROM scenes WHERE sha256=?", (digest,)):
                continue
            candidates.append((p, digest))
        # chronological order (date from metadata)
        loaded = []
        for p, digest in candidates:
            try:
                sc = load_scene(p)
                loaded.append((sc.date, p, digest, sc))
            except Exception as exc:  # report and continue: one bad file must not stop the batch
                log(f"  ! rejected {p.name}: {exc}")
                self.store.audit(actor, "ingest_rejected", p.name, {"error": str(exc)})
        loaded.sort(key=lambda t: (t[0], float(t[3].meta.get("CLOUDY_PIXEL_PERCENTAGE", 0))))
        new_ids, touched = [], set()
        for _, p, digest, sc in loaded:
            t0 = time.perf_counter()
            sid, aoi = self._ingest_scene(p, digest, sc)
            new_ids.append(sid)
            touched.add(aoi)
            log(f"  + {sid}  [{aoi}]  {time.perf_counter() - t0:.1f}s")
        runs = []
        if auto_change:
            for aoi in sorted(touched):
                scenes = self.store.q("SELECT id FROM scenes WHERE aoi=? ORDER BY date", (aoi,))
                for a, b in zip(scenes, scenes[1:]):
                    if not self.store.one("SELECT id FROM change_runs WHERE scene_a=? AND scene_b=?", (a["id"], b["id"])):
                        t0 = time.perf_counter()
                        run = self.run_change(a["id"], b["id"], actor="system", auto=True)
                        runs.append(run["id"])
                        log(f"  ~ change {run['id']}: {run['stats']['objects']}  {time.perf_counter() - t0:.1f}s")
        self.store.audit(actor, "ingest", str(folder), {"new_scenes": new_ids, "auto_change_runs": runs})
        return {"ingested": new_ids, "skipped_existing": len(files) - len(candidates), "change_runs": runs}

    def _assign_aoi(self, sc, bounds_ll) -> tuple[str, bool]:
        for a in self.store.q("SELECT * FROM aois WHERE epsg=?", (sc.epsg,)):
            if geo.bbox_iou(a["bounds"], bounds_ll) > 0.5:
                return a["id"], False
        name = sc.meta.get("AOI_NAME", "")
        aid = name.split()[0] if name.startswith("AOI-") else f"AOI-{len(self.store.q('SELECT id FROM aois')) + 1}"
        self.store.insert("aois", {"id": aid, "name": name or aid, "epsg": sc.epsg, "bounds": bounds_ll,
                                   "reference_scene": None})
        return aid, True

    def _ingest_scene(self, path: Path, digest: str, sc) -> tuple[str, str]:
        cfg = self.cfg
        sid = path.stem
        h, w = sc.shape
        bounds_ll = geo.lonlat_bounds(sc.transform, sc.epsg, h, w)
        aoi, created = self._assign_aoi(sc, bounds_ll)
        prov = [{"step": "read", "reader": "orbiteye.geotiff (pure python)", "sha256": digest,
                 "crs": geo.validate_epsg(sc.epsg), "sensor": sc.sensor, "bands": spectral.CANONICAL}]
        qa = quality_masks(sc)
        prov.append({"step": "quality_masking", "cloud_pct": round(100 * float(qa["cloud"].mean()), 2),
                     "shadow_pct": round(100 * float(qa["shadow"].mean()), 2),
                     "shadow_projection_px": list(qa["shadow_offset_px"])})
        dy = dx = 0.0
        rconf = 1.0
        ref_id = sid
        if created:
            self.store.execute("UPDATE aois SET reference_scene=? WHERE id=?", (sid, aoi))
        else:
            ref_id = self.store.one("SELECT reference_scene FROM aois WHERE id=?", (aoi,))["reference_scene"]
            ref = self.store.one("SELECT * FROM scenes WHERE id=?", (ref_id,))
            if (ref["rows"], ref["cols"]) != (h, w) or abs(ref["res"] - sc.transform[1]) > 1e-6:
                raise ValueError(f"{sid}: grid differs from AOI reference {ref_id}; resample to the AOI grid first")
            # grid offset in pixels (+ sub-pixel image-based refinement)
            off_r, off_c = geo.world_to_pixel(ref["transform"], sc.transform[0], sc.transform[3])
            ref_refl, ref_valid, ref_cloud, ref_shadow = self.aligned(ref_id)
            dy, dx, rconf = phase_correlation(ref_refl[3], sc.refl[3], ref_valid & ~ref_cloud & ~ref_shadow,
                                              qa["clear"])
            prov.append({"step": "coregistration", "reference": ref_id, "method": "edge-based phase correlation",
                         "grid_offset_px": [round(off_r, 3), round(off_c, 3)],
                         "shift_px": [round(dy, 3), round(dx, 3)], "confidence": round(rconf, 3),
                         "shift_m": round(float(np.hypot(dy, dx)) * sc.transform[1], 2)})
        refl, valid, cloud, shadow = self._align(sc, qa, dy, dx)
        prod = features.scene_products(refl, {"cloud": cloud, "shadow": shadow, "clear": valid & ~cloud & ~shadow},
                                       sc.transform[1])
        pdir = cfg.products_dir / sid
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pdir / "products.npz", cls=prod["cls"], ndvi=prod["ndvi"].astype(np.float16),
                            river=prod["river"], lake=prod["lake"], road=prod["road"], valid=valid,
                            cloud=cloud, shadow=shadow)
        quick = render.true_color(refl)
        (pdir / "quicklook.png").write_bytes(render.png(quick, 1024))
        tiles = []
        T = cfg.tile_size
        for tr, tc, r0, c0 in tile_grid((h, w), T):
            sl = (slice(r0, r0 + T), slice(c0, c0 + T))
            conc = features.tile_concepts(prod, sl, cfg.near_distance_m)
            ms = features.ms_descriptor(refl[:, sl[0], sl[1]], prod["cls"][sl])
            rgbf = features.rgb_descriptor(quick[sl])
            lon, lat = geo.pixel_to_lonlat(sc.transform, sc.epsg, r0 + T / 2, c0 + T / 2)
            bb = geo.pixel_to_lonlat(sc.transform, sc.epsg, r0 + T, c0) + geo.pixel_to_lonlat(sc.transform, sc.epsg, r0, c0 + T)
            tiles.append({"scene_id": sid, "aoi": aoi, "date": sc.date, "trow": tr, "tcol": tc, "r0": r0, "c0": c0,
                          "size": T, "lon": lon, "lat": lat, "bbox": [round(v, 6) for v in bb],
                          "concepts": conc, "cloud": conc["cloudy"], "ms": ms.tobytes(), "rgb": rgbf.tobytes()})
        prov.append({"step": "semantic_products", "classifier": "spectral-index rules v1",
                     "products": ["landcover", "river", "lake", "linear_infrastructure", "distance_to_water"]})
        prov.append({"step": "tiling_indexing", "tile_px": T, "tiles": len(tiles),
                     "descriptors": {"ms": int(len(tiles[0]["ms"]) / 4), "rgb": int(len(tiles[0]["rgb"]) / 4)}})
        self.store.insert("scenes", {
            "id": sid, "aoi": aoi, "path": str(path.resolve()), "sha256": digest, "size_bytes": path.stat().st_size,
            "date": sc.date, "sensor": sc.sensor, "epsg": sc.epsg, "crs_name": geo.validate_epsg(sc.epsg),
            "transform": list(sc.transform), "rows": h, "cols": w, "res": sc.transform[1], "bounds_lonlat": bounds_ll,
            "cloud_pct": round(100 * float(qa["cloud"].mean()), 2), "shadow_pct": round(100 * float(qa["shadow"].mean()), 2),
            "meta": sc.meta, "reg_dy": dy, "reg_dx": dx, "reg_conf": rconf, "reg_ref": ref_id, "ingested_at": now(),
            "provenance": {"software": f"ORBIT-EYE {__version__}", "python": platform.python_version(), "steps": prov},
        })
        self.store.insert_many("tiles", tiles)
        self.store.audit("system", "scene_ingested", sid, {"aoi": aoi, "sha256": digest})
        return sid, aoi

    @staticmethod
    def _align(sc, qa, dy, dx):
        refl, valid = apply_shift(sc.refl, sc.valid, dy, dx)
        if abs(dy) < 0.05 and abs(dx) < 0.05:
            return refl, valid, qa["cloud"], qa["shadow"]
        cs = apply_shift(np.stack([qa["cloud"], qa["shadow"]]).astype(np.float32), np.ones_like(valid), dy, dx)[0]
        return refl, valid, cs[0] > 0.5, cs[1] > 0.5

    # ============================================================ accessors
    def scene(self, sid: str) -> dict:
        s = self.store.one("SELECT * FROM scenes WHERE id=?", (sid,))
        if not s:
            raise KeyError(sid)
        return s

    def _load_aligned(self, sid: str):
        s = self.scene(sid)
        sc = load_scene(s["path"])
        p = self.products(sid) if (self.cfg.products_dir / sid / "products.npz").exists() else None
        if p is not None:
            refl, valid = apply_shift(sc.refl, sc.valid, s["reg_dy"], s["reg_dx"])
            return refl, p["valid"], p["cloud"], p["shadow"]
        qa = quality_masks(sc)
        return self._align(sc, qa, s["reg_dy"], s["reg_dx"])

    def aligned(self, sid: str):
        return self._aligned(sid)

    def raw_scene(self, sid: str):
        return load_scene(self.scene(sid)["path"])

    def _load_products(self, sid: str) -> dict:
        with np.load(self.cfg.products_dir / sid / "products.npz") as z:
            return {k: z[k] for k in z.files}

    def products(self, sid: str) -> dict:
        return self._products(sid)

    # ========================================================= change runs
    def reliability(self) -> dict:
        rows = self.store.q("""SELECT c.category, r.decision, COUNT(*) n FROM reviews r JOIN changes c ON c.id=r.change_id
                               GROUP BY c.category, r.decision""")
        out = {}
        for cat in change.CATEGORIES:
            conf = sum(r["n"] for r in rows if r["category"] == cat and r["decision"] == "confirmed")
            rej = sum(r["n"] for r in rows if r["category"] == cat and r["decision"] == "rejected")
            out[cat] = round((conf + 4) / (conf + rej + 4), 3)
        return out

    def run_change(self, a: str, b: str, actor: str = "analyst", auto: bool = False, force: bool = False) -> dict:
        sa, sb = self.scene(a), self.scene(b)
        if sa["aoi"] != sb["aoi"]:
            raise ValueError("Scenes belong to different AOIs (no spatial overlap)")
        if sa["date"] > sb["date"]:
            a, b, sa, sb = b, a, sb, sa
        existing = self.store.one("SELECT * FROM change_runs WHERE scene_a=? AND scene_b=?", (a, b))
        if existing and not force:
            return existing
        run_id = f"CR-{sa['aoi']}-{sa['date'].replace('-', '')}-{sb['date'].replace('-', '')}"
        t0 = time.perf_counter()
        A, okA, cA, shA = self.aligned(a)
        Bm, okB, cB, shB = self.aligned(b)
        raw_b = self.raw_scene(b)
        history = []
        for s in self.store.q("SELECT id FROM scenes WHERE aoi=? AND date<? AND id NOT IN (?,?) ORDER BY date",
                              (sa["aoi"], sb["date"], a, b)):
            p = self.products(s["id"])
            history.append((p["ndvi"].astype(np.float32), np.isin(p["cls"], CLEAR_CODES), p["cls"]))
        res = sa["res"]
        out = change.detect(A, Bm, okA, okB, {"cloud": cA, "shadow": shA}, {"cloud": cB, "shadow": shB},
                            raw_b.refl, raw_b.valid, history, sa["transform"], sa["epsg"], res, self.cfg,
                            self.reliability())
        elapsed = time.perf_counter() - t0
        rdir = self.cfg.products_dir / "runs"
        rdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rdir / f"{run_id}.npz", **out["rasters"])
        self._runs.cache_clear()
        params = {"min_change_area_px": self.cfg.min_change_area_px, "report_confidence": self.cfg.report_confidence,
                  "review_confidence": self.cfg.review_confidence, "history_scenes": len(history)}
        stats = dict(out["stats"], runtime_s=round(elapsed, 2))
        if existing:
            self.store.execute("DELETE FROM changes WHERE run_id=?", (run_id,))
        self.store.insert("change_runs", {
            "id": run_id, "aoi": sa["aoi"], "scene_a": a, "scene_b": b, "date_a": sa["date"], "date_b": sb["date"],
            "created_at": now(), "params": params, "stats": stats, "auto": int(auto),
            "provenance": {"software": f"ORBIT-EYE {__version__}", "inputs": {a: sa["sha256"], b: sb["sha256"]},
                           "steps": out["provenance"]}}, replace=True)
        rows = []
        for o in out["objects"]:
            rows.append({"id": f"{run_id}-{o['oid']:03d}", "run_id": run_id, "aoi": sa["aoi"], "category": o["category"],
                         "status": o["status"], "confidence": o["confidence"], "area_m2": o["area_m2"], "lon": o["lon"],
                         "lat": o["lat"], "bbox_px": o["bbox_px"], "bbox_lonlat": o["bbox_lonlat"],
                         "polygon": o["polygon"], "near_water_m": o["near_water_m"], "reasons": o["reasons"],
                         "metrics": dict(o["metrics"], oid=o["oid"], area_px=o["area_px"]),
                         "date_a": sa["date"], "date_b": sb["date"], "review_status": "pending", "created_at": now()})
        self.store.insert_many("changes", rows)
        self.store.audit(actor, "change_run", run_id, {"scene_a": a, "scene_b": b, "objects": stats["objects"]})
        return self.store.one("SELECT * FROM change_runs WHERE id=?", (run_id,))

    def _load_run(self, run_id: str) -> dict:
        with np.load(self.cfg.products_dir / "runs" / f"{run_id}.npz") as z:
            return {k: z[k] for k in z.files}

    def run_rasters(self, run_id: str) -> dict:
        return self._runs(run_id)

    # ====================================================== temporal look-back
    def timeline(self, change_id: str) -> dict:
        ch = self.store.one("SELECT * FROM changes WHERE id=?", (change_id,))
        if not ch:
            raise KeyError(change_id)
        r = self.run_rasters(ch["run_id"])
        mask = r["object"] == ch["metrics"]["oid"]
        after = AFTER_STATE[ch["category"]]
        entries, earliest, last_before = [], None, None
        for s in self.store.q("SELECT id, date, cloud_pct FROM scenes WHERE aoi=? ORDER BY date", (ch["aoi"],)):
            cls = self.products(s["id"])["cls"][mask]
            ok = np.isin(cls, CLEAR_CODES)
            vfrac = float(ok.mean())
            if vfrac < 0.4:
                state = "not_observable"
                frac = None
            else:
                frac = float(after(cls[ok]).mean())
                state = "after" if frac >= 0.5 else "before"
            if state == "after" and earliest is None:
                earliest = s["date"]
            if state == "before" and earliest is None:
                last_before = s["date"]
            entries.append({"scene_id": s["id"], "date": s["date"], "state": state, "valid_fraction": round(vfrac, 3),
                            "after_fraction": None if frac is None else round(frac, 3)})
        return {"change_id": change_id, "category": ch["category"], "earliest_visible": earliest,
                "last_seen_before": last_before, "timeline": entries,
                "window": f"between {last_before} and {earliest}" if earliest and last_before else None}

    # ================================================================ chips
    def chip(self, scene_id: str, bbox_px, size=224, mode="rgb", pad=16, min_side=56) -> bytes:
        refl, valid, cloud, shadow = self.aligned(scene_id)
        r0, c0, r1, c1 = bbox_px
        cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
        side = max(r1 - r0, c1 - c0) + 2 * pad
        side = max(side, min_side)
        h, w = refl.shape[1:]
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        sl = (slice(y0, y0 + int(side)), slice(x0, x0 + int(side)))
        if mode == "false":
            img = render.false_color(refl[:, sl[0], sl[1]])
        elif mode == "class":
            img = render.class_color(self.products(scene_id)["cls"][sl])
        else:
            img = render.true_color(refl[:, sl[0], sl[1]])
        return render.png(img, size), sl

    @staticmethod
    def stable_hash(obj) -> str:
        return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:10]
