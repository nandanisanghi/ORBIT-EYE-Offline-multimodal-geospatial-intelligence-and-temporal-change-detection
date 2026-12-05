"""Reproducible benchmark against the synthetic archive's exact ground truth.

Writes reports/evaluation.json and reports/EVALUATION.md covering change
detection (pixel + object), false-alarm suppression vs naive differencing,
natural-language and image retrieval, QA masking, co-registration accuracy,
latency and deployment footprint.
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import __version__, spectral, synth
from .config import Settings
from .geotiff import read_geotiff
from .pipeline import Engine
from .preprocess import load_scene, quality_masks
from .search import Searcher

S = synth


def _gt(cfg, sid, kind="landcover"):
    p = cfg.ground_truth_dir / f"{sid}_{kind}.tif"
    return read_geotiff(p).data[0] if p.exists() else None


def gt_change(a, b):
    built = (S.G_BUILT, S.G_ROAD)
    new_b = (b == S.G_BUILT) & ~np.isin(a, built)
    new_r = (b == S.G_ROAD) & ~np.isin(a, built)
    streets = new_r & ndi.binary_dilation(new_b, iterations=6)  # streets inside a new development
    cats = {
        "new_construction": new_b | streets,
        "road_expansion": new_r & ~streets,
        "water_contraction": (a == S.G_WATER) & (b != S.G_WATER),
        "water_expansion": (a != S.G_WATER) & (b == S.G_WATER),
        "vegetation_clearing": np.isin(a, (S.G_FOREST, S.G_CROP)) & (b == S.G_BARE),
        "demolition": np.isin(a, built) & ~np.isin(b, built + (S.G_WATER,)),
    }
    any_ = np.zeros(a.shape, bool)
    for m in cats.values():
        any_ |= m
    return any_, cats


def _objects(mask, min_px=12):
    lab, _ = ndi.label(ndi.binary_dilation(mask, iterations=4), structure=np.ones((3, 3)))
    lab = lab * mask
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        m = np.zeros(mask.shape, bool)
        m[sl] = lab[sl] == i
        # minimum mapping unit: >= min_px and at least 3 px (30 m) wide somewhere
        if m.sum() >= min_px and ndi.binary_erosion(m).any():
            out.append(m)
    return out


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    iou = tp / (tp + fp + fn) if tp + fp + fn else None
    return p, r, f, iou


def eval_change(eng: Engine, cfg) -> dict:
    runs_out, per_cat = [], {}
    tot = dict(tp=0, fp=0, fn=0, otp=0, ofp=0, ofn=0, naive_fp=0, fp_px=0)
    no_change = None
    for run in eng.store.q("SELECT * FROM change_runs ORDER BY id"):
        a, b = _gt(cfg, run["scene_a"]), _gt(cfg, run["scene_b"])
        if a is None or b is None:
            continue
        g, cats = gt_change(a, b)
        qa_a, qa_b = _gt(cfg, run["scene_a"], "qa"), _gt(cfg, run["scene_b"], "qa")
        unobs = ndi.binary_dilation((qa_a > 0) | (qa_b > 0), iterations=3)
        ras = eng.run_rasters(run["id"])
        det = np.isin(ras["status"], [1, 2])
        obs = ~unobs
        tp = int((det & g & obs).sum())
        fp = int((det & ~g).sum())
        fn = int((~det & g & obs).sum())
        naive_fp = int((ras["naive"] & ~g).sum())
        p, r, f, iou = _prf(tp, fp, fn)
        # objects
        changes = eng.store.q("SELECT * FROM changes WHERE run_id=? AND status!='suppressed'", (run["id"],))
        otp = ofp = 0
        for c in changes:
            m = ras["object"] == c["metrics"]["oid"]
            if g[m].mean() >= 0.3:
                otp += 1
            else:
                ofp += 1
        ofn = 0
        for cat, cm in cats.items():
            for gm in _objects(cm & obs):
                hit = bool((det & gm).sum() >= 0.2 * gm.sum())
                d = per_cat.setdefault(cat, {"gt": 0, "hit": 0})
                d["gt"] += 1
                d["hit"] += hit
                ofn += not hit
        row = {"run": run["id"], "gt_change_px": int(g.sum()), "precision": p, "recall": r, "f1": f, "iou": iou,
               "obj_tp": otp, "obj_fp": ofp, "obj_fn": ofn, "naive_fp_px": naive_fp, "fp_px": fp,
               "naive_changed_px": run["stats"]["naive_changed_px"]}
        runs_out.append(row)
        for k, v in (("tp", tp), ("fp", fp), ("fn", fn), ("otp", otp), ("ofp", ofp), ("ofn", ofn),
                     ("naive_fp", naive_fp), ("fp_px", fp)):
            tot[k] += v
        if g.sum() == 0:
            no_change = {"run": run["id"], "false_objects_reported": sum(c["status"] == "reported" for c in changes),
                         "false_objects_review": sum(c["status"] == "review" for c in changes),
                         "fp_px": fp, "naive_fp_px": naive_fp,
                         "fp_rate": round(fp / g.size, 6), "naive_fp_rate": round(naive_fp / g.size, 6)}
    for d in per_cat.values():
        d["recall"] = d["hit"] / d["gt"] if d["gt"] else None
    p, r, f, iou = _prf(tot["tp"], tot["fp"], tot["fn"])
    op, orr, of, _ = _prf(tot["otp"], tot["ofp"], tot["ofn"])
    cd = {"runs": runs_out, "pixel_level": {"precision": p, "recall": r, "f1": f, "iou": iou},
          "object_level": {"precision": op, "recall": orr, "f1": of, "tp": tot["otp"], "fp": tot["ofp"], "fn": tot["ofn"]},
          "per_category": per_cat}
    fa = {"naive_false_positive_px": tot["naive_fp"], "orbiteye_false_positive_px": tot["fp_px"],
          "false_alarm_reduction": 1 - tot["fp_px"] / max(tot["naive_fp"], 1), "no_change_pair": no_change}
    return cd, fa


# ------------------------------------------------------------------ retrieval
def _gt_tile_stats(cfg, eng):
    """Per tile ground-truth fractions + per-location change flags."""
    T = cfg.tile_size
    out = {}
    scenes = eng.store.q("SELECT id, aoi, date FROM scenes ORDER BY aoi, date")
    prev = {}
    for s in scenes:
        lc = _gt(cfg, s["id"])
        if lc is None:
            continue
        water = lc == S.G_WATER
        river, lake = spectral.water_bodies(water, 10.0)
        d_river = ndi.distance_transform_edt(~river) * 10 if river.any() else np.full(lc.shape, 1e6)
        d_lake = ndi.distance_transform_edt(~lake) * 10 if lake.any() else np.full(lc.shape, 1e6)
        before = prev.get(s["aoi"])
        cats = gt_change(before, lc)[1] if before is not None else None
        for tr in range(lc.shape[0] // T):
            for tc in range(lc.shape[1] // T):
                sl = (slice(tr * T, tr * T + T), slice(tc * T, tc * T + T))
                t = lc[sl]
                fr = {k: float((t == v).mean()) for k, v in (("water", S.G_WATER), ("forest", S.G_FOREST), ("crop", S.G_CROP),
                                                             ("bare", S.G_BARE), ("built", S.G_BUILT), ("road", S.G_ROAD))}
                fr["near_river"] = float(np.percentile(d_river[sl], 25)) <= 400
                fr["near_lake"] = float(np.percentile(d_lake[sl], 25)) <= 400
                for k in ("new_construction", "road_expansion", "water_contraction", "water_expansion", "vegetation_clearing"):
                    fr[k] = int(cats[k][sl].sum()) if cats is not None else 0
                out[(s["id"], tr, tc)] = fr
        prev[s["aoi"]] = lc
    return out


TEXT_QUERIES = [
    ("Find water bodies", lambda f: f["water"] >= 0.2, False),
    ("Show forest", lambda f: f["forest"] >= 0.5, False),
    ("Urban areas next to the river", lambda f: f["built"] + f["road"] >= 0.1 and f["near_river"], False),
    ("Settlements and buildings", lambda f: f["built"] >= 0.08, False),
    ("Roads and highways", lambda f: f["road"] >= 0.03, False),
    ("Lakes and reservoirs", lambda f: f["water"] >= 0.15 and f["near_lake"], False),
    ("Find newly constructed buildings near rivers", lambda f: f["new_construction"] >= 12 and f["near_river"], True),
    ("Show locations where roads have expanded", lambda f: f["road_expansion"] >= 12, True),
    ("Identify where water bodies have contracted", lambda f: f["water_contraction"] >= 12, True),
    ("Where has flooding occurred?", lambda f: f["water_expansion"] >= 12, True),
    ("Where was forest cleared?", lambda f: f["vegetation_clearing"] >= 12, True),
]


def eval_retrieval(eng, srch: Searcher, cfg) -> dict:
    gt = _gt_tile_stats(cfg, eng)
    qs, lat = [], []
    for text, rel_fn, is_change in TEXT_QUERIES:
        t0 = time.perf_counter()
        res = srch.text(text, k=50)["results"]
        lat.append(1000 * (time.perf_counter() - t0))
        if is_change:
            units = {(sid, tr, tc) for (sid, tr, tc), f in gt.items() if rel_fn(f)}
            keyf = lambda r: (r["tile"]["scene_id"], r["tile"]["trow"], r["tile"]["tcol"])  # noqa: E731
        else:
            units = {(sid.split("_")[2], tr, tc) for (sid, tr, tc), f in gt.items() if rel_fn(f)}
            keyf = lambda r: (r["tile"]["aoi"], r["tile"]["trow"], r["tile"]["tcol"])  # noqa: E731
        # change queries: one result covers a change object -> count all its tiles as found
        n_rel = len(units)
        hits, seen, precs = [], set(), []
        for i, r in enumerate(res, start=1):
            key = keyf(r)
            ok = False
            if is_change:
                f = gt.get(key)
                ok = bool(f and rel_fn(f))
                if r["changes"] and not ok:  # the change object may span neighbouring tiles
                    c = r["changes"][0]
                    T = cfg.tile_size
                    r0, c0, r1, c1 = c["bbox_px"]
                    for tr in range(r0 // T, (r1 - 1) // T + 1):
                        for tc in range(c0 // T, (c1 - 1) // T + 1):
                            f2 = gt.get((key[0], tr, tc))
                            if f2 and rel_fn(f2):
                                ok, key = True, (key[0], tr, tc)
            else:
                f = gt.get((r["tile"]["scene_id"], r["tile"]["trow"], r["tile"]["tcol"]))
                ok = bool(f and rel_fn(f))
            new = ok and key not in seen
            if new:
                seen.add(key)
                precs.append(len(seen) / i)
            hits.append(ok)
        denom = min(n_rel, len(res)) if is_change else n_rel
        ap = float(sum(precs) / denom) if denom else 0.0
        qs.append({"query": text, "type": "change" if is_change else "cover", "relevant": n_rel, "returned": len(res),
                   "p_at_5": float(np.mean(hits[:5])) if hits else 0.0, "p_at_10": float(np.mean(hits[:10])) if hits else 0.0,
                   "r_at_10": len({k for k in list(seen)[:10]}) / min(10, n_rel) if n_rel else None, "ap": min(ap, 1.0)})
    mean = {"map": float(np.mean([q["ap"] for q in qs])), "p_at_5": float(np.mean([q["p_at_5"] for q in qs])),
            "p_at_10": float(np.mean([q["p_at_10"] for q in qs]))}
    # image-to-image
    keys = list(srch.tiles)
    rng = np.random.default_rng(0)
    vec = {}
    for tid in keys:
        t = srch.tiles[tid]
        f = gt.get((t["scene_id"], t["trow"], t["tcol"]))
        if f:
            vec[tid] = np.array([f["water"], f["forest"], f["crop"], f["bare"], f["built"] + f["road"]])
    sample = rng.choice([k for k in keys if k in vec], size=min(80, len(vec)), replace=False)
    ps, rs = [], []
    for q in sample:
        qv = vec[int(q)]
        res = srch.similar(tile_id=int(q), k=10)["results"]
        def rel(tid):
            v = vec.get(tid)
            return v is not None and float(v @ qv / (np.linalg.norm(v) * np.linalg.norm(qv) + 1e-9)) >= 0.95
        n_rel = len({(srch.tiles[t]["aoi"], srch.tiles[t]["trow"], srch.tiles[t]["tcol"]) for t in vec
                     if rel(t) and (srch.tiles[t]["trow"], srch.tiles[t]["tcol"], srch.tiles[t]["aoi"]) !=
                     (srch.tiles[int(q)]["trow"], srch.tiles[int(q)]["tcol"], srch.tiles[int(q)]["aoi"])})
        h = [rel(r["tile"]["id"]) for r in res]
        ps.append(np.mean(h) if h else 0)
        if n_rel:
            rs.append(sum(h) / min(10, n_rel))
    image = {"queries": int(len(sample)), "precision_at_10": float(np.mean(ps)), "recall_at_10": float(np.mean(rs))}
    return {"text": {"queries": qs, "mean": mean}, "image": image}, lat


def eval_qa_and_registration(eng, cfg) -> tuple[dict, dict]:
    man = {m["scene"]: m for m in json.loads((cfg.ground_truth_dir / "manifest.json").read_text())}
    tot = {"cloud": [0, 0, 0], "shadow": [0, 0, 0]}
    errs = []
    for s in eng.store.q("SELECT * FROM scenes"):
        qa = _gt(cfg, s["id"], "qa")
        if qa is None:
            continue
        sc = load_scene(s["path"])
        m = quality_masks(sc)
        for k, code in (("cloud", 1), ("shadow", 2)):
            g, p = qa == code, m[k]
            tot[k][0] += int((g & p).sum())
            tot[k][1] += int((~g & p).sum())
            tot[k][2] += int((g & ~p).sum())
        inj = man.get(s["id"], {}).get("injected_shift_px")
        if inj and s["reg_ref"] != s["id"]:
            errs.append(float(np.hypot(s["reg_dy"] + inj[0], s["reg_dx"] + inj[1])))
    qa_out = {k: {"precision": v[0] / max(v[0] + v[1], 1), "recall": v[0] / max(v[0] + v[2], 1)} for k, v in tot.items()}
    reg = {"scenes": len(errs), "mean_abs_error_px": float(np.mean(errs)) if errs else 0.0,
           "max_error_px": float(np.max(errs)) if errs else 0.0, "mean_abs_error_m": float(np.mean(errs)) * 10 if errs else 0.0}
    return qa_out, reg


def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def run(cfg: Settings):
    eng = Engine(cfg)
    if not eng.store.q("SELECT id FROM scenes LIMIT 1"):
        raise SystemExit("Archive is empty: run `python run.py setup` first")
    print("Evaluating change detection...")
    cd, fa = eval_change(eng, cfg)
    print("Evaluating retrieval...")
    srch = Searcher(eng)
    ret, lat = eval_retrieval(eng, srch, cfg)
    for _ in range(3):
        for q, _f, _c in TEXT_QUERIES:
            t0 = time.perf_counter()
            srch.text(q, k=24)
            lat.append(1000 * (time.perf_counter() - t0))
    sim_lat = []
    for tid in list(srch.tiles)[::37]:
        t0 = time.perf_counter()
        srch.similar(tile_id=tid, k=24)
        sim_lat.append(1000 * (time.perf_counter() - t0))
    print("Evaluating QA masks and registration...")
    qa, reg = eval_qa_and_registration(eng, cfg)
    print("Timing processing stages...")
    sid = eng.store.one("SELECT id, path FROM scenes ORDER BY date DESC LIMIT 1")
    t0 = time.perf_counter()
    sc = load_scene(sid["path"])
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    quality_masks(sc)
    t_qa = time.perf_counter() - t0
    runs = eng.store.q("SELECT stats FROM change_runs")
    scenes = eng.store.q("SELECT rows, cols, res FROM scenes")
    perf = {
        "hardware": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
                     "gpu_used": False},
        "software": {"orbiteye": __version__, "python": platform.python_version(), "numpy": np.__version__},
        "archive": {"scenes": len(scenes), "tiles": len(srch.tiles),
                    "indexed_area_km2": round(sum(s["rows"] * s["cols"] * s["res"] ** 2 for s in scenes) / 1e6, 1),
                    "change_runs": len(runs)},
        "scene_read_s": round(t_load, 3), "qa_masking_s": round(t_qa, 3),
        "change_run_s": {"mean": round(float(np.mean([r["stats"]["runtime_s"] for r in runs])), 2)},
        "text_query_ms": {"p50": round(float(np.percentile(lat, 50)), 1), "p95": round(float(np.percentile(lat, 95)), 1)},
        "similarity_query_ms": {"p50": round(float(np.percentile(sim_lat, 50)), 1), "p95": round(float(np.percentile(sim_lat, 95)), 1)},
        "storage_mb": {"original_imagery": round(_dir_size(cfg.incoming_dir) / 1e6, 1),
                       "derived_products": round(_dir_size(cfg.products_dir) / 1e6, 1),
                       "database_and_index": round(cfg.db_path.stat().st_size / 1e6, 1)},
        "vector_backend": srch.ms.backend,
    }
    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": __version__,
              "dataset": "ORBIT-EYE synthetic Sentinel-2 L2A archive (2 AOIs, 8 scenes, exact ground truth)",
              "change_detection": cd, "false_alarm_suppression": fa, "retrieval": ret, "qa_masks": qa,
              "registration": reg, "performance": perf}
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "evaluation.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    (cfg.reports_dir / "EVALUATION.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report).encode("ascii", "replace").decode())
    return report


def markdown(r: dict) -> str:
    pct = lambda v: "–" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    cd, fa, rt = r["change_detection"], r["false_alarm_suppression"], r["retrieval"]
    L = [f"# ORBIT-EYE evaluation report", "", f"Generated {r['generated_at']} · ORBIT-EYE {r['version']}", "",
         f"Dataset: {r['dataset']}. Every number below is regenerated by `python run.py evaluate`.", "",
         "## Headline", "",
         "| Metric | Value |", "|---|---|",
         f"| Change detection F1 (object level) | {pct(cd['object_level']['f1'])} |",
         f"| Change detection precision / recall (object level) | {pct(cd['object_level']['precision'])} / {pct(cd['object_level']['recall'])} |",
         f"| Change detection IoU (pixel level, observable pixels) | {pct(cd['pixel_level']['iou'])} |",
         f"| False-alarm pixels removed vs naive differencing | {pct(fa['false_alarm_reduction'])} ({fa['naive_false_positive_px']:,} → {fa['orbiteye_false_positive_px']:,} px) |"]
    if fa["no_change_pair"]:
        nc = fa["no_change_pair"]
        L.append(f"| No-change pair ({nc['run']}): reported / review objects | {nc['false_objects_reported']} / {nc['false_objects_review']} (FP rate {nc['fp_rate']:.4%} vs naive {nc['naive_fp_rate']:.2%}) |")
    L += [f"| Text retrieval mAP / P@5 | {rt['text']['mean']['map']:.3f} / {pct(rt['text']['mean']['p_at_5'])} |",
          f"| Image similarity P@10 / R@10 | {pct(rt['image']['precision_at_10'])} / {pct(rt['image']['recall_at_10'])} |",
          f"| Cloud mask precision / recall | {pct(r['qa_masks']['cloud']['precision'])} / {pct(r['qa_masks']['cloud']['recall'])} |",
          f"| Shadow mask precision / recall | {pct(r['qa_masks']['shadow']['precision'])} / {pct(r['qa_masks']['shadow']['recall'])} |",
          f"| Co-registration error (mean / max) | {r['registration']['mean_abs_error_px']:.2f} / {r['registration']['max_error_px']:.2f} px |",
          f"| Text query latency p50 / p95 | {r['performance']['text_query_ms']['p50']} / {r['performance']['text_query_ms']['p95']} ms |",
          "", "## Change detection by run", "",
          "| Run | P | R | F1 | IoU | Objects TP/FP/FN | Naive FP px | ORBIT-EYE FP px |", "|---|---|---|---|---|---|---|---|"]
    for x in cd["runs"]:
        L.append(f"| {x['run']} | {pct(x['precision'])} | {pct(x['recall'])} | {pct(x['f1'])} | {pct(x['iou'])} | "
                 f"{x['obj_tp']}/{x['obj_fp']}/{x['obj_fn']} | {x['naive_fp_px']:,} | {x['fp_px']:,} |")
    L += ["", "## Per-category object recall", "", "| Category | GT objects | Detected | Recall |", "|---|---|---|---|"]
    for k, v in cd["per_category"].items():
        L.append(f"| {k} | {v['gt']} | {v['hit']} | {pct(v['recall'])} |")
    L += ["", "## Natural-language retrieval", "", "| Query | Type | #Relevant | P@5 | P@10 | AP |", "|---|---|---|---|---|---|"]
    for q in rt["text"]["queries"]:
        L.append(f"| {q['query']} | {q['type']} | {q['relevant']} | {pct(q['p_at_5'])} | {pct(q['p_at_10'])} | {q['ap']:.3f} |")
    L += ["", "## Deployment footprint", "", "```json", json.dumps(r["performance"], indent=2), "```", "",
          "## Notes on methodology", "",
          "* Ground truth is the exact land cover used to synthesise each scene; crop phenology, haze, illumination,"
          " clouds, shadows and sub-pixel misregistration are injected as nuisance variation that must not be reported.",
          "* Pixel metrics exclude pixels under ground-truth cloud/shadow (unobservable). A detected object is a true"
          " positive when >= 30% of its pixels are real change; a ground-truth object is found when >= 20% is detected.",
          "* Ground-truth objects follow a minimum mapping unit of 12 px (1,200 m2) and must be at least 3 px (30 m)"
          " wide somewhere; 1-2 px features such as 20 m access lanes are below what 10 m imagery can resolve reliably.",
          "* 'Naive differencing' thresholds the raw multi-band difference at the same threshold, without masking,"
          " registration, normalisation or semantic checks.",
          "* Synthetic results demonstrate the pipeline and its failure handling; real-sensor accuracy must be measured"
          " on labelled data such as LEVIR-CD, OSCD or WHU-CD (see README)."]
    return "\n".join(L) + "\n"
