"""LEVIR-CD benchmark (building change detection, 0.5 m RGB, 256x256 crops).

Two ORBIT-EYE configurations are evaluated on the official test split:

1. **ORBIT-EYE RGB zero-shot**: the platform's unsupervised change pipeline in RGB
   mode (no NIR/SWIR available): relative radiometric normalisation, sub-pixel
   registration check, misregistration-tolerant change-vector magnitude,
   illumination-only (shadow) test, vegetation/seasonal test, morphology and a
   minimum mapping unit. Its 2 free parameters are calibrated on *train* crops only.
2. **ORBIT-EYE trained baseline**: a gradient-boosted pixel classifier
   (scikit-learn, CPU, no deep learning) on bi-temporal spectral/texture features,
   trained on the LEVIR train split, followed by the same spatial-consistency
   post-processing. This stands in for the learned plug-in at stage 5.

Metrics follow the LEVIR-CD convention: precision, recall, F1 and IoU of the change
class, plus overall accuracy, accumulated over all test pixels.
"""
from __future__ import annotations

import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .preprocess import phase_correlation
from .spectral import otsu

# Published results on the same 256x256 LEVIR-CD protocol (not re-run here).
# FC-Siam-diff and ChangeFormer: Bandara & Patel, arXiv:2201.01293, Table 1.
# BIT (ResNet-18): as tabulated in "A Change Detection Reality Check", arXiv:2402.06994 (IoU derived from F1).
PUBLISHED = [
    ("FC-Siam-diff (2018)", 0.8953, 0.8331, 0.8631, 0.7592),
    ("BIT (2021)", 0.8924, 0.8937, 0.8931, 0.8068),
    ("ChangeFormer (2022)", 0.9205, 0.8880, 0.9040, 0.8248),
]


# ------------------------------------------------------------------ data
def iter_pairs(parquet: Path, batch: int = 64, limit: int | None = None, stride: int = 1):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(parquet))
    k = 0
    for rb in pf.iter_batches(batch_size=batch):
        cols = rb.to_pydict()
        for a, b, lab in zip(cols["imageA"], cols["imageB"], cols["label"]):
            k += 1
            if (k - 1) % stride:
                continue
            A = np.asarray(Image.open(io.BytesIO(a["bytes"])).convert("RGB"))
            B = np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB"))
            L = np.asarray(Image.open(io.BytesIO(lab["bytes"])).convert("L")) > 127
            yield a["path"], A, B, L
            if limit and (k // stride) >= limit:
                return


# -------------------------------------------------------------- features
def _norm_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Relative radiometric normalisation of b to a (per channel, robust moments on
    the 50% least-changed pixels = pseudo-invariant features)."""
    d0 = np.abs(a - b).sum(-1)
    pif = d0 <= np.median(d0)
    out = np.empty_like(b)
    for c in range(3):
        x, y = b[..., c][pif], a[..., c][pif]
        sx, sy = x.std() + 1e-4, y.std() + 1e-4
        g = float(np.clip(sy / sx, 0.5, 2.0))
        out[..., c] = (b[..., c] - x.mean()) * g + y.mean()
    return np.clip(out, 0, 1.2)


def _nbr_min(a, b, r=1):
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = np.sqrt(((a - np.roll(np.roll(b, dy, 0), dx, 1)) ** 2).sum(-1))
            best = d if best is None else np.minimum(best, d)
    return best


def _appearance(img: np.ndarray) -> list[np.ndarray]:
    """Multi-scale roof/structure cues: colour context, texture, straight-edge coherence,
    adjacent shadow and brightness relative to the scene."""
    g = img.mean(-1)
    gy, gx = ndi.sobel(g, 0), ndi.sobel(g, 1)
    mag = np.hypot(gx, gy)
    sat = img.max(-1) - img.min(-1)
    exg = 2 * img[..., 1] - img[..., 0] - img[..., 2]
    dark = (g < np.percentile(g, 15)).astype(np.float32)
    edge = (mag > np.percentile(mag, 80)).astype(np.float32)
    rel = g - np.median(g)
    out = [rel, sat, exg, img[..., 0] - img[..., 2]]
    for s in (3, 9, 21):
        m = ndi.uniform_filter(g, s)
        out += [ndi.uniform_filter(rel, s), np.sqrt(np.maximum(ndi.uniform_filter(g * g, s) - m * m, 0)),
                ndi.uniform_filter(sat, s), ndi.uniform_filter(exg, s), ndi.uniform_filter(edge, s)]
        jxx, jyy, jxy = (ndi.uniform_filter(v, s) for v in (gx * gx, gy * gy, gx * gy))
        out.append(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6))  # edge coherence
    for s in (9, 21):
        out.append(ndi.uniform_filter(dark, s))  # cast shadows next to raised structures
    return out


def pixel_features(A8: np.ndarray, B8: np.ndarray) -> tuple[np.ndarray, dict]:
    A = A8.astype(np.float32) / 255
    B = B8.astype(np.float32) / 255
    dy, dx, _ = phase_correlation(A.mean(-1), B.mean(-1))
    if 0.3 < np.hypot(dy, dx) < 4:
        B = np.stack([ndi.shift(B[..., c], (dy, dx), order=1, mode="nearest") for c in range(3)], -1)
    Bn = _norm_to(A, B)
    d = Bn - A
    cva = np.sqrt((d ** 2).sum(-1))
    cva_min = _nbr_min(A, Bn)
    na, nb = np.linalg.norm(A, axis=-1), np.linalg.norm(Bn, axis=-1)
    sam = np.arccos(np.clip((A * Bn).sum(-1) / np.maximum(na * nb, 1e-6), -1, 1))
    ratio = nb / np.maximum(na, 1e-4)
    ga, gb = A.mean(-1), Bn.mean(-1)
    grad_a = ndi.gaussian_gradient_magnitude(ga, 1.0)
    grad_b = ndi.gaussian_gradient_magnitude(gb, 1.0)
    exg_a = 2 * A[..., 1] - A[..., 0] - A[..., 2]
    exg_b = 2 * Bn[..., 1] - Bn[..., 0] - Bn[..., 2]
    sat_a = A.max(-1) - A.min(-1)
    sat_b = Bn.max(-1) - Bn.min(-1)
    f = [A[..., 0], A[..., 1], A[..., 2], Bn[..., 0], Bn[..., 1], Bn[..., 2], d[..., 0], d[..., 1], d[..., 2],
         cva, cva_min, sam, ratio, grad_a, grad_b, grad_b - grad_a, exg_a, exg_b, exg_b - exg_a, sat_a, sat_b]
    for s in (5, 11, 25):
        f += [ndi.uniform_filter(cva_min, s), ndi.uniform_filter(np.abs(grad_b - grad_a), s),
              ndi.uniform_filter(gb, s) - ndi.uniform_filter(ga, s), ndi.uniform_filter(exg_b - exg_a, s)]
    for g in (ga, gb):
        m = ndi.uniform_filter(g, 7)
        f.append(np.sqrt(np.maximum(ndi.uniform_filter(g * g, 7) - m * m, 0)))
    # Per-date *appearance* (what a building looks like): LEVIR-CD labels only building
    # change, while lawns, roads and trees around new houses change too, so the model must
    # learn building-likeness in each date, not just "how much did the pixel change".
    app_a, app_b = _appearance(A), _appearance(Bn)
    f += app_a + app_b + [y - x for x, y in zip(app_a, app_b)]
    F = np.stack(f, -1).astype(np.float32)
    aux = {"cva_min": cva_min, "sam": sam, "ratio": ratio, "exg_b": exg_b, "exg_a": exg_a}
    return F, aux


# ------------------------------------------------------- post-processing
def spatial_consistency(mask: np.ndarray, min_area: int) -> np.ndarray:
    m = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    m = ndi.binary_closing(m, structure=np.ones((3, 3)))
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_area
    return keep[lab]


def zero_shot(aux: dict, floor: float, min_area: int) -> np.ndarray:
    v = aux["cva_min"]
    thr = max(otsu(v), floor)
    cand = v > thr
    illum_only = (aux["sam"] < 0.04) & ((aux["ratio"] < 0.6) | (aux["ratio"] > 1.67))     # shadows / lighting
    seasonal = aux["exg_b"] - np.median(aux["exg_b"]) > 0.08                               # greener than the scene
    return spatial_consistency(cand & ~illum_only & ~seasonal, min_area)


# --------------------------------------------------------------- metrics
class Confusion:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def add(self, pred, gt):
        self.tp += int((pred & gt).sum())
        self.fp += int((pred & ~gt).sum())
        self.fn += int((~pred & gt).sum())
        self.tn += int((~pred & ~gt).sum())

    def metrics(self) -> dict:
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        iou = self.tp / max(self.tp + self.fp + self.fn, 1)
        oa = (self.tp + self.tn) / max(self.tp + self.tn + self.fp + self.fn, 1)
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "iou": round(iou, 4),
                "oa": round(oa, 4), "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn}


def _objects_recall(pred, gt, min_px=20):
    lab, n = ndi.label(gt)
    hit = tot = 0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        m = lab[sl] == i
        if m.sum() < min_px:
            continue
        tot += 1
        hit += pred[sl][m].mean() >= 0.5
    return hit, tot


# ------------------------------------------------------------------ main
def run(data_dir: Path, out_dir: Path, train_crops: int = 900, px_per_crop: int = 1200, log=print,
        test_limit: int | None = None) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier

    test_pq, train_pq = data_dir / "test.parquet", data_dir / "train.parquet"
    rng = np.random.default_rng(0)
    t_start = time.perf_counter()

    import pickle
    cache = out_dir / f"levircd_model_{train_crops}.pkl"
    if cache.exists():
        st = pickle.loads(cache.read_bytes())
        clf, floor, min_area, th, ma_t = st["clf"], st["floor"], st["min_area"], st["th"], st["ma_t"]
        n_feat, n_train, prior_train, t_fit = st["n_feat"], st["n_train"], st["prior"], st["t_fit"]
        log(f"Loaded cached model {cache.name} (floor={floor} min_area={min_area} threshold={th} min_area={ma_t})")
    else:
        # ---- 1. calibrate zero-shot parameters on train crops only
        log("Calibrating zero-shot parameters on 300 train crops...")
        calib = [(fname, pixel_features(A, B)[1], L) for fname, A, B, L in iter_pairs(train_pq, limit=300, stride=23)]
        grid = {}
        for floor in (0.08, 0.10, 0.12, 0.15, 0.18, 0.22):
            for ma in (30, 60, 120, 200):
                cm = Confusion()
                for _, aux, L in calib:
                    cm.add(zero_shot(aux, floor, ma), L)
                grid[(floor, ma)] = cm.metrics()["f1"]
        floor, min_area = max(grid, key=grid.get)
        log(f"  chosen floor={floor} min_area={min_area} (train F1 {grid[(floor, min_area)]:.3f})")

        # ---- 2. train pixel classifier on train split (stratified pixel sampling)
        log(f"Building training set from {train_crops} train crops...")
        X, y = [], []
        stride = max(1, 7120 // train_crops)
        for _, A, B, L in iter_pairs(train_pq, limit=train_crops, stride=stride):
            F, _ = pixel_features(A, B)
            Ff, Lf = F.reshape(-1, F.shape[-1]), L.ravel()
            pos, neg = np.flatnonzero(Lf), np.flatnonzero(~Lf)
            n_pos = min(len(pos), px_per_crop // 2)
            idx = np.concatenate([rng.choice(pos, n_pos, replace=False) if n_pos else np.zeros(0, int),
                                  rng.choice(neg, min(len(neg), px_per_crop - n_pos), replace=False)])
            X.append(Ff[idx])
            y.append(Lf[idx])
        X, y = np.concatenate(X), np.concatenate(y)
        log(f"  {len(y):,} training pixels ({y.mean():.1%} change); fitting gradient boosting...")
        t0 = time.perf_counter()
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=63,
                                             l2_regularization=1.0, random_state=0)
        clf.fit(X, y)
        t_fit = time.perf_counter() - t0
        prior_train = float(y.mean())

        # choose decision threshold + min area on held-out train crops (never test)
        log("Choosing decision threshold on held-out train crops...")
        held = []
        for _, A, B, L in iter_pairs(train_pq, limit=120, stride=59):
            F, _ = pixel_features(A, B)
            held.append((clf.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(L.shape), L))
        best = (0.5, 30, -1)
        for th in (0.3, 0.4, 0.5, 0.6, 0.7):
            for ma in (0, 20, 40, 80):
                cm = Confusion()
                for prob, L in held:
                    pm = prob > th
                    cm.add(spatial_consistency(pm, ma) if ma else pm, L)
                f1 = cm.metrics()["f1"]
                if f1 > best[2]:
                    best = (th, ma, f1)
        th, ma_t, _ = best
        log(f"  threshold={th} min_area={ma_t}")
        n_feat, n_train = int(X.shape[1]), int(len(y))
        out_dir.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps({"clf": clf, "floor": floor, "min_area": min_area, "th": th, "ma_t": ma_t,
                                        "n_feat": n_feat, "n_train": n_train, "prior": prior_train, "t_fit": t_fit}))
        del X, y

    # ---- 3. evaluate on the official test split
    log("Evaluating on the LEVIR-CD test split (2,048 crops)...")
    cm_zero, cm_raw, cm_post = Confusion(), Confusion(), Confusion()
    obj = {"zero": [0, 0], "post": [0, 0]}
    nochange = {"crops": 0, "zero_fp_px": 0, "post_fp_px": 0, "zero_crops_with_fp": 0, "post_crops_with_fp": 0}
    t0 = time.perf_counter()
    n = 0
    examples = []
    for fname, A, B, L in iter_pairs(test_pq, limit=test_limit):
        F, aux = pixel_features(A, B)
        pz = zero_shot(aux, floor, min_area)
        prob = clf.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(L.shape)
        praw = prob > th
        ppost = spatial_consistency(praw, ma_t) if ma_t else praw
        cm_zero.add(pz, L)
        cm_raw.add(praw, L)
        cm_post.add(ppost, L)
        for k, p in (("zero", pz), ("post", ppost)):
            h, t = _objects_recall(p, L)
            obj[k][0] += h
            obj[k][1] += t
        if not L.any():
            nochange["crops"] += 1
            nochange["zero_fp_px"] += int(pz.sum())
            nochange["post_fp_px"] += int(ppost.sum())
            nochange["zero_crops_with_fp"] += int(pz.sum() >= 50)
            nochange["post_crops_with_fp"] += int(ppost.sum() >= 50)
        if L.sum() > 3000 and len(examples) < 6 and n % 7 == 0:
            examples.append((fname, A, B, L, pz, ppost))
        n += 1
        if n % 256 == 0:
            log(f"  {n}/2048  F1 zero-shot {cm_zero.metrics()['f1']:.3f} | trained {cm_post.metrics()['f1']:.3f}")
    t_eval = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_examples(examples, out_dir / "levircd_examples.png")
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "LEVIR-CD, official test split, 256x256 crops (2,048 pairs, 0.5 m RGB). "
                   "Source mirror: huggingface.co/datasets/ericyu/LEVIRCD_Cropped256 (imagery stored as JPEG).",
        "test_crops": n,
        "change_pixel_fraction": round((cm_post.tp + cm_post.fn) / (n * 65536), 4),
        "zero_shot": {"params": {"otsu_floor": floor, "min_area_px": min_area, "calibrated_on": "300 train crops"},
                      "pixel": cm_zero.metrics(),
                      "building_object_recall": round(obj["zero"][0] / max(obj["zero"][1], 1), 4)},
        "trained": {"model": "HistGradientBoostingClassifier (scikit-learn, CPU)",
                    "features": n_feat, "train_crops": train_crops, "train_pixels": n_train,
                    "train_change_fraction": round(prior_train, 3), "fit_seconds": round(t_fit, 1),
                    "decision_threshold": th, "min_area_px": ma_t,
                    "pixel_raw": cm_raw.metrics(), "pixel": cm_post.metrics(),
                    "building_object_recall": round(obj["post"][0] / max(obj["post"][1], 1), 4)},
        "no_change_crops": nochange,
        "runtime": {"eval_seconds": round(t_eval, 1), "ms_per_crop": round(1000 * t_eval / max(n, 1), 1),
                    "total_seconds": round(time.perf_counter() - t_start, 1)},
        "published_reference": [{"method": m, "precision": p, "recall": r, "f1": f, "iou": i} for m, p, r, f, i in PUBLISHED],
    }
    (out_dir / "levircd.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "LEVIRCD.md").write_text(markdown(report), encoding="utf-8")
    return report


def _save_examples(ex, path: Path):
    if not ex:
        return
    rows = []
    for _, A, B, L, pz, pp in ex:
        def m2(m):
            return np.repeat((m * 255).astype(np.uint8)[..., None], 3, -1)
        rows.append(np.concatenate([A, B, m2(L), m2(pz), m2(pp)], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def markdown(r: dict) -> str:
    pct = lambda v: f"{100 * v:.2f}"  # noqa: E731
    z, t = r["zero_shot"]["pixel"], r["trained"]["pixel"]
    tr = r["trained"]["pixel_raw"]
    L = ["# LEVIR-CD benchmark: ORBIT-EYE", "", f"Generated {r['generated_at']}. Reproduce with `python run.py levir`.", "",
         r["dataset"], "",
         "| Method | Precision | Recall | F1 | IoU | OA |", "|---|---|---|---|---|---|",
         f"| ORBIT-EYE RGB zero-shot (unsupervised, 2 params calibrated on train) | {pct(z['precision'])} | {pct(z['recall'])} | **{pct(z['f1'])}** | {pct(z['iou'])} | {pct(z['oa'])} |",
         f"| ORBIT-EYE trained baseline, raw pixels (GBDT, CPU) | {pct(tr['precision'])} | {pct(tr['recall'])} | {pct(tr['f1'])} | {pct(tr['iou'])} | {pct(tr['oa'])} |",
         f"| ORBIT-EYE trained baseline + spatial consistency | {pct(t['precision'])} | {pct(t['recall'])} | **{pct(t['f1'])}** | {pct(t['iou'])} | {pct(t['oa'])} |"]
    for p in r["published_reference"]:
        L.append(f"| *{p['method']} (published, deep CNN/Transformer, GPU)* | {pct(p['precision'])} | {pct(p['recall'])} | {pct(p['f1'])} | {pct(p['iou'])} | – |")
    nc = r["no_change_crops"]
    L += ["", f"Building-object recall (objects with >= 50% of pixels detected): zero-shot {pct(r['zero_shot']['building_object_recall'])}%, "
              f"trained {pct(r['trained']['building_object_recall'])}%.", "",
          f"No-change crops ({nc['crops']} of {r['test_crops']}): crops with a false detection of >= 50 px: zero-shot {nc['zero_crops_with_fp']}, "
          f"trained {nc['post_crops_with_fp']}.", "",
          f"Trained baseline: {r['trained']['train_pixels']:,} sampled pixels from {r['trained']['train_crops']} train crops, "
          f"{r['trained']['features']} features, fit in {r['trained']['fit_seconds']} s on CPU; threshold {r['trained']['decision_threshold']} "
          f"and min area {r['trained']['min_area_px']} px chosen on held-out *train* crops. Test labels were never used for tuning.", "",
          f"Runtime: {r['runtime']['ms_per_crop']} ms per 256x256 crop (both methods, CPU).", "",
          "Published rows (same cropped protocol, not re-run here): FC-Siam-diff and ChangeFormer from arXiv:2201.01293; BIT from arXiv:2402.06994.",
          ""]
    return "\n".join(L)
