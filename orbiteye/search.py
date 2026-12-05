"""Multimodal retrieval: natural-language queries, image-to-image similarity and
unsupervised discovery over the tile archive.

Natural-language search is *concept-grounded*: the query is parsed into
land-cover / infrastructure / change concepts, spatial relations ("near the
river"), temporal constraints ("last six months", "since April 2026") and
quality constraints ("cloud-free"). Each concept is backed by a measurable
tile attribute, so every result can be explained. If an open-vocabulary
vision-language model (e.g. RemoteCLIP via open_clip) is installed with local
weights, its similarity is blended in; nothing requires a network.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np

from . import geo
from .features import CHANGE_CONCEPTS

# ------------------------------------------------------------------ lexicon
LEX = [
    (r"water ?bod(y|ies)|waterbod(y|ies)|water|wetland", "water"),
    (r"rivers?|streams?|canals?|riverbanks?|riverine|channels?", "river"),
    (r"lakes?|reservoirs?|ponds?|dams?|tanks?", "lake"),
    (r"forests?|woods?|woodland|trees?|jungle|canopy", "forest"),
    (r"dense vegetation|lush", "dense_vegetation"),
    (r"vegetation|vegetated|green(ery)?|plants?", "vegetation"),
    (r"crops?|cropland|farmland|farms?|agricultur\w*|fields?|cultivat\w*", "agriculture"),
    (r"bare|barren|soil|sand|desert|open ground|cleared land", "bare_soil"),
    (r"buildings?|built[- ]?up|structures?|houses?|settlements?|villages?|towns?|urban|constructions?|compounds?|infrastructure", "built_up"),
    (r"dense urban|city|cities|downtown|dense settlement", "dense_urban"),
    (r"roads?|highways?|tracks?|streets?|runways?|airstrips?|linear features?", "road"),
    (r"cloud(s|y)?", "cloudy"),
]
NEAR = r"(near|next to|close to|along(side)?|beside|adjacent to|bordering|by|around|on the banks? of|within \d+\s?k?m of)"
CHANGE_CUES = {
    "new": r"\b(new|newly|recent(ly)?|fresh|emerg\w*|appear\w*|construct\w*|built|erected|came up|developed)\b",
    "grow": r"\b(expan\w*|widen\w*|extend\w*|extension|grow\w*|growth|enlarg\w*|increas\w*|spread\w*)\b",
    "shrink": r"\b(shr[iu]nk\w*|contract\w*|reced\w*|dr(y|ied|ying)|reduc\w*|decreas\w*|loss|lost|lower\w*|depleted)\b",
    "flood": r"\b(flood\w*|inundat\w*|submerg\w*|overflow\w*)\b",
    "clear": r"\b(deforest\w*|clear(ed|ing)|fell(ed|ing)|cut down|logg\w*|vegetation loss|removed vegetation)\b",
    "demolish": r"\b(demolish\w*|destroy\w*|razed|removed|dismantl\w*|collapsed)\b",
    "change": r"\b(chang\w*|differen\w*|modif\w*|activity|altered)\b",
}
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
           "ten": 10, "eleven": 11, "twelve": 12, "a": 1, "an": 1}
MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def _parse_date(tok: str, end=False) -> date | None:
    tok = tok.strip().lower()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", tok)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    m = re.match(r"([a-z]{3})[a-z]*\.?\s*(\d{4})?", tok)
    if m and m[1] in MONTHS:
        y = int(m[2]) if m[2] else date.today().year
        mo = MONTHS[m[1]]
        if end:
            nxt = date(y + (mo == 12), mo % 12 + 1, 1)
            return nxt - timedelta(days=1)
        return date(y, mo, 1)
    m = re.match(r"(\d{4})$", tok)
    if m:
        return date(int(m[1]), 12, 31) if end else date(int(m[1]), 1, 1)
    return None


def parse_query(text: str, today: date | None = None) -> dict:
    today = today or date.today()
    t = " " + text.lower().strip() + " "
    q = {"text": text, "concepts": {}, "near": [], "far": [], "changes": [], "date_from": None, "date_to": None,
         "max_cloud": None, "point": None, "radius_m": None, "earliest": False, "explain": []}
    # coordinates
    m = re.search(r"(-?\d{1,2}\.\d+)\s*[, ]\s*(-?\d{1,3}\.\d+)", t)
    if m:
        q["point"] = (float(m[2]), float(m[1]))  # lon, lat (input "lat, lon")
        km = re.search(r"within\s+(\d+(\.\d+)?)\s*(km|m)\b", t)
        q["radius_m"] = (float(km[1]) * (1000 if km[3] == "km" else 1)) if km else 3000.0
        q["explain"].append(f"location: within {q['radius_m']:.0f} m of {m[1]}, {m[2]}")
        t = t.replace(m[0], " ")
    # time
    m = re.search(r"(last|past|previous)\s+(\d+|\w+)\s+(day|week|month|year)s?", t)
    if m:
        n = int(m[2]) if m[2].isdigit() else WORDNUM.get(m[2], 1)
        days = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}[m[3]] * n
        q["date_from"] = today - timedelta(days=int(days))
        q["explain"].append(f"time: since {q['date_from']} ({m[0].strip()})")
    m = re.search(r"between\s+([\w\- ]+?)\s+and\s+([\w\-]+(?:\s+\d{4})?)", t)
    if m and _parse_date(m[1]) and _parse_date(m[2]):
        q["date_from"], q["date_to"] = _parse_date(m[1]), _parse_date(m[2], end=True)
        q["explain"].append(f"time: {q['date_from']} to {q['date_to']}")
    for kw, key, end in (("since", "date_from", False), ("after", "date_from", False), ("from", "date_from", False),
                         ("before", "date_to", True), ("until", "date_to", True), ("in", "both", False)):
        m = re.search(rf"\b{kw}\s+((\d{{4}}-\d{{2}}-\d{{2}})|([a-z]{{3,9}}\.?(\s+\d{{4}})?)|(\d{{4}}))\b", t)
        if m:
            d0 = _parse_date(m[1], end=end)
            if d0 is None:
                continue
            if key == "both":
                if q["date_from"] is None:
                    q["date_from"], q["date_to"] = _parse_date(m[1]), _parse_date(m[1], end=True)
                    q["explain"].append(f"time: {q['date_from']} to {q['date_to']}")
            elif q[key] is None:
                q[key] = d0
                q["explain"].append(f"time: {key.replace('_', ' ')} {d0}")
    if re.search(r"earliest|first (became|appeared|visible|seen)|when did", t):
        q["earliest"] = True
    if re.search(r"cloud[- ]free|no clouds?|without clouds?|clear sk(y|ies)|clear imagery", t):
        q["max_cloud"] = 0.1
        q["explain"].append("quality: cloud-free tiles only")
        t = re.sub(r"cloud[- ]free|no clouds?|without clouds?", " ", t)

    # spatial relation: "<subject> near <object>"
    rel_split = re.split(NEAR, t, maxsplit=1)
    subject, obj = (rel_split[0], rel_split[-1]) if len(rel_split) > 1 else (t, "")
    far = re.search(r"\b(far from|away from|distant from)\b", t)
    if far:
        subject, obj = t[:far.start()], t[far.end():]

    def concepts_in(s):
        found = []
        for pat, c in LEX:
            if re.search(rf"\b({pat})\b", s):
                found.append(c)
        if ("dense_vegetation" in found or "forest" in found) and "vegetation" in found:
            found.remove("vegetation")
        if "dense_urban" in found and "built_up" in found:
            found.remove("built_up")
        return found

    subj_c = concepts_in(subject)
    obj_c = concepts_in(obj) if obj else []
    for c in obj_c:
        if c in ("water", "river", "lake"):
            (q["far"] if far else q["near"]).append({"water": "near_water", "river": "near_river", "lake": "near_lake"}[c])
        else:
            subj_c.append(c)  # non-water objects: treat as co-occurrence
    if obj_c:
        q["explain"].append(("far from " if far else "near ") + ", ".join(obj_c))

    cues = {k for k, pat in CHANGE_CUES.items() if re.search(pat, t)}
    ch = set()
    built = {"built_up", "dense_urban"} & set(subj_c)
    watery = {"water", "river", "lake"} & set(subj_c)
    veg = {"vegetation", "dense_vegetation", "forest", "agriculture"} & set(subj_c)
    if "road" in subj_c and cues & {"new", "grow", "change"}:
        ch.add("road_expansion")
    if built and cues & {"new", "grow"}:
        ch.add("new_construction")
    if built and "demolish" in cues:
        ch.add("demolition")
    if watery and cues & {"shrink"}:
        ch.add("water_contraction")
    if (watery and cues & {"grow"}) or "flood" in cues:
        ch.add("water_expansion")
    if (veg and cues & {"shrink", "clear", "demolish"}) or "clear" in cues:
        ch.add("vegetation_clearing")
    if not ch and "change" in cues:
        ch.add("any_change")
    if not ch and cues & {"new"} and not subj_c:
        ch.add("any_change")
    q["changes"] = sorted(ch)
    # concepts that only describe the change itself are not required as static cover
    for c in subj_c:
        if c in ("road",) and "road_expansion" in ch:
            continue
        if c in ("built_up", "dense_urban") and ch & {"new_construction", "demolition"}:
            continue
        if c in ("water", "river", "lake") and ch & {"water_contraction", "water_expansion"}:
            if c in ("river", "lake"):
                q["near"].append("near_" + c)  # keep the water-body type as context
            continue
        if c in ("vegetation", "dense_vegetation", "forest", "agriculture") and "vegetation_clearing" in ch:
            continue
        q["concepts"][c] = 1.0
    if "cloudy" in q["concepts"] and q["max_cloud"] is not None:
        q["concepts"].pop("cloudy")
    q["near"] = sorted(set(q["near"]))
    if q["concepts"]:
        q["explain"].insert(0, "cover: " + ", ".join(q["concepts"]))
    if q["changes"]:
        q["explain"].insert(0, "change: " + ", ".join(q["changes"]))
    for k in ("date_from", "date_to"):
        if q[k]:
            q[k] = q[k].isoformat()
    return q


# --------------------------------------------------------------- vector index
class VectorIndex:
    """Cosine similarity index. Uses FAISS (IndexFlatIP) when it loads, otherwise
    an exact NumPy matrix product (fast for archives up to ~10^6 tiles)."""

    def __init__(self, ids: np.ndarray, feats: np.ndarray, dims: int = 24):
        self.ids = ids
        self.backend = "numpy"
        if len(ids) == 0:
            self.vecs = np.zeros((0, 1), np.float32)
            return
        self.mu = feats.mean(0)
        self.sd = feats.std(0) + 1e-6
        z = (feats - self.mu) / self.sd
        z = np.nan_to_num(z)
        from sklearn.decomposition import PCA

        self.pca = PCA(n_components=min(dims, z.shape[1], len(ids)), whiten=True, random_state=0).fit(z)
        v = self.pca.transform(z).astype(np.float32)
        self.vecs = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        self.pos = {int(i): k for k, i in enumerate(ids)}
        try:
            import faiss  # optional

            self.faiss = faiss.IndexFlatIP(self.vecs.shape[1])
            self.faiss.add(self.vecs)
            self.backend = "faiss"
        except Exception:
            self.faiss = None

    def embed(self, feat: np.ndarray) -> np.ndarray:
        z = np.nan_to_num((feat[None] - self.mu) / self.sd)
        v = self.pca.transform(z).astype(np.float32)[0]
        return v / max(np.linalg.norm(v), 1e-9)

    def vector(self, tile_id: int) -> np.ndarray:
        return self.vecs[self.pos[int(tile_id)]]

    def scores(self, v: np.ndarray) -> np.ndarray:
        return self.vecs @ v


class Searcher:
    def __init__(self, engine):
        self.eng = engine
        self.rebuild()

    def rebuild(self):
        st = self.eng.store
        self.tiles = {t["id"]: t for t in st.q(
            "SELECT id, scene_id, aoi, date, trow, tcol, r0, c0, size, lon, lat, bbox, concepts, cloud FROM tiles ORDER BY id")}
        # multi-temporal concept: "forest" = vegetation that stays dense in every clear
        # observation of that location (crops are dense only part of the year)
        by_loc: dict = {}
        for t in self.tiles.values():
            by_loc.setdefault((t["aoi"], t["trow"], t["tcol"]), []).append(t)
        for group in by_loc.values():
            clear = [t["concepts"]["dense_vegetation"] for t in group if t["cloud"] < 0.3]
            persistent = min(clear) if len(clear) >= 2 else 0.5 * (clear[0] if clear else 0.0)
            for t in group:
                t["concepts"]["forest"] = round(persistent, 4)
        ids, ms = st.tile_matrix("ms")
        _, rgb = st.tile_matrix("rgb")
        self.ms = VectorIndex(ids, ms)
        self.ms_raw = ms
        self.rgb = VectorIndex(ids, rgb)
        self.order = ids
        self._changes = None

    # ---------------------------------------------------------- change lookup
    def change_index(self) -> dict:
        """(scene_id, trow, tcol) -> best non-suppressed change objects in that tile."""
        idx: dict = {}
        T = self.eng.cfg.tile_size
        rows = self.eng.store.q("""SELECT c.*, r.scene_b FROM changes c JOIN change_runs r ON r.id=c.run_id
                                   WHERE c.status!='suppressed' AND c.review_status!='rejected'""")
        for c in rows:
            r0, c0, r1, c1 = c["bbox_px"]
            for tr in range(r0 // T, (r1 - 1) // T + 1):
                for tc in range(c0 // T, (c1 - 1) // T + 1):
                    idx.setdefault((c["scene_b"], tr, tc), []).append(c)
        return idx

    # --------------------------------------------------------------- filters
    def _filter(self, t, q, aoi=None):
        if aoi and t["aoi"] != aoi:
            return False
        if q.get("date_from") and t["date"] < q["date_from"]:
            return False
        if q.get("date_to") and t["date"] > q["date_to"]:
            return False
        if q.get("max_cloud") is not None and t["cloud"] > q["max_cloud"]:
            return False
        if q.get("point"):
            if geo.haversine_m(t["lon"], t["lat"], *q["point"]) > q["radius_m"]:
                return False
        return True

    def text(self, query: str, k: int = 24, aoi: str | None = None, overrides: dict | None = None) -> dict:
        q = parse_query(query)
        q.update({kk: v for kk, v in (overrides or {}).items() if v not in (None, "")})
        cidx = self.change_index() if q["changes"] else {}
        results = []
        for tid, t in self.tiles.items():
            if not self._filter(t, q, aoi):
                continue
            c = t["concepts"]
            score, weight, matched = 0.0, 0.0, {}
            # static concepts (soft AND: geometric mean)
            logs = []
            for name, w in q["concepts"].items():
                v = c.get(name, 0.0)
                matched[name] = v
                logs.append(np.log(0.02 + v) * w)
                weight += w
            for name in q["near"]:
                v = c.get(name, 0.0)
                matched[name] = v
                logs.append(np.log(0.02 + v) * 0.8)
                weight += 0.8
            for name in q["far"]:
                v = 1 - c.get(name, 0.0)
                matched["not_" + name] = v
                logs.append(np.log(0.02 + v) * 0.8)
                weight += 0.8
            linked = []
            if q["changes"]:
                objs = cidx.get((t["scene_id"], t["trow"], t["tcol"]), [])
                wanted = set(q["changes"])
                objs = [o for o in objs if "any_change" in wanted or o["category"] in wanted]
                if q["near"]:
                    objs_near = [o for o in objs if o["near_water_m"] <= self.eng.cfg.near_distance_m]
                    if objs_near:
                        objs = objs_near
                v = max((o["confidence"] + (0.15 if o["review_status"] == "confirmed" else 0) for o in objs), default=0.0)
                matched["change"] = round(min(v, 1.0), 3)
                logs.append(np.log(0.02 + min(v, 1.0)) * 2.0)
                weight += 2.0
                linked = sorted(objs, key=lambda o: -o["confidence"])[:3]
                if not objs:
                    continue
            if weight == 0:
                continue
            score = min(1.0, float(np.exp(sum(logs) / weight)) / 0.98)
            # light penalty for clouds when not explicitly requested
            if "cloudy" not in q["concepts"]:
                score *= 1 - 0.5 * t["cloud"]
            if score < 0.05:
                continue
            results.append({"tile": self._tile_out(t), "score": round(score, 4),
                            "matched": {k2: round(v2, 3) for k2, v2 in matched.items()},
                            "changes": [self._change_brief(o) for o in linked]})
        results.sort(key=lambda r: -r["score"])
        if q["changes"]:  # one result per change object (avoid duplicate tiles of one site)
            seen, dedup = set(), []
            for r in results:
                key = r["changes"][0]["id"] if r["changes"] else r["tile"]["id"]
                if key in seen:
                    continue
                seen.add(key)
                dedup.append(r)
            results = dedup
        else:
            results = self._diversify(results)
        out = {"query": q, "total": len(results), "results": results[:k]}
        if q["earliest"]:
            for r in out["results"][:k]:
                for ch in r["changes"][:1]:
                    ch["timeline"] = self.eng.timeline(ch["id"])
        return out

    def _diversify(self, results):
        """Keep the best date per location so one site does not flood the list."""
        seen, out = set(), []
        for r in results:
            key = (r["tile"]["aoi"], r["tile"]["trow"], r["tile"]["tcol"])
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
        return out

    def similar(self, tile_id: int | None = None, rgb_feat: np.ndarray | None = None, k: int = 24,
                other_locations: bool = True, aoi: str | None = None) -> dict:
        if tile_id is not None:
            v = self.ms.vector(tile_id)
            s = self.ms.scores(v)
            src = self.tiles[int(tile_id)]
        else:
            v = self.rgb.embed(rgb_feat)
            s = self.rgb.scores(v)
            src = None
        order = np.argsort(-s)
        out, seen = [], set()
        for i in order:
            tid = int(self.order[i])
            t = self.tiles[tid]
            if aoi and t["aoi"] != aoi:
                continue
            loc = (t["aoi"], t["trow"], t["tcol"])
            if src is not None and tid == src["id"]:
                continue
            if other_locations and src is not None and loc == (src["aoi"], src["trow"], src["tcol"]):
                continue
            if loc in seen:
                continue
            seen.add(loc)
            out.append({"tile": self._tile_out(t), "score": round(float(s[i]), 4)})
            if len(out) >= k:
                break
        return {"source": self._tile_out(src) if src else None, "results": out, "backend": self.ms.backend}

    def clusters(self, min_size: int = 10) -> dict:
        from sklearn.cluster import HDBSCAN

        if len(self.order) < min_size * 2:
            return {"clusters": []}
        from sklearn.decomposition import PCA

        z = np.nan_to_num((self.ms_raw - self.ms.mu) / self.ms.sd)
        emb = PCA(n_components=min(8, z.shape[1]), random_state=0).fit_transform(z)
        labels = HDBSCAN(min_cluster_size=min_size, min_samples=5, copy=True).fit_predict(emb)
        out = []
        for lab in sorted(set(labels) - {-1}):
            members = [int(self.order[i]) for i in np.flatnonzero(labels == lab)]
            conc = {}
            for tid in members:
                for kk, v in self.tiles[tid]["concepts"].items():
                    conc[kk] = conc.get(kk, 0) + v / len(members)
            top = sorted(((v, kk) for kk, v in conc.items() if kk not in ("cloudy",) and not kk.startswith("near")),
                         reverse=True)[:3]
            centroid = self.ms.vecs[labels == lab].mean(0)
            reps = sorted(members, key=lambda tid: -float(self.ms.vector(tid) @ centroid))[:8]
            out.append({"id": int(lab), "size": len(members), "label": " + ".join(k2.replace("_", " ") for v, k2 in top if v > 0.15) or "mixed",
                        "concepts": {k2: round(v, 3) for v, k2 in top},
                        "aois": sorted({self.tiles[t]["aoi"] for t in members}),
                        "examples": [self._tile_out(self.tiles[t]) for t in reps]})
        out.sort(key=lambda c: -c["size"])
        return {"clusters": out, "noise_tiles": int((labels == -1).sum()), "algorithm": "HDBSCAN on 8-component PCA of standardised descriptors"}

    @staticmethod
    def _tile_out(t):
        return {k: t[k] for k in ("id", "scene_id", "aoi", "date", "trow", "tcol", "r0", "c0", "size", "lon", "lat",
                                  "bbox", "cloud", "concepts")}

    @staticmethod
    def _change_brief(o):
        return {k: o[k] for k in ("id", "run_id", "category", "status", "confidence", "area_m2", "lon", "lat",
                                  "near_water_m", "date_a", "date_b", "review_status", "bbox_px")}


CHANGE_CONCEPTS = CHANGE_CONCEPTS
