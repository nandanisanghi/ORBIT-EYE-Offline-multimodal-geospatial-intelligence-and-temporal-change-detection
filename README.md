# ORBIT-EYE

**Offline multimodal geospatial intelligence and temporal change detection**: a solution for SIH26227 (Ministry of Defence).

ORBIT-EYE turns an archive of multi-date satellite imagery into searchable intelligence. Analysts can:

* **ask questions in plain English**, for example *"newly constructed buildings near rivers"*, *"where have water bodies contracted over the last six months"* or *"when did the construction near the river first become visible?"*
* **query by example**: pick a tile, or upload any picture, to find visually similar places
* **compare any two dates** and get change objects with confidence scores, evidence and coordinates. False alarms from clouds, shadows, haze, illumination, crop seasons and misregistration are **explained away**, each one attributed to a named stage.
* **look back in time** to find the earliest date a change became visible
* **discover** recurring landscape types automatically (HDBSCAN clustering)
* **confirm or reject** each detection. Decisions are audited and recalibrate future confidence.

Everything runs **fully offline**: there are no cloud APIs and no model downloads. The original imagery is never modified, and SHA-256 integrity checks are available.

---

## Quick start (Windows / Linux / macOS, Python 3.10+)

```bash
pip install -r requirements.txt
python run.py setup          # generate demo archive -> ingest -> benchmark  (~3 min)
python run.py serve          # open http://127.0.0.1:8050
python -m unittest discover -s tests -v
```

To use your own imagery, copy Sentinel-2 L2A or Landsat 8/9 Collection-2 L2 GeoTIFF/COG scenes into `data/incoming/` and run `python run.py ingest`, or click **Provenance → Ingest**. Ingest is incremental: files already indexed (matched by SHA-256) are skipped.

## Results (reproducible: `python run.py evaluate`)

These figures come from the bundled synthetic Sentinel-2 archive: 2 AOIs, 8 scenes, 472 km². It has exact ground truth, and the nuisance variation is injected on purpose. The full report is in [reports/EVALUATION.md](reports/EVALUATION.md).

| Metric | Value |
|---|---|
| Change detection, object level | **F1 87.7%** (P 83.3% / R 92.6%) |
| Change detection, pixel IoU (observable pixels) | 76.9% |
| False-alarm pixels vs naive image differencing | 2,052,142 → 461 (**>99.9% removed**) |
| "No-change" pair (clouds, haze, −10% illumination, 1.6 px shift) | **0 objects reported** (naive differencing flags 26.8% of the scene) |
| Natural-language retrieval mAP / P@5 (11 queries) | 0.807 / 82.3% |
| Cloud mask P / R · shadow mask P / R | 90.6 / 97.7% · 85.9 / 85.9% |
| Co-registration error | 0.10 px mean (1 m) |
| Text query latency p50 / p95 (CPU, laptop) | ~10–20 / 20–40 ms |

> These figures are measured on synthetic data, so they validate the pipeline logic, not real-sensor accuracy. For a labelled real benchmark, see the LEVIR-CD results below.

## LEVIR-CD (real imagery; reproducible: `python run.py levir`)

LEVIR-CD contains 0.5 m RGB image pairs with **building** change labels. The evaluation uses the official test split as 2,048 crops of 256×256 px, in which 5.1% of pixels are change. Imagery comes from the `ericyu/LEVIRCD_Cropped256` mirror on Hugging Face, which stores it as JPEG. Put `train.parquet` and `test.parquet` in `data/external/levircd_raw/`. Every parameter was tuned on *train* crops only; test labels were never used. The full report is [reports/LEVIRCD.md](reports/LEVIRCD.md) and example outputs are in [reports/levircd_examples.png](reports/levircd_examples.png).

| Method | Precision | Recall | F1 | IoU | OA |
|---|---|---|---|---|---|
| ORBIT-EYE RGB zero-shot (unsupervised change pipeline, 2 params calibrated on train) | 9.69 | 13.96 | **11.44** | 6.07 | 88.99 |
| ORBIT-EYE trained baseline, raw pixels (gradient boosting, 107 features, CPU) | 45.22 | 58.34 | 50.95 | 34.18 | 94.28 |
| ORBIT-EYE trained baseline + spatial consistency | 54.02 | 52.94 | **53.47** | 36.49 | 95.31 |
| *FC-Siam-diff (published, deep CNN, GPU)* | 89.53 | 83.31 | 86.31 | 75.92 | – |
| *BIT (published, CNN + Transformer, GPU)* | 89.24 | 89.37 | 89.31 | 80.68 | – |
| *ChangeFormer (published, Transformer, GPU)* | 92.05 | 88.80 | 90.40 | 82.48 | – |

The metrics are for the change class, accumulated over all test pixels. The published rows use the same cropped protocol but were not re-run here. FC-Siam-diff and ChangeFormer come from [arXiv:2201.01293](https://arxiv.org/abs/2201.01293) and BIT from [arXiv:2402.06994](https://arxiv.org/abs/2402.06994).

| Additional measure | Zero-shot | Trained + spatial |
|---|---|---|
| Building-object recall (≥ 50% of the object's pixels detected) | 5.69% | 55.45% |
| No-change crops with a false detection ≥ 50 px (out of 1,113) | 1,020 | 487 |
| Runtime per 256×256 crop, both methods together, CPU | 3.06 s | |

**How to read these results**

* **The zero-shot mode scores low here by design.** The platform's unsupervised pipeline reports *any* real surface change, such as soil, vegetation, vehicles or construction sites. LEVIR-CD labels only new or removed buildings, so most of what the pipeline flags counts as a false positive, and there are no NIR/SWIR bands for the spectral tests. Generic change magnitude separates labelled from unlabelled pixels only slightly better than chance on this dataset (AUC ≈ 0.52).
* **The trained baseline is a CPU-only placeholder** for the learned plug-in at stage 5. It is a scikit-learn gradient-boosted pixel classifier trained in 5.5 minutes on 1.08 M pixels sampled from 900 train crops. It reaches F1 53.5%, which is still about 33–37 F1 points below deep Siamese and Transformer models trained on GPU.
* Accuracy on real data comparable to published work therefore depends on roadmap item 2. The suppression stages and confidence model are designed to wrap that model.
* JPEG compression in the mirror may cost a little accuracy compared with the original PNG release.

## Architecture

```
GeoTIFF / COG (Sentinel-2, Landsat)          data/incoming  (read-only originals)
        │
        ▼  orbiteye/geotiff.py      pure-Python GeoTIFF reader/writer (strips/tiles, DEFLATE, GeoKeys)
        ▼  orbiteye/geo.py          CRS validation, UTM<->WGS84, footprints, distances
Preprocessing  orbiteye/preprocess.py + spectral.py
   cloud mask (whiteness + HOT) · shadow mask (cloud projection search) · AOI co-registration
   (edge phase correlation, sub-pixel) · PIF radiometric normalisation · tiling
        │
        ├─▶ Scene understanding  features.py   land cover, rivers vs lakes, linear infrastructure,
        │                                      distance-to-water, 14 interpretable concepts / tile
        ├─▶ Embeddings           features.py   48-d multispectral+texture and 26-d RGB descriptors
        │                        search.py     PCA-whitened cosine index (FAISS if available)
        ├─▶ Temporal AI engine   change.py     9-stage change detection + suppression funnel
        └─▶ Discovery            search.py     HDBSCAN clusters, similar-site retrieval
        │
        ▼  store.py  SQLite: scenes · AOIs · tiles+vectors · change runs · objects · reviews · audit
        ▼  api.py    FastAPI (offline)            ▼  web/   analyst workspace (no CDN, no build)
```

### Change detection and false-alarm suppression (`orbiteye/change.py`)

| # | Stage | What it removes |
|---|---|---|
| 1 | Residual co-registration (edge phase correlation) | misregistration |
| 2 | Cloud / shadow / no-data masks of both dates | clouds, shadows |
| 3 | Radiometric normalisation: shared illumination gain plus per-band path-radiance offset from pseudo-invariant features, with robust per-band regression when well-constrained | sun angle, haze offsets |
| 4 | Two-date thin-cloud test (blue and red rise together while NIR holds) and spectral-angle illumination test | haze, residual shadows |
| 5 | 3×3 neighbourhood-minimum change-vector magnitude with an Otsu threshold | edge misalignment |
| 6 | Semantic transition: the land-cover class must change | turbidity, spectral noise |
| 7 | Boundary-ambiguity test | class-edge jitter |
| 8 | Archive phenology context: vegetation loss is reported only for persistently dense vegetation (≥2 clear observations); demolition needs a persistent structure | crop seasons |
| 9 | Minimum mapping unit, fragment grouping, per-object confidence (magnitude, area, spectral evidence, QA, registration, analyst-feedback reliability) | speckle, weak evidence |

Every pixel that naive differencing would flag is attributed to the first stage that explains it. The UI shows this as a *suppression funnel*. In the Jan→Apr demo pair, about 291k naive-differencing pixels reduce to a few hundred retained pixels, and all of them belong to the real development.

Change categories: new construction, road / linear expansion, water contraction, water expansion / flooding, vegetation clearing, demolition.

### Natural-language search (`orbiteye/search.py`)

Search is **concept-grounded**: each word maps to a measurable attribute, so every result can be explained. The parser extracts the following:

* cover concepts: water, river, lake, forest (multi-temporal: dense in every clear observation), vegetation, agriculture, bare soil, built-up, dense urban, road
* spatial relations: *near / along / next to / far from* a river, lake or water
* change concepts: *new / constructed / expanded / contracted / flooded / cleared / demolished*
* time: *last six months*, *since April 2026*, *between April and July 2026*, ISO dates, *earliest*
* quality: *cloud-free*
* location: *within 3 km of 25.36, 83.30*

The UI shows how each query was understood, for example `change: new_construction` and `near river`. If `open_clip` and local RemoteCLIP weights are installed (`ORBITEYE_CLIP_WEIGHTS`), open-vocabulary similarity can be blended in. The default path has no ML-framework dependency, which matters on locked-down machines.

### Provenance and integrity

* Originals are never written to. Each scene records its path, SHA-256, size, CRS, transform, sensor, date, ingest time, software version and every processing step with its parameters.
* Change runs record input hashes, registration shift, normalisation gains/offsets, threshold, masks and runtime.
* Analyst reviews and all searches, runs, exports and ingests go to an append-only audit table.
* `GET /api/scenes/{id}/verify` re-hashes the original file.
* Exports are available as GeoJSON polygons (with evidence) and CSV.

## Analyst workspace

| View | Purpose |
|---|---|
| Search | NL query, example chips, AOI/date/cloud filters, image upload, before/after evidence cards, earliest-visible dates |
| Archive | Scenes per AOI with cloud %, shadow % and registration shift; true/false colour, NDVI, land cover and QA layers; click a tile to inspect it or find similar sites |
| Change | Pick any two dates; swipe comparison; layers for detected changes, suppressed false alarms, naive differencing and land cover; suppression funnel; object list |
| Review | Queue of uncertain detections with before/after/mask chips; Confirm / Reject / Uncertain plus notes |
| Discover | HDBSCAN landscape clusters; click to find similar locations |
| Benchmarks | The reproducible evaluation report |
| Provenance | System capabilities, per-scene processing history, integrity check, audit log, exports, ingest |

## API (selection)

`POST /api/search/text` · `GET /api/search/similar/{tile}` · `POST /api/search/upload` · `POST /api/change/run` · `GET /api/change/runs/{id}` · `GET /api/change/runs/{id}/overlay.png?layer=changes|suppressed|naive` · `GET /api/changes?status=review` · `POST /api/changes/{id}/review` · `GET /api/changes/{id}/timeline` · `GET /api/discovery/clusters` · `GET /api/export/changes.geojson` · `GET /api/scenes/{id}/verify` · `GET /api/audit` · `GET /api/evaluation`. Interactive docs are at `/docs`.

## Configuration

Settings come from `ORBITEYE_*` environment variables: `DATA_DIR`, `TILE_SIZE` (64), `MIN_CHANGE_AREA_PX` (12), `REPORT_CONFIDENCE` (0.70), `REVIEW_CONFIDENCE` (0.40), `NEAR_DISTANCE_M` (400).

## Known limits (stated honestly)

* Real-imagery accuracy is measured on one benchmark, LEVIR-CD (RGB, buildings only), where the CPU baseline reaches F1 53.5%, far below published deep models; see above. Multispectral real-data accuracy (OSCD) is not yet measured. Thresholds in `spectral.py` are physically motivated and may need calibration per sensor and region.
* Supported CRSs are EPSG:4326 and WGS84/UTM. Scenes in one AOI must share a pixel grid (standard for Sentinel-2 MGRS tiles); reprojection is not yet implemented.
* Vegetation clearing needs at least 2 prior clear observations before it is reported. Below that, it is treated as possible seasonal change, by design.
* Features narrower than about 30 m (3 pixels at 10 m) are below the minimum mapping unit.
* The native GeoTIFF reader supports uncompressed and DEFLATE files. Other codecs fall back to rasterio when it is installed.

## Roadmap

1. ~~Evaluate on LEVIR-CD~~ (done: see above). Next, evaluate on WHU-CD (RGB building change) and OSCD (Sentinel-2 multispectral) with the same metrics.
2. Add a learned change model, such as a Siamese U-Net or ChangeFormer, as a plug-in at stage 5, replacing the CPU gradient-boosting baseline (LEVIR-CD F1 53.5% → published deep models reach about 86–90%). The suppression stages and confidence model stay in place around it.
3. Add a remote-sensing vision-language encoder (RemoteCLIP / GeoRSCLIP) for open-vocabulary queries beyond the concept lexicon.
4. Add PostGIS storage and reprojection for multi-sensor, multi-grid archives.

## Repository layout

```
run.py                 CLI: demo-data | ingest | change | evaluate | levir | serve | setup
orbiteye/              geotiff, geo, spectral, preprocess, features, change, search, pipeline, store, api, evaluate, levir, synth, render
web/                   offline analyst UI (HTML/CSS/vanilla JS)
tests/                 unit tests (python -m unittest)
reports/               evaluation.json, EVALUATION.md, levircd.json, LEVIRCD.md, levircd_examples.png
data/incoming          original imagery (demo archive generated here)
data/ground_truth      synthetic ground truth (never used by the platform, only by the evaluator)
data/products          derived masks, land cover, quicklooks, change rasters
```
