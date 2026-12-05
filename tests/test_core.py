"""Core unit tests. Run with:  python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbiteye import change, geo, spectral  # noqa: E402
from orbiteye.geotiff import Raster, read_geotiff, write_geotiff  # noqa: E402
from orbiteye.preprocess import phase_correlation  # noqa: E402
from orbiteye.search import parse_query  # noqa: E402
from orbiteye.synth import SIG, G_BARE, G_BUILT, G_CROP, G_FOREST, G_WATER, noise  # noqa: E402

CFG = SimpleNamespace(min_change_area_px=12, report_confidence=0.7, review_confidence=0.4)


def scene(lc, illum=1.0, seed=0, shift=(0, 0)):
    rng = np.random.default_rng(seed)
    refl = np.zeros((5,) + lc.shape, np.float32)
    for k in (G_WATER, G_FOREST, G_BARE, G_BUILT):
        refl[:, lc == k] = np.array(SIG[k], np.float32)[:, None]
    refl[:, lc == G_CROP] = np.array(SIG["crop_green"], np.float32)[:, None]
    refl *= (1 + 0.04 * (noise(lc.shape, rng, 1.6) - 0.5))[None]
    refl *= illum
    if shift != (0, 0):
        refl = np.stack([ndi.shift(b, shift, order=1, mode="nearest") for b in refl])
    return refl + rng.normal(0, 0.002, refl.shape).astype(np.float32)


def base_lc():
    lc = np.full((160, 160), G_FOREST, np.uint8)
    lc[:, 70:82] = G_WATER
    lc[20:60, 100:150] = G_BARE
    return lc


def run_pair(a, b, history=None):
    ok = np.ones(a.shape[1:], bool)
    z = np.zeros_like(ok)
    qa = {"cloud": z, "shadow": z}
    t = (500000.0, 10.0, 0.0, 2800000.0, 0.0, -10.0)
    return change.detect(a, b, ok, ok, qa, qa, b, ok, history or [], t, 32644, 10.0, CFG)


class GeoTIFFTests(unittest.TestCase):
    def test_roundtrip_multiband(self):
        data = (np.random.default_rng(1).random((5, 40, 60)) * 10000).astype(np.uint16)
        r = Raster(data, (712000.0, 10.0, 0.0, 2808000.0, 0.0, -10.0), 32644, 0, ["B02", "B03", "B04", "B08", "B11"],
                   {"ACQUISITION_DATE": "2026-01-15"})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.tif"
            write_geotiff(p, r)
            back = read_geotiff(p)
        np.testing.assert_array_equal(back.data, data)
        self.assertEqual(back.epsg, 32644)
        self.assertEqual(back.band_names, r.band_names)
        self.assertEqual(back.metadata["ACQUISITION_DATE"], "2026-01-15")
        self.assertAlmostEqual(back.transform[0], 712000.0)
        self.assertAlmostEqual(back.transform[5], -10.0)

    def test_float_geographic(self):
        data = np.random.default_rng(2).random((1, 10, 12)).astype(np.float32)
        r = Raster(data, (80.0, 0.001, 0.0, 25.0, 0.0, -0.001), 4326)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.tif"
            write_geotiff(p, r)
            back = read_geotiff(p)
        np.testing.assert_allclose(back.data, data)
        self.assertEqual(back.epsg, 4326)


class GeoTests(unittest.TestCase):
    def test_utm_roundtrip(self):
        for lon, lat, epsg in ((83.15, 25.35, 32644), (80.0, 23.1, 32644), (-58.4, -34.6, 32721)):
            x, y = geo.lonlat_to_utm(lon, lat, epsg)
            lon2, lat2 = geo.utm_to_lonlat(x, y, epsg)
            self.assertAlmostEqual(lon, lon2, places=6)
            self.assertAlmostEqual(lat, lat2, places=6)

    def test_reject_unsupported_crs(self):
        with self.assertRaises(geo.CRSError):
            geo.validate_epsg(3857)


class RegistrationTests(unittest.TestCase):
    def test_phase_correlation_subpixel(self):
        lc = base_lc()
        a = scene(lc, seed=1)
        b = scene(lc, seed=2, shift=(1.6, -2.3))
        dy, dx, conf = phase_correlation(a[3], b[3])
        self.assertAlmostEqual(dy, -1.6, delta=0.3)
        self.assertAlmostEqual(dx, 2.3, delta=0.3)
        self.assertGreater(conf, 0.5)


class QATests(unittest.TestCase):
    def test_cloud_detected_and_clear_scene_clean(self):
        lc = base_lc()
        a = scene(lc)
        ok = np.ones(lc.shape, bool)
        self.assertEqual(spectral.cloud_mask(a, ok).sum(), 0)
        cloudy = a.copy()
        cloudy[:, 100:140, 10:50] = np.array(SIG["cloud"], np.float32)[:, None, None]
        m = spectral.cloud_mask(cloudy, ok)
        self.assertGreater(m[100:140, 10:50].mean(), 0.95)


class ChangeTests(unittest.TestCase):
    def test_new_construction_found_nuisance_ignored(self):
        lc0 = base_lc()
        lc1 = lc0.copy()
        lc1[30:50, 105:140] = G_BUILT  # 700 px development on bare land
        a = scene(lc0, seed=3)
        b = scene(lc1, illum=1.12, seed=4)  # brighter acquisition
        out = run_pair(a, b)
        kept = [o for o in out["objects"] if o["status"] != "suppressed"]
        self.assertEqual(len(kept), 1, kept)
        self.assertEqual(kept[0]["category"], "new_construction")
        self.assertLess(kept[0]["near_water_m"], 300)

    def test_no_change_pair_reports_nothing(self):
        lc = base_lc()
        a = scene(lc, seed=5)
        b = scene(lc, illum=0.88, seed=6, shift=(0.8, 1.3))
        out = run_pair(a, b)
        self.assertFalse([o for o in out["objects"] if o["status"] == "reported"])

    def test_water_contraction(self):
        lc0 = base_lc()
        lc0[100:150, 20:60] = G_WATER
        lc1 = lc0.copy()
        lc1[100:150, 20:35] = G_BARE
        out = run_pair(scene(lc0, seed=7), scene(lc1, seed=8))
        cats = {o["category"] for o in out["objects"] if o["status"] != "suppressed"}
        self.assertIn("water_contraction", cats)


class QueryParserTests(unittest.TestCase):
    def test_examples(self):
        q = parse_query("Find newly constructed buildings near rivers")
        self.assertEqual(q["changes"], ["new_construction"])
        self.assertIn("near_river", q["near"])
        q = parse_query("Show locations where roads have expanded")
        self.assertEqual(q["changes"], ["road_expansion"])
        from datetime import date
        q = parse_query("Identify where water bodies have contracted over the last six months", today=date(2026, 12, 3))
        self.assertEqual(q["changes"], ["water_contraction"])
        self.assertEqual(q["date_from"], "2026-06-04")
        q = parse_query("dense forest near a lake, cloud-free")
        self.assertEqual(q["max_cloud"], 0.1)
        self.assertIn("near_lake", q["near"])
        q = parse_query("settlements within 3 km of 25.36, 83.30")
        self.assertEqual(q["radius_m"], 3000.0)
        self.assertIn("built_up", q["concepts"])


if __name__ == "__main__":
    unittest.main()
