"""Geospatial intelligence store (SQLite): scenes, AOIs, tiles + embeddings,
change runs, change objects, analyst reviews and an append-only audit log."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS aois(
  id TEXT PRIMARY KEY, name TEXT, epsg INTEGER, bounds TEXT, reference_scene TEXT);
CREATE TABLE IF NOT EXISTS scenes(
  id TEXT PRIMARY KEY, aoi TEXT, path TEXT, sha256 TEXT UNIQUE, size_bytes INTEGER, date TEXT,
  sensor TEXT, epsg INTEGER, crs_name TEXT, transform TEXT, rows INTEGER, cols INTEGER, res REAL,
  bounds_lonlat TEXT, cloud_pct REAL, shadow_pct REAL, meta TEXT, reg_dy REAL, reg_dx REAL,
  reg_conf REAL, reg_ref TEXT, ingested_at TEXT, provenance TEXT);
CREATE TABLE IF NOT EXISTS tiles(
  id INTEGER PRIMARY KEY AUTOINCREMENT, scene_id TEXT, aoi TEXT, date TEXT, trow INTEGER, tcol INTEGER,
  r0 INTEGER, c0 INTEGER, size INTEGER, lon REAL, lat REAL, bbox TEXT, concepts TEXT, cloud REAL,
  ms BLOB, rgb BLOB);
CREATE INDEX IF NOT EXISTS tiles_scene ON tiles(scene_id);
CREATE INDEX IF NOT EXISTS tiles_loc ON tiles(aoi, trow, tcol);
CREATE TABLE IF NOT EXISTS change_runs(
  id TEXT PRIMARY KEY, aoi TEXT, scene_a TEXT, scene_b TEXT, date_a TEXT, date_b TEXT, created_at TEXT,
  params TEXT, provenance TEXT, stats TEXT, auto INTEGER);
CREATE TABLE IF NOT EXISTS changes(
  id TEXT PRIMARY KEY, run_id TEXT, aoi TEXT, category TEXT, status TEXT, confidence REAL, area_m2 REAL,
  lon REAL, lat REAL, bbox_px TEXT, bbox_lonlat TEXT, polygon TEXT, near_water_m REAL, reasons TEXT,
  metrics TEXT, date_a TEXT, date_b TEXT, review_status TEXT DEFAULT 'pending', created_at TEXT);
CREATE INDEX IF NOT EXISTS changes_run ON changes(run_id);
CREATE TABLE IF NOT EXISTS reviews(
  id INTEGER PRIMARY KEY AUTOINCREMENT, change_id TEXT, decision TEXT, analyst TEXT, note TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS audit(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, actor TEXT, action TEXT, target TEXT, details TEXT);
"""

JSON_COLS = {"bounds", "transform", "bounds_lonlat", "meta", "provenance", "bbox", "concepts", "params",
             "stats", "bbox_px", "bbox_lonlat", "polygon", "reasons", "metrics", "details"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _row(r: sqlite3.Row | None) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        for k in list(d):
            if k in JSON_COLS and isinstance(d[k], str):
                d[k] = json.loads(d[k])
            elif k in ("ms", "rgb"):
                d.pop(k)
        return d

    def q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [self._row(r) for r in self.db.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()) -> dict | None:
        with self.lock:
            return self._row(self.db.execute(sql, args).fetchone())

    def insert(self, table: str, row: dict, replace=False) -> int:
        cols = list(row)
        vals = [json.dumps(v) if k in JSON_COLS and not isinstance(v, str) else v for k, v in row.items()]
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        with self.lock:
            cur = self.db.execute(f"{verb} INTO {table}({','.join(cols)}) VALUES({','.join('?' * len(cols))})", vals)
            self.db.commit()
            return cur.lastrowid

    def insert_many(self, table: str, rows: list[dict]):
        if not rows:
            return
        cols = list(rows[0])
        data = [[json.dumps(v) if k in JSON_COLS and not isinstance(v, str) else v for k, v in r.items()] for r in rows]
        with self.lock:
            self.db.executemany(f"INSERT INTO {table}({','.join(cols)}) VALUES({','.join('?' * len(cols))})", data)
            self.db.commit()

    def execute(self, sql: str, args=()):
        with self.lock:
            self.db.execute(sql, args)
            self.db.commit()

    def audit(self, actor: str, action: str, target: str, details: dict | None = None):
        self.insert("audit", {"ts": now(), "actor": actor, "action": action, "target": target,
                              "details": details or {}})

    # ---------------------------------------------------------------- vectors
    def tile_matrix(self, kind: str = "ms") -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            rows = self.db.execute(f"SELECT id, {kind} FROM tiles ORDER BY id").fetchall()
        if not rows:
            return np.zeros(0, np.int64), np.zeros((0, 1), np.float32)
        ids = np.array([r[0] for r in rows], np.int64)
        mat = np.stack([np.frombuffer(r[1], np.float32) for r in rows])
        return ids, mat
