"""Central configuration. Every value can be overridden with an ORBITEYE_* env var."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default):
    raw = os.environ.get(f"ORBITEYE_{name}")
    if raw is None:
        return default
    return type(default)(raw)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    tile_size: int = _env("TILE_SIZE", 64)
    # Change detection
    min_change_area_px: int = _env("MIN_CHANGE_AREA_PX", 12)
    report_confidence: float = _env("REPORT_CONFIDENCE", 0.70)
    review_confidence: float = _env("REVIEW_CONFIDENCE", 0.40)
    near_distance_m: float = _env("NEAR_DISTANCE_M", 400.0)
    # Optional plug-ins (only used if the libraries load on this machine)
    clip_weights: str = _env("CLIP_WEIGHTS", "")

    @property
    def incoming_dir(self) -> Path:
        return self.data_dir / "incoming"

    @property
    def products_dir(self) -> Path:
        return self.data_dir / "products"

    @property
    def ground_truth_dir(self) -> Path:
        return self.data_dir / "ground_truth"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "orbiteye.sqlite"

    @property
    def reports_dir(self) -> Path:
        return ROOT / "reports"

    def ensure(self) -> "Settings":
        for p in (self.data_dir, self.incoming_dir, self.products_dir, self.reports_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self


settings = Settings()
