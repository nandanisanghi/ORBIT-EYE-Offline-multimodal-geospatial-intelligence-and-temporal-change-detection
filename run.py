"""ORBIT-EYE command line.

  python run.py demo-data            # generate the synthetic Sentinel-2 archive + ground truth
  python run.py ingest [--dir PATH]  # incremental ingest of GeoTIFF/COG scenes
  python run.py change A B           # run change detection between two scene ids
  python run.py evaluate             # reproducible benchmark -> reports/
  python run.py levir                # LEVIR-CD benchmark -> reports/LEVIRCD.md
  python run.py serve [--port 8050]  # analyst workspace at http://127.0.0.1:8050
  python run.py setup                # demo-data + ingest + evaluate in one go
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orbiteye.config import settings  # noqa: E402


def cmd_demo(_):
    from orbiteye import synth

    t = time.perf_counter()
    m = synth.generate(settings.ensure().incoming_dir, settings.ground_truth_dir)
    print(f"Generated {len(m)} synthetic scenes in {time.perf_counter() - t:.1f}s -> {settings.incoming_dir}")


def cmd_ingest(a):
    from orbiteye.pipeline import Engine

    eng = Engine(settings)
    t = time.perf_counter()
    out = eng.ingest(Path(a.dir) if a.dir else None)
    print(json.dumps(out, indent=2))
    print(f"Ingest finished in {time.perf_counter() - t:.1f}s")


def cmd_change(a):
    from orbiteye.pipeline import Engine

    run = Engine(settings).run_change(a.scene_a, a.scene_b, actor="cli", force=True)
    print(json.dumps(run["stats"], indent=2))


def cmd_eval(_):
    from orbiteye import evaluate

    evaluate.run(settings)


def cmd_levir(a):
    from orbiteye import levir

    r = levir.run(Path(a.data), settings.reports_dir, train_crops=a.train_crops)
    print(levir.markdown(r).encode("ascii", "replace").decode())


def cmd_serve(a):
    import uvicorn

    uvicorn.run("orbiteye.api:app", host=a.host, port=a.port, log_level="info")


def cmd_setup(a):
    cmd_demo(a)
    a.dir = None
    cmd_ingest(a)
    cmd_eval(a)


def main():
    p = argparse.ArgumentParser(description="ORBIT-EYE offline geospatial intelligence")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo-data").set_defaults(fn=cmd_demo)
    s = sub.add_parser("ingest")
    s.add_argument("--dir")
    s.set_defaults(fn=cmd_ingest)
    s = sub.add_parser("change")
    s.add_argument("scene_a")
    s.add_argument("scene_b")
    s.set_defaults(fn=cmd_change)
    sub.add_parser("evaluate").set_defaults(fn=cmd_eval)
    s = sub.add_parser("levir", help="benchmark on LEVIR-CD (dir with test.parquet + train.parquet)")
    s.add_argument("--data", default=str(settings.data_dir / "external" / "levircd_raw"))
    s.add_argument("--train-crops", type=int, default=900)
    s.set_defaults(fn=cmd_levir)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8050)
    s.set_defaults(fn=cmd_serve)
    sub.add_parser("setup").set_defaults(fn=cmd_setup)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
