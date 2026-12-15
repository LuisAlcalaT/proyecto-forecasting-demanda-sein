"""Persistencia del run: protocolo, entorno, hash de datos, métricas, diagnósticos y muestra de predicciones."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import PROJECT_ROOT

RESULTS_ROOT = PROJECT_ROOT / "results"
PACKAGES = ["pandas", "numpy", "scipy", "statsmodels", "scikit-learn", "lightgbm", "matplotlib", "openpyxl"]


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    return {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(), "packages": versions}


def start_run(experiment: str, data_files: list[str]) -> dict:
    protocol = yaml.safe_load((PROJECT_ROOT / "protocols" / f"{experiment}.yaml").read_text(encoding="utf-8"))
    return {
        "experiment": experiment,
        "protocol": protocol,
        "data_sha256": {f: file_sha256(PROJECT_ROOT / f) for f in data_files},
        "environment": environment(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def finish_run(run: dict, metrics: dict, fold_metrics: pd.DataFrame | None = None,
               diagnostics: dict | None = None, prediction_sample: pd.DataFrame | None = None) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RESULTS_ROOT / "runs" / f"{run['experiment']}-{ts}"
    run_dir.mkdir(parents=True, exist_ok=False)
    run["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    run["status"] = "executed_verified"
    write_json(run_dir / "experiment.json", run["protocol"])
    write_json(run_dir / "environment.json", run["environment"])
    write_json(run_dir / "data_sha256.json", run["data_sha256"])
    write_json(run_dir / "metrics.json", metrics)
    if fold_metrics is not None:
        write_json(run_dir / "fold_metrics.json", fold_metrics.to_dict(orient="records"))
    write_json(run_dir / "diagnostics.json", diagnostics or {})
    if prediction_sample is not None:
        write_json(run_dir / "predictions.sample.json", prediction_sample.head(1000).to_dict(orient="records"))
    write_json(run_dir / "run.json", run)
    write_json(RESULTS_ROOT / "experiments" / f"{run['experiment']}.json",
               {"run_dir": str(run_dir.relative_to(PROJECT_ROOT)), "status": run["status"],
                "finished_at_utc": run["finished_at_utc"], "metrics": metrics})
    return run_dir
