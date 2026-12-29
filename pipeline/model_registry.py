"""Versioned model artifacts: data/models/<target>/<model_id>/<trained_until>__<created>/ {files, config.json, metrics.json}.

load(as_of=D) returns the latest artifact with trained_until < D − 1, so a model never saw data a forecast for D
could not have had (the strictest information set: actuals up to D−2 24:00).
"""
from __future__ import annotations
import json
import shutil
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .lake import paths
from .manifest import _git_commit


@dataclass
class ModelArtifact:
    path: Path
    trained_until: date
    config: dict
    metrics: dict
    files: dict[str, Path] = field(default_factory=dict)


def _dir(target: str, model_id: str) -> Path:
    return paths.models() / target / model_id


def save(target: str, model_id: str, trained_until: date, files: dict[str, Path], config: dict, metrics: dict) -> Path:
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%f")
    final = _dir(target, model_id) / f"{trained_until.isoformat()}__{stamp}"
    tmp = final.with_name(final.name + ".tmp")
    tmp.mkdir(parents=True)
    for name, src in files.items():
        shutil.copy2(src, tmp / name)
    cfg = {"feature_version": None, **config, "target": target, "model_id": model_id,
           "trained_until": trained_until.isoformat(), "git_commit": _git_commit(), "created_at": stamp}
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    tmp.rename(final)                               # atomic: a half-written artifact is never visible to load()
    return final


def _read(p: Path) -> ModelArtifact:
    cfg = json.loads((p / "config.json").read_text())
    files = {f.name: f for f in p.iterdir() if f.name not in ("config.json", "metrics.json")}
    return ModelArtifact(p, date.fromisoformat(cfg["trained_until"]), cfg, json.loads((p / "metrics.json").read_text()), files)


def list_artifacts(target: str, model_id: str) -> list[ModelArtifact]:
    d = _dir(target, model_id)
    if not d.exists():
        return []
    return [_read(p) for p in sorted(d.iterdir()) if p.is_dir() and not p.name.endswith(".tmp")]


def load(target: str, model_id: str, as_of: date) -> ModelArtifact:
    ok = [a for a in list_artifacts(target, model_id) if a.trained_until < as_of - timedelta(days=1)]
    if not ok:
        raise LookupError(f"no {target}/{model_id} artifact trained before {as_of - timedelta(days=1)}")
    return max(ok, key=lambda a: (a.trained_until, a.config["created_at"]))
