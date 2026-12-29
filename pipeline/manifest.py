"""Run manifest: one JSON per run in data/gold/runs/<D>/<run_id>.json, rewritten after every step."""
from __future__ import annotations
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import date

import pandas as pd

from .lake import paths


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=paths.ROOT, timeout=10).stdout.strip()
    except Exception:
        return ""


@dataclass
class StepResult:
    name: str
    status: str = "running"            # running | ok | failed | skipped
    started_at: str = ""
    ended_at: str = ""
    detail: dict = field(default_factory=dict)


@dataclass
class Run:
    D: str
    run_id: str
    started_at: str
    status: str = "running"            # running | passed | blocked | failed
    git_commit: str = field(default_factory=_git_commit)
    steps: list[StepResult] = field(default_factory=list)
    challenges: dict[str, dict] = field(default_factory=dict)      # cid → {status, model_id, error}
    findings: list[dict] = field(default_factory=list)
    data_stamp: dict[str, str] = field(default_factory=dict)       # silver table → max known_at
    hindcast: bool = False             # started after the earliest deadline of its challenges: not a live forecast

    @classmethod
    def new(cls, D: date) -> "Run":
        now = pd.Timestamp.now(tz="UTC")
        rid = f"{D.isoformat()}T{now:%H%M%S%f}"[:-3]
        while (paths.gold() / "runs" / D.isoformat() / f"{rid}.json").exists():
            rid += "b"
        return cls(D=D.isoformat(), run_id=rid, started_at=now.isoformat())

    def path(self):
        return paths.gold() / "runs" / self.D / f"{self.run_id}.json"

    def save(self) -> None:
        p = self.path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1, default=str))
        tmp.replace(p)

    @classmethod
    def load(cls, p) -> "Run":
        d = json.loads(p.read_text())
        d["steps"] = [StepResult(**s) for s in d["steps"]]
        return cls(**d)


def runs_for(D: date) -> list[Run]:
    return sorted((Run.load(p) for p in (paths.gold() / "runs" / D.isoformat()).glob("*.json")),
                  key=lambda r: r.started_at)
