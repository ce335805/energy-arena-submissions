"""Secrets from energy-arena-participate/.env. Values are returned, never printed or logged."""
from __future__ import annotations
import os

from .paths import ROOT

ENV_FILE = ROOT / "energy-arena-participate" / ".env"
USER_AGENT = "Mozilla/5.0"          # generic: no personal or project information in requests


def get(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError(f"{name} missing (set it in energy-arena-participate/.env)")
