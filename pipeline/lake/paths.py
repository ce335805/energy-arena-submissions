"""All data-lake locations, resolved at call time.

The lake root is $LAKE_ROOT if set (tests point it at a temp dir), else <repo>/data.
Use the functions, not cached Path objects, so a changed LAKE_ROOT is always honoured.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repo root (…/energy-machiene-learning)
LEGACY = ROOT / "data" / "long"                     # pre-lake CSV caches (read by research/ until migrated)


def lake() -> Path:
    return Path(os.environ["LAKE_ROOT"]) if os.environ.get("LAKE_ROOT") else ROOT / "data"


def bronze() -> Path: return lake() / "bronze"
def silver() -> Path: return lake() / "silver"
def reference() -> Path: return silver() / "reference"
def gold() -> Path: return lake() / "gold"
def models() -> Path: return lake() / "models"
def cache() -> Path: return lake() / "cache"
