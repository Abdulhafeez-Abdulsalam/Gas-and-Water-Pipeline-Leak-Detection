"""Shared helpers for the P1 data pipeline."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
REPORTS = DATA / "reports"
SPLITS = DATA / "splits"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_registry() -> dict:
    with open(DATA / "sources.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sources(kind: str | None = None, only: list[str] | None = None) -> list[dict]:
    out = []
    for s in load_registry()["sources"]:
        if kind and s["kind"] != kind:
            continue
        if only and s["id"] not in only:
            continue
        out.append(s)
    return out


def p1_classes() -> list[str]:
    return load_registry()["p1_classes"]
