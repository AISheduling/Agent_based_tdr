"""Shared test helpers."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

CATALOG = Path(__file__).resolve().parents[1] / "data" / "catalog" / "estimate_names.yaml"


def blank(raw: dict[str, Any]) -> dict[str, Any]:
    """The catalog with every estimate name and decision removed: works carry their canonical
    names. Tests that need a known estimate use it, so they do not depend on how far the catalog
    is filled."""
    data = copy.deepcopy(raw)
    for entry in data["types"]:
        entry["names"] = []
        entry["in_estimate"] = None
        entry.pop("note", None)
    return data


@pytest.fixture(scope="session")
def blank_catalog_raw() -> dict[str, Any]:
    raw = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return blank(raw)
