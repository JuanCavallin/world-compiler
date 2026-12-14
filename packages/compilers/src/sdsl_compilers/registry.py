"""Resolve procedural material properties from the shared asset catalog."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml
from sdsl_core.models import SceneEntity


@dataclass(frozen=True)
class Appearance:
    color: tuple[float, float, float]
    roughness: float
    emission: float = 0.0
    mesh: str | None = None
    roblox_material: str | None = None
    unreal_material: str | None = None


@cache
def _catalog() -> dict:
    # Hatch includes the root catalog alongside this module in built wheels.
    path = Path(__file__).with_name("assets.yaml")
    if not path.exists():
        path = Path(__file__).resolve().parents[4] / "registry" / "assets.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def appearance(entity: SceneEntity) -> Appearance:
    catalog = _catalog()
    values = catalog["default"].copy()
    for group, key in (
        ("kinds", entity.kind),
        ("classes", getattr(entity, "class_name", None)),
        ("materials", entity.mat),
        ("styles", entity.style),
    ):
        values.update(catalog[group].get(key, {}))
    rgb = bytes.fromhex(values.pop("color").removeprefix("#"))
    return Appearance(tuple(channel / 255 for channel in rgb), **values)
