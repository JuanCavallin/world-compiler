"""Shared reconstruction of v0.1 primitives from measured engine boxes.

The file carries only semantic attributes and the scene header. Recovering the
geometry independently makes the round-trip check sensitive to transform bugs.
"""

import json
import math

from sdsl_core.geometry import OBB, SLAB_THICKNESS, Vec3, add, scale, sub
from sdsl_core.models import SceneEntity, SceneIR

SECTIONS = {
    "flat": "terrain",
    "ramp": "terrain",
    "wall": "architecture",
    "box": "objects",
    "spawn": "gameplay",
    "trigger": "gameplay",
}
HEADER_FIELDS = {"scene", "bounds", "lighting"}


def header(scene: SceneIR) -> str:
    return scene.model_dump_json(include=HEADER_FIELDS)


def semantics(entity: SceneEntity) -> dict[str, str]:
    """Tags and collision are handled separately via native engine properties."""
    return entity.model_dump(
        include={"kind", "class_name", "mat", "style", "rel", "event", "state", "zone"},
        by_alias=True,
        exclude_none=True,
        mode="json",
    )


def recover_entity(
    name: str,
    attrs: dict,
    center: Vec3,
    size: Vec3,
    axes: tuple[Vec3, Vec3, Vec3],
) -> dict:
    """Convert unit axes and lengths to DSL anchors, rejecting unsupported edits."""
    kind = attrs.get("kind")
    if kind not in SECTIONS:
        raise ValueError(f"{name}: missing or unknown SDSL kind {kind!r}")
    if not all(math.isfinite(v) for vector in (center, size, *axes) for v in vector):
        raise ValueError(f"{name}: non-finite transform")
    along, _, up = axes
    yaw = math.degrees(math.atan2(along[1], along[0]))
    pitch = math.degrees(math.atan2(along[2], math.hypot(*along[:2])))
    frame = OBB(center, size, yaw if kind != "flat" else 0, pitch if kind == "ramp" else 0)
    if any(math.dist(a, b) > 1e-6 for a, b in zip(frame.axes, axes, strict=True)):
        raise ValueError(f"{name}: transform cannot be represented by a {kind}")

    length, width, height = size
    result = {**attrs, "id": name}
    if kind in ("flat", "ramp", "spawn") and abs(height - SLAB_THICKNESS) > 1e-6:
        raise ValueError(f"{name}: unsupported {kind} slab thickness")
    if kind == "flat":
        if math.dist(center[:2], (length / 2, width / 2)) > 1e-6:
            raise ValueError(f"{name}: flat must start at the XY origin")
        result.update(size=size[:2], z=center[2] + height / 2)
    elif kind in ("wall", "ramp"):
        # Walls use endpoints along the base. Ramps use the walkable face.
        mid = add(center, scale(up, height / 2 if kind == "ramp" else -height / 2))
        half = scale(along, length / 2)
        result.update(p0=sub(mid, half), p1=add(mid, half))
        if kind == "wall":
            result.update(height=height, thick=width)
        else:
            result.update(width=width)
    else:
        result.update(yaw=round(yaw, 10))
        result["pos"] = center if kind == "trigger" else sub(center, (0, 0, height / 2))
        if kind != "spawn":
            result["size"] = size
        elif math.dist(size[:2], (1, 1)) > 1e-6:
            raise ValueError(f"{name}: unsupported spawn pad dimensions")
    return result


def recover_scene(header_json: str, entities: list[dict]) -> SceneIR:
    data = json.loads(header_json)
    if not isinstance(data, dict) or data.keys() != HEADER_FIELDS:
        raise ValueError("Expected an SDSL scene header with scene, bounds and lighting")
    for entity in entities:
        data.setdefault(SECTIONS[entity["kind"]], []).append(entity)
    return SceneIR.model_validate(data)
