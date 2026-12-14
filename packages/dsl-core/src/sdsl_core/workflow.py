"""Symbolic feedback and self-contained queries shared by CLI and MCP clients."""

from .geometry import find_collisions
from .models import SECTIONS, SceneIR
from .parser import DSLError, parse_dsl


def inspect_dsl(text: str) -> tuple[SceneIR | None, dict]:
    try:
        scene = parse_dsl(text)
    except DSLError as exc:
        return None, {"valid": False, "errors": [str(exc)], "collisions": []}
    hits = find_collisions(scene)
    return scene, {
        "valid": not hits,
        "scene_id": scene.scene,
        "entity_count": len(scene.entities),
        "errors": [],
        "collisions": [
            {"a": hit.a, "b": hit.b, "depth_m": hit.depth, "message": str(hit)} for hit in hits
        ],
    }


def validate_dsl(text: str) -> dict:
    return inspect_dsl(text)[1]


def check_scene(scene: SceneIR) -> None:
    if hits := find_collisions(scene):
        raise ValueError("\n".join(map(str, hits)))


def select_zone(scene: SceneIR, zone_id: str) -> SceneIR:
    """Keep the original frame, matching subtree and transitive relation targets."""
    if zone_id == "*":
        return scene
    items = {item.id: item for item in scene.entities}
    selected = {
        item.id
        for item in items.values()
        if item.zone and (item.zone == zone_id or item.zone.startswith(zone_id + "/"))
    }
    if not selected and zone_id in SECTIONS:
        selected = {item.id for item in getattr(scene, zone_id)}
    if not selected:
        raise ValueError(f"unknown zone '{zone_id}' in scene '{scene.scene}'")

    pending = list(selected)
    while pending:
        if rel := items[pending.pop()].rel:
            target = rel.split(":")[1]
            if target not in selected:
                selected.add(target)
                pending.append(target)

    sections = {
        name: tuple(item for item in getattr(scene, name) if item.id in selected)
        for name in SECTIONS
    }
    return SceneIR(scene=scene.scene, bounds=scene.bounds, lighting=scene.lighting, **sections)
