"""Roblox Studio models for Rojo 7, in Y-up studs."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from sdsl_core.geometry import from_roblox, obb, to_roblox
from sdsl_core.models import SceneEntity, SceneIR

from .._exchange import header, recover_entity, recover_scene, semantics
from ..registry import appearance


def _change_basis(matrix):
    # Swap Y/Z on both world *and* local coordinates to keep the determinant
    # positive. OBB stores basis vectors, CFrame stores rows, so transpose too.
    # This operation is its own inverse.
    order = (0, 2, 1)
    return tuple(tuple(matrix[j][i] for j in order) for i in order)


def _part(entity: SceneEntity) -> dict:
    box = obb(entity)
    look = appearance(entity)
    frame = list(to_roblox(box.center))
    for row in _change_basis(box.axes):
        frame.extend(row)
    props = {
        "Anchored": True,
        "CanCollide": entity.collision,
        "CanTouch": entity.kind == "trigger" or entity.collision,
        "Transparency": {"trigger": 1, "spawn": 0.5}.get(entity.kind, 0),
        "Size": to_roblox(box.size),
        "CFrame": frame,
        "Color": look.color,
        "Material": look.roblox_material or ("Neon" if look.emission else "SmoothPlastic"),
        "Attributes": {key: {"String": val} for key, val in semantics(entity).items()},
        "Tags": entity.tags,
    }
    return {
        "ClassName": "SpawnLocation" if entity.kind == "spawn" else "Part",
        "Name": entity.id,
        "Properties": props,
    }


def compile_scene(scene: SceneIR, path: Path) -> Path:
    # Rojo takes the root model name from the filename.
    model = {
        "ClassName": "Model",
        "Properties": {"Attributes": {"sdsl": {"String": header(scene)}}},
        "Children": [_part(entity) for entity in scene.entities],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def compile_rbxmx(scene: SceneIR, path: Path) -> Path:
    """Build XML with the official Rojo CLI. Publish only after a successful build."""
    exe = shutil.which(os.environ.get("ROJO_BIN", "rojo"))
    if not exe:
        raise RuntimeError("To export .rbxmx, set ROJO_BIN or add Rojo 7 to PATH")
    with TemporaryDirectory(prefix="sdsl-rojo-") as folder:
        model = compile_scene(scene, Path(folder) / "scene.model.json")
        project = Path(folder) / "default.project.json"
        project.write_text(
            json.dumps({"name": scene.scene, "tree": {"$path": model.name}}), encoding="utf-8"
        )
        target = Path(folder) / "scene.rbxmx"
        try:
            result = subprocess.run(
                [exe, "build", project, "-o", target],
                check=False,
                timeout=60,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Could not run Rojo build: {exc}") from exc
        if result.returncode or not target.is_file():
            raise RuntimeError(
                f"Rojo build failed: {result.stderr.strip() or result.stdout.strip()}"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, path)
    return path


def _read_model(model: dict) -> SceneIR:
    if model["ClassName"] != "Model":
        raise ValueError("Expected a Model root")
    entities = []
    for child in model["Children"]:
        props = child["Properties"]
        frame = props["CFrame"]
        if len(frame) != 12 or len(props["Size"]) != 3:
            raise ValueError(f"{child['Name']}: expected 12 CFrame and 3 Size components")
        attrs = {key: val["String"] for key, val in props["Attributes"].items()}
        expected = "SpawnLocation" if attrs.get("kind") == "spawn" else "Part"
        if child["ClassName"] != expected:
            raise ValueError(f"{child['Name']}: expected a {expected}")
        attrs.update(tags=props.get("Tags", []), collision=props["CanCollide"])
        entities.append(
            recover_entity(
                child["Name"],
                attrs,
                from_roblox(frame[:3]),
                from_roblox(props["Size"]),
                _change_basis((frame[3:6], frame[6:9], frame[9:12])),
            )
        )
    return recover_scene(model["Properties"]["Attributes"]["sdsl"]["String"], entities)


def read_scene(path: Path) -> SceneIR:
    """Read a generated .model.json, including representable transform edits."""
    try:
        return _read_model(json.loads(path.read_text(encoding="utf-8")))
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid SDSL Rojo model {path}: {exc}") from exc
