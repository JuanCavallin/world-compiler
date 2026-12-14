"""Common artifact naming and dispatch. Load engine bindings only when needed."""

from pathlib import Path

from sdsl_core import SceneIR
from sdsl_core.workflow import check_scene

from . import blender, rojo

SUFFIX = {"openusd": ".usda", "rojo": ".model.json", "blender": ".py"}


def compile_scene(scene: SceneIR, target: str, path: Path) -> Path:
    check_scene(scene)
    if target == "rojo" and path.suffix == ".rbxmx":
        return rojo.compile_rbxmx(scene, path)
    if target not in SUFFIX or not path.name.endswith(SUFFIX[target]):
        raise ValueError(f"Expected a supported target and matching file extension: {SUFFIX}")
    if target == "openusd":
        from . import openusd

        return openusd.compile_scene(scene, path)
    return (rojo if target == "rojo" else blender).compile_scene(scene, path)


def read_scene(path: Path) -> SceneIR:
    if path.suffix == ".usda":
        from . import openusd

        return openusd.read_scene(path)
    if path.name.endswith(".model.json"):
        return rojo.read_scene(path)
    raise ValueError("Expected a generated .usda or .model.json artifact")
