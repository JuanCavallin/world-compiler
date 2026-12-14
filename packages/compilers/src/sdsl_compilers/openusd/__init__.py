"""OpenUSD stage for Unreal, with Z-up centimetres and USD Preview Surface materials."""

from pathlib import Path

from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from sdsl_core.geometry import from_unreal, obb, to_unreal
from sdsl_core.models import SceneIR

from .._exchange import header, recover_entity, recover_scene, semantics
from ..registry import appearance


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _material(stage, path, color, look):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(look.roughness)
    if look.emission:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color * look.emission)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if look.unreal_material:
        material.GetPrim().CreateAttribute("unrealMaterial", Sdf.ValueTypeNames.String).Set(
            look.unreal_material
        )
    return material


def compile_scene(scene: SceneIR, path: Path) -> Path:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.SetCustomDataByKey("sdsl", header(scene))
    UsdGeom.Scope.Define(stage, "/World/Geometry")
    UsdGeom.Scope.Define(stage, "/World/Looks")
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*scene.lighting.sun_dir))
    sun.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    sun.CreateIntensityAttr(3.0)

    materials = {}
    for entity in scene.entities:
        box = obb(entity)
        cube = UsdGeom.Cube.Define(stage, "/World/Geometry/" + entity.id)
        cube.AddTranslateOp().Set(Gf.Vec3d(*to_unreal(box.center)))
        cube.AddRotateXYZOp(UsdGeom.XformOp.PrecisionDouble).Set((0, -box.pitch, box.yaw))
        # Use the native two-unit cube so its default local extent stays correct.
        cube.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*to_unreal(box.size)) / 2)
        if entity.kind in ("spawn", "trigger"):
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
        prim = cube.GetPrim()
        prim.SetCustomDataByKey("sdsl", {**semantics(entity), "tags": Vt.StringArray(entity.tags)})
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(entity.collision)
        look = appearance(entity)
        color = Gf.Vec3f(*map(_linear, look.color))
        cube.CreateDisplayColorAttr([color])
        key = (look.color, look.roughness, look.emission, look.unreal_material)
        if key not in materials:
            materials[key] = _material(stage, "/World/Looks/" + entity.id, color, look)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[key])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stage.GetRootLayer().ExportToString(), encoding="utf-8", newline="\n")
    return path


def _read_stage(stage: Usd.Stage) -> SceneIR:
    if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 0.01:
        raise ValueError("Expected Z-up centimetres in SDSL stage")
    geometry = stage.GetPrimAtPath("/World/Geometry")
    if not stage.GetDefaultPrim() or not geometry:
        raise ValueError("Expected a default prim and /World/Geometry")
    entities = []
    cache = UsdGeom.XformCache()
    for prim in geometry.GetChildren():
        if not prim.IsA(UsdGeom.Cube):
            raise ValueError(f"{prim.GetPath()}: expected a cube")
        matrix = cache.GetLocalToWorldTransform(prim)
        # USD uses row vectors. Each of the first three rows is a scaled local axis.
        basis = [matrix.GetRow3(i) for i in range(3)]
        side = UsdGeom.Cube(prim).GetSizeAttr().Get()
        size = from_unreal(tuple(v.GetLength() * side for v in basis))
        center = from_unreal(matrix.ExtractTranslation())
        axes = tuple(tuple(v.GetNormalized()) for v in basis)
        attrs = prim.GetCustomDataByKey("sdsl")
        if not attrs:
            raise ValueError(f"{prim.GetPath()}: missing SDSL metadata")
        attrs["tags"] = list(attrs["tags"])
        attrs["collision"] = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        entities.append(recover_entity(prim.GetName(), attrs, center, size, axes))
    return recover_scene(stage.GetDefaultPrim().GetCustomDataByKey("sdsl"), entities)


def read_scene(path: Path) -> SceneIR:
    """Measure world-space transforms in a generated stage, including parent edits."""
    try:
        return _read_stage(Usd.Stage.Open(str(path)))
    except (
        Tf.ErrorException,
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        RuntimeError,
    ) as exc:
        raise ValueError(f"Invalid SDSL USD stage {path}: {exc}") from exc
