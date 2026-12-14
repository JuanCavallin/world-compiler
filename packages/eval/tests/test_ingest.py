import json
from pathlib import Path

import pytest
from pxr import Usd, UsdGeom
from sdsl_compilers import compile_scene
from sdsl_core import dump_dsl, parse_dsl
from sdsl_ingest import ingest_rojo, ingest_usd

SAMPLE = Path(__file__).parents[3] / "examples/cyberpunk_alley_01.sdsl"


@pytest.mark.parametrize(
    "target,suffix,reader", [("openusd", ".usda", ingest_usd), ("rojo", ".model.json", ingest_rojo)]
)
def test_roundtrip(tmp_path, target, suffix, reader):
    scene = parse_dsl(SAMPLE.read_text())
    assert reader(compile_scene(scene, target, tmp_path / ("sample" + suffix))) == scene


@pytest.mark.parametrize("suffix", ["usda", "usdc"])
def test_external_stage(tmp_path, suffix):
    path = tmp_path / f"level.{suffix}"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    parent = UsdGeom.Xform.Define(stage, "/Root")
    parent.AddTranslateOp().Set((-30, 0, 0))
    cube = UsdGeom.Cube.Define(stage, "/Root/Wall")
    cube.AddScaleOp().Set((3, 1.5, 0.1))
    stage.GetRootLayer().Save()
    scene = ingest_usd(path)
    (wall,) = scene.architecture
    assert (wall.height, wall.thick) == (3, 0.2)
    assert parse_dsl(dump_dsl(scene)) == scene


def test_tree(tmp_path):
    path = tmp_path / "tree.model.json"
    part = {
        "Name": "1 spawn",
        "ClassName": "SpawnLocation",
        "Properties": {"Tags": ["team red"], "Attributes": {"style": {"String": "rust"}}},
    }
    path.write_text(
        json.dumps(
            {"ClassName": "Model", "Children": [{"ClassName": "Folder", "Children": [part, part]}]}
        )
    )
    one, two = ingest_rojo(path).gameplay
    assert one.id != two.id and one.tags == ("team_red",) and one.style == "rust"


def test_xml(tmp_path):
    path = tmp_path / "level.rbxmx"
    path.write_text(
        '<roblox><Item class="Model"><Item class="Part"><Properties><Vector3 name="size"><X>4</X><Y>3</Y><Z>2</Z></Vector3></Properties></Item></Item></roblox>'
    )
    assert ingest_rojo(path).objects[0].size == (1.12, 0.56, 0.84)


@pytest.mark.blender
def test_blend(tmp_path):
    import subprocess

    from sdsl_compilers.blender import find_blender
    from sdsl_ingest import ingest_blender

    if not (exe := find_blender()):
        pytest.skip("Blender unavailable")
    path = tmp_path / "test.blend"
    subprocess.run(
        [
            exe,
            "--background",
            "--factory-startup",
            "--python-expr",
            f"import bpy; bpy.ops.wm.save_as_mainfile(filepath={str(path)!r})",
        ],
        check=True,
    )
    scene = ingest_blender(path, tmp_path / "refs")
    assert scene.objects[0].size == (2, 2, 2)
    assert len(list((tmp_path / "refs").glob("*.png"))) == 6


def test_catalog_overrides(tmp_path):
    from pxr import UsdShade
    from sdsl_compilers.registry import appearance
    from sdsl_ingest.synthetic import generate

    scene = generate(0)
    barrel = scene.objects[0].model_copy(update={"class_name": "barrel"})
    assert appearance(barrel).mesh.endswith(".glb")
    platform = scene.objects[1].model_copy(update={"mat": "grid"})
    scene = scene.model_copy(update={"objects": (barrel, platform)})
    model = compile_scene(scene, "rojo", tmp_path / "course.model.json")
    parts = {part["Name"]: part["Properties"] for part in json.loads(model.read_text())["Children"]}
    assert parts[barrel.id]["Material"] == "Metal"
    stage = Usd.Stage.Open(str(compile_scene(scene, "openusd", tmp_path / "course.usda")))
    prim = stage.GetPrimAtPath("/World/Geometry/" + platform.id)
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    assert (
        material.GetPrim().GetAttribute("unrealMaterial").Get()
        == appearance(platform).unreal_material
    )


def test_rotated_object_does_not_displace_floor():
    from sdsl_core.geometry import OBB
    from sdsl_ingest.geometry import assemble

    scene = assemble(
        "room",
        [
            ("floor", OBB((5, 5, -0.05), (10, 10, 0.1)), {}),
            ("prop", OBB((2, 3, 1), (1, 2, 2), 25), {}),
        ],
    )
    assert scene.terrain[0].kind == "flat"
    assert scene.objects[0].pos == (2, 3, 0.1)
