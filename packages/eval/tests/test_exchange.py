import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from sdsl_compilers import openusd, rojo
from sdsl_core import parse_dsl
from sdsl_eval import evaluate_scene

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = (ROOT / "examples/cyberpunk_alley_01.sdsl").read_text(encoding="utf-8")


@pytest.mark.parametrize(("backend", "name"), [(openusd, "world.usda"), (rojo, "world.model.json")])
@pytest.mark.parametrize(
    "source",
    [
        SAMPLE,
        """scene: rotations
bounds: [20,20,20]
terrain:
  - ramp(id="r", p0=[9,11,6], p1=[5,4,3], width=2)
architecture:
  - wall(id="w", p0=[1,2,1], p1=[4,3,1], height=2, thick=0.2)
objects:
  - box(id="c", class="crate", pos=[6,7,1], size=[4,2,1], yaw=-35, collision=false, tags=["climbable"], state="open")
gameplay:
  - spawn(id="s", pos=[4,5,6], yaw=90)
  - trigger(id="t", pos=[1,1,1], size=[1,1,1], event="enter", yaw=22.5)
""",
    ],
)
def test_round_trip_and_determinism(backend, name, source, tmp_path):
    scene = parse_dsl(source)
    path = backend.compile_scene(scene, tmp_path / name)
    original = path.read_bytes()
    assert backend.compile_scene(scene, path).read_bytes() == original
    recovered = backend.read_scene(path)
    scores = evaluate_scene(recovered, scene)
    assert min(scores["iou_by_id"].values()) >= 0.99
    assert scores["relation_accuracy"] == 1
    assert recovered == scene


def test_usd_geometry_and_readback_of_edited_transform(tmp_path):
    path = openusd.compile_scene(parse_dsl(SAMPLE), tmp_path / "alley.usda")
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 0.01
    prim = stage.GetPrimAtPath("/World/Geometry/vending_01")
    assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    transform = prim.GetAttribute("xformOp:translate")
    assert tuple(transform.Get()) == pytest.approx((420, 60, 105))
    transform.Set((510, 90, 105))
    stage.GetRootLayer().Save()
    assert openusd.read_scene(path).objects[0].pos == (5.1, 0.9, 0)


def test_rojo_properties_and_readback_of_edited_transform(tmp_path):
    path = rojo.compile_scene(parse_dsl(SAMPLE), tmp_path / "alley.model.json")
    model = json.loads(path.read_text(encoding="utf-8"))
    parts = {p["Name"]: p for p in model["Children"]}
    assert parts["player_start"]["ClassName"] == "SpawnLocation"
    trigger = parts["alley_ambush"]["Properties"]
    assert not trigger["CanCollide"] and trigger["CanTouch"]
    assert trigger["Attributes"]["event"] == {"String": "spawn_wave_01"}
    prop = parts["vending_01"]["Properties"]
    assert prop["Anchored"] and prop["CanCollide"]
    assert prop["Size"] == pytest.approx((1.2 / 0.28, 2.1 / 0.28, 0.8 / 0.28))
    prop["CFrame"][0] += 2
    path.write_text(json.dumps(model), encoding="utf-8")
    assert rojo.read_scene(path).objects[0].pos == (4.76, 0.6, 0)


@pytest.mark.rojo
def test_rojo_builds_real_model_with_uphill_ramp(tmp_path, monkeypatch):
    exe = os.environ.get("ROJO_BIN") or shutil.which("rojo") or ROOT / "refs/rojo/rojo.exe"
    if not Path(exe).is_file():
        pytest.skip("Set ROJO_BIN or add rojo to PATH for the integration test")
    monkeypatch.setenv("ROJO_BIN", str(exe))
    target = rojo.compile_rbxmx(parse_dsl(SAMPLE), tmp_path / "alley.rbxmx")
    xml = ET.parse(target)
    parts = {p.findtext("string[@name='Name']"): p for p in xml.iter("Properties")}
    assert "cyberpunk_alley_01" in parts
    matrix = parts["ramp_01"].find("CoordinateFrame[@name='CFrame']")
    # Column zero is local +X. In the engine this must point upward on +Y.
    assert float(matrix.findtext("R10")) == pytest.approx(2.5 / (4**2 + 2.5**2) ** 0.5)
    assert parts["alley_ambush"].findtext("bool[@name='CanCollide']") == "false"


def test_missing_rojo_keeps_previous_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("ROJO_BIN", str(tmp_path / "missing"))
    target = tmp_path / "alley.rbxmx"
    target.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="ROJO_BIN"):
        rojo.compile_rbxmx(parse_dsl(SAMPLE), target)
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize(
    ("backend", "name", "contents"),
    [(openusd, "bad.usda", "not USD"), (rojo, "bad.model.json", '{"ClassName":"Model"}')],
)
def test_invalid_artifact_has_context(backend, name, contents, tmp_path):
    path = tmp_path / name
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        backend.read_scene(path)
