import json
from pathlib import Path

import pytest
from sdsl_compilers import compile_scene, read_scene
from sdsl_core import DSLError, dump_dsl, parse_dsl
from sdsl_core.geometry import find_collisions
from sdsl_eval import evaluate_scene

EXAMPLE = Path(__file__).parents[3] / "examples/terrace.sdsl"
HEADER = "scene: test\nbounds: [15,15,10]\nobjects:\n"


def test_terrace_expands_and_roundtrips(tmp_path):
    scene = parse_dsl(EXAMPLE.read_text())
    assert parse_dsl(dump_dsl(scene)) == scene
    assert not find_collisions(scene)
    steps = scene.objects[:4]
    assert [item.size[2] for item in steps] == [0.5, 1, 1.5, 2]
    assert all(item.zone == "west" for item in steps)
    assert scene.objects[4].pos == (6.5, 3, 1.8)
    assert len([x for x in scene.objects if x.class_name == "terrain_cell"]) == 5
    assert scene.objects[-1].rel == "above:span"
    for target, suffix in [("openusd", ".usda"), ("rojo", ".model.json")]:
        path = compile_scene(scene, target, tmp_path / ("scene" + suffix))
        result = evaluate_scene(read_scene(path), scene)
        assert result["iou_3d"] == pytest.approx(1)
        assert result["semantic_differences"] == []
        if target == "rojo":
            lamp = next(c for c in json.loads(path.read_text())["Children"] if c["Name"] == "lamp")
            assert lamp["Properties"]["Material"] == "Neon"
            assert not lamp["Properties"]["CanCollide"]
        else:
            assert "emissiveColor" in path.read_text()


@pytest.mark.parametrize(
    ("direction", "pos"), [("x", (6, 5, 0)), ("-x", (4, 5, 0)), ("y", (5, 6, 0)), ("-y", (5, 4, 0))]
)
def test_stair_direction(direction, pos):
    scene = parse_dsl(
        HEADER + f'  - stairs(id="s",pos=[5,5,0],step=[1,2,0.1],steps=2,direction="{direction}")'
    )
    assert scene.objects[1].pos == pos
    assert not find_collisions(scene)


@pytest.mark.parametrize(
    "call",
    [
        'stairs(id="s",pos=[1,1,0],step=[1,1,1],steps=1.5)',
        'stairs(id="s",pos=[1,1,0],step=[1,1,1],steps=true)',
        'stairs(id="s",pos=[1,1,0],step=[1,1,1],steps=257)',
        'bridge(id="b",p0=[1,1,2],p1=[1,1,2],width=1,thick=0.1)',
        'bridge(id="b",p0=[1,1,2],p1=[2,1,3],width=1,thick=0.1)',
        'heightmap(id="h",pos=[1,1,0],cell=[1,1],heights=[[1],[0,1]])',
        'heightmap(id="h",pos=[1,1,0],cell=[1,1],heights=[[0]])',
        'light(id="l",pos=[1,1,0],size=[1,1,1],style="unknown")',
    ],
)
def test_invalid_form(call):
    with pytest.raises(DSLError, match="line 4"):
        parse_dsl(HEADER + "  - " + call)


def test_expansion_preserves_later_line_numbers_and_rejects_conflicts():
    start = HEADER + '  - stairs(id="s",pos=[1,1,0],step=[1,1,1],steps=3)\n'
    with pytest.raises(DSLError, match="line 5"):
        parse_dsl(start + '  - box(id="bad")')
    with pytest.raises(DSLError, match="duplicate id"):
        parse_dsl(start + '  - light(id="s_2",pos=[1,1,3],size=[1,1,1])')
