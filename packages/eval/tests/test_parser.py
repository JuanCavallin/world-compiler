from pathlib import Path

import pytest
from sdsl_core import DSLError, SceneIR, dump_dsl, parse_dsl

ALLEY = (Path(__file__).parents[3] / "examples/cyberpunk_alley_01.sdsl").read_text()
SMALL = """scene: two
bounds: [6,6,3]
objects:
  - box(id="a", class="crate", pos=[1.235,2,0], size=[1,1,2], tags=["climbable"])
  - box(id="b", class="crate", pos=[3,2,0], size=[1,1,1], rel="next_to:a")
"""


def test_alley_and_canonical_text():
    scene = parse_dsl(ALLEY)
    assert isinstance(scene, SceneIR)
    assert scene.scene == "cyberpunk_alley_01"
    assert len(scene.entities) == 8
    assert scene.objects[0].class_name == "vending_machine"
    assert scene.gameplay[-1].event == "spawn_wave_01"
    assert scene.terrain[1].p1 == (18, 2, 2.5)
    canonical = dump_dsl(scene)
    assert 'class="vending_machine"' in canonical
    assert parse_dsl(canonical) == scene
    assert dump_dsl(parse_dsl(canonical)) == canonical


def test_quantize_and_quoted_values():
    scene = parse_dsl(SMALL.replace('"climbable"', '"climbable", "destructible"'))
    assert scene.objects[0].pos == (1.24, 2, 0)
    assert scene.objects[0].tags == ("climbable", "destructible")
    assert parse_dsl(dump_dsl(scene)) == scene


def test_yaml_and_call_escaping():
    text = SMALL.replace(
        "objects:", 'lighting: {mood: "夜🌃", sun_dir: [0.00000000005, 0, 1]}\nobjects:'
    )
    scene = parse_dsl(text.replace("crate", r"sign\u003a shop \u0023 4"))
    assert scene.objects[0].class_name == "sign: shop # 4"
    assert parse_dsl(dump_dsl(scene)) == scene


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('id="b"', 'id="a"', "duplicate"),
        ("next_to:a", "against:lost", "lost"),
        ("next_to:a", "against:b", "self"),
        ("next_to:a", "missing_colon", "rel"),
        ("[3,2,0]", "[6,2,0]", "bounds"),
        ("[3,2,0]", "[0.6,2,0], yaw=45", "bounds"),
        ("[3,2,0]", "[3,2,2.01]", "bounds"),
        ("[3,2,0]", "[-1,2,0]", "bounds"),
        ("[3,2,0]", "[3,2]", "pos"),
        ("[1,1,1]", "[1,0,1]", "size"),
        ("[1,1,1]", "[1,true,1]", "size"),
        ("[1,1,1]", '[1,"1",1]', "size"),
        ("[1,1,1]", "[1,1,1e999]", "size"),
        ('id="b"', 'id="b", id="c"', "duplicate"),
        ('id="b"', 'id="b", extra=42', "extra"),
        ('id="b"', 'id="b", kind="box"', "kind"),
        ('id="b"', "id=eval(42)", "line"),
        ("box(", "wall(", "objects"),
        ("objects:", "objects: []\nobjects:", "duplicate"),
        ("objects:", "unexpected: 1\nobjects:", "unexpected"),
        ("scene: two", "scene: ../two", "scene"),
        ("[6,6,3]", "[6,6", "line"),
    ],
)
def test_invalid_scene(old, new, message):
    with pytest.raises(DSLError, match=message):
        parse_dsl(SMALL.replace(old, new))


@pytest.mark.parametrize(
    "bad",
    [
        ALLEY.replace("18.0, 2.0, 2.5", "14.0, 2.0, 2.5"),
        ALLEY.replace("width=3.0", "width=6.0"),
        ALLEY.replace("height=8.0", "height=8.01"),
        ALLEY.replace("10.0, 6.0, 1.5", "10.0, 6.0, 1.49"),
        ALLEY.replace("fog: 0.15", "fog: 1.1"),
        ALLEY.replace("[-0.4, 0.2, -0.9]", "[0,0,0]"),
        "scene: a\nbounds: &loop [*loop,1,1]",
        "scene: a\nbounds: !!python/tuple [4,4,4]",
        "scene: !!bool abc\nbounds: [4,4,4]",
        "scene: !!timestamp wrong\nbounds: [4,4,4]",
        "scene: a\nbounds: !!set [4,4,4]",
    ],
)
def test_invalid_alley_or_yaml(bad):
    with pytest.raises(DSLError):
        parse_dsl(bad)
