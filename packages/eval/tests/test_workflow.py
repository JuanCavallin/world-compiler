from pathlib import Path

import pytest

from sdsl_core import dump_dsl, parse_dsl
from sdsl_core.workflow import check_scene, select_zone, validate_dsl

ALLEY = (Path(__file__).parents[3] / "examples/cyberpunk_alley_01.sdsl").read_text()


def test_feedback_loop():
    draft = Path(__file__).parents[3] / "examples/cyberpunk_alley_01.draft.sdsl"
    (hit,) = validate_dsl(draft.read_text())["collisions"]
    assert (hit["a"], hit["b"]) == ("w1", "dumpster_01")
    assert hit["depth_m"] == pytest.approx(0.034492031)
    invalid = ALLEY.replace("against:w1", "against:bad")
    assert "dangling" in validate_dsl(invalid)["errors"][0]
    blocked = ALLEY.replace("7.5, 1.0", "4.5, 1.0")
    first = validate_dsl(blocked)
    assert not first["valid"]
    assert "vending_01 overlaps dumpster_01" in first["collisions"][0]["message"]
    with pytest.raises(ValueError, match="overlaps"):
        check_scene(parse_dsl(blocked))
    assert validate_dsl(ALLEY) == {
        "valid": True,
        "scene_id": "cyberpunk_alley_01",
        "entity_count": 8,
        "errors": [],
        "collisions": [],
    }


def test_zone_includes_descendants_and_transitive_references():
    edited = ALLEY.replace("yaw=5", 'yaw=5, zone="district/alley/west"')
    scene = parse_dsl(edited)
    result = select_zone(scene, "district/alley")
    assert [item.id for item in result.entities] == ["w1", "vending_01", "dumpster_01"]
    assert parse_dsl(dump_dsl(result)) == result
    assert select_zone(scene, "*") == scene
    assert select_zone(scene, "objects") == result
    with pytest.raises(ValueError, match="unknown zone"):
        select_zone(scene, "district/all")


def test_zone_handles_cycles():
    edited = ALLEY.replace("against:w1", "next_to:dumpster_01").replace(
        "yaw=5", 'yaw=5, zone="west"'
    )
    assert len(select_zone(parse_dsl(edited), "west").entities) == 2
