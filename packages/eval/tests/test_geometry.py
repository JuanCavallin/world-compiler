import math

import pytest
from sdsl_core import parse_dsl
from sdsl_core.geometry import (
    OBB,
    find_collisions,
    from_roblox,
    from_unreal,
    obb,
    penetration,
    to_roblox,
    to_unreal,
)


def test_unit_conversions_preserve_signs_and_axis_order():
    xyz = (-1.25, 2.8, 0.42)
    assert to_unreal(xyz) == pytest.approx((-125, 280, 42))
    assert to_roblox(xyz) == pytest.approx((-1.25 / 0.28, 1.5, 10))
    assert from_unreal(to_unreal(xyz)) == pytest.approx(xyz)
    assert from_roblox(to_roblox(xyz)) == pytest.approx(xyz)


def pair(x, y=4, z=0, yaw=0):
    return parse_dsl(f"""scene: pair
bounds: [12, 10, 6]
objects:
  - box(id="a", class="crate", pos=[4,4,0], size=[2,2,2], yaw={yaw})
  - box(id="b", class="crate", pos=[{x},{y},{z}], size=[2,2,2], yaw={yaw})
""")


def test_symbolic_penetration_and_touching():
    (hit,) = find_collisions(pair(5.86))
    assert (hit.a, hit.b) == ("a", "b")
    assert hit.depth == pytest.approx(0.14)
    assert "a overlaps b by 0.14m" in str(hit)
    assert not find_collisions(pair(6))
    assert not find_collisions(pair(4, z=2))
    assert not find_collisions(pair(6.01))


def test_rotated_boxes_separate_despite_intersecting_axis_aligned_bounds():
    assert not find_collisions(pair(5.5, y=5.5, yaw=45))
    (hit,) = find_collisions(pair(5, y=5, yaw=45))
    assert hit.depth == pytest.approx(2 - math.sqrt(2))


def test_skew_edges_require_cross_product_axes():
    # All six face-normal projections overlap despite the air gap.
    ramp = OBB((0, 0, 0), (6, 1, 0.1), yaw=30, pitch=45)
    prop = OBB((0, 0, 1), (2, 0.5, 1), yaw=135)
    assert penetration(ramp, prop) == 0


def test_joins_do_not_hide_collisions_between_structural_elements():
    scene = parse_dsl("""scene: structure
bounds: [12, 10, 6]
terrain:
  - ramp(id="ramp", p0=[2,2,2], p1=[4,2,0], width=1)
  - flat(id="floor", size=[12,10], z=0)
  - flat(id="deck", size=[12,10], z=1)
architecture:
  - wall(id="end", p0=[5,6,1], p1=[10,6,1], height=3, thick=0.3)
  - wall(id="join", p0=[9,6,1], p1=[9,9,1], height=3, thick=0.3)
  - wall(id="crossing", p0=[6,4,1], p1=[6,9,1], height=3, thick=0.3)
""")
    assert [(hit.a, hit.b) for hit in find_collisions(scene)] == [
        ("ramp", "deck"),
        ("end", "crossing"),
    ]


def test_walls_terrain_and_gameplay():
    scene = parse_dsl("""scene: ramp_demo
bounds: [12, 10, 6]
terrain:
  - flat(id="floor", size=[12,10], z=0, mat="wet_asphalt")
  - ramp(id="ramp", p0=[1,2,0], p1=[5,2,3], width=2, mat="concrete")
architecture:
  - wall(id="north", p0=[0,0,0], p1=[10,0,0], height=3, thick=0.3)
  - wall(id="west", p0=[0,0,0], p1=[0,9,0], height=3, thick=0.3)
objects:
  - box(id="crate", class="crate", pos=[3,2,1], size=[1,1,1])
  - box(id="below", class="crate", pos=[4,2,0], size=[1,1,1])
gameplay:
  - trigger(id="event", pos=[3,2,1.5], size=[4,4,3], event="start")
  - spawn(id="player", pos=[3,2,1])
""")
    boxes = {item.id: obb(item) for item in scene.entities}
    assert boxes["floor"].center == (6, 5, -0.05)
    assert boxes["west"].yaw == pytest.approx(90)
    assert boxes["west"].center == pytest.approx((0, 4.5, 1.5))
    assert boxes["ramp"].size == pytest.approx((5, 2, 0.1))
    assert boxes["ramp"].corners()[1] == pytest.approx((1, 1, 0))
    assert boxes["ramp"].corners()[-1] == pytest.approx((5, 3, 3))
    assert boxes["crate"].center == (3, 2, 1.5)
    assert boxes["event"].center == (3, 2, 1.5)
    (hit,) = find_collisions(scene)
    assert {hit.a, hit.b} == {"ramp", "crate"}


def test_noncolliding_prop_is_ignored():
    scene = parse_dsl("""scene: decor
bounds: [5, 5, 5]
objects:
  - box(id="solid", class="crate", pos=[2,2,0], size=[1,1,1])
  - box(id="ghost", class="crate", pos=[2,2,0], size=[1,1,1], collision=false)
""")
    assert not find_collisions(scene)
