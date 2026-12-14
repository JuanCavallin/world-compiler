import math

import pytest

from sdsl_core import parse_dsl
from sdsl_core.geometry import OBB
from sdsl_eval import evaluate_scene, obb_iou


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        (OBB((0, 0, 0), (2, 2, 2)), 1),
        (OBB((0, 0, 2), (2, 2, 2)), 0),
        (OBB((0, 0, 1), (2, 2, 2)), 1 / 3),
        (OBB((1, 1, 1), (2, 2, 2)), 1 / 15),
        (OBB((0, 0, 0), (1, 1, 1), yaw=30, pitch=60), 1 / 8),
        (OBB((0, 0, 0), (2, 2, 2), yaw=45), 1 / math.sqrt(2)),
        (OBB((0, 0, 0), (2, 2, 2), pitch=-45), 1 / math.sqrt(2)),
    ],
)
def test_iou_uses_oriented_volume(second, expected):
    first = OBB((0, 0, 0), (2, 2, 2))
    assert obb_iou(first, second) == pytest.approx(expected)
    assert obb_iou(second, first) == pytest.approx(expected)


def test_pitched_ramp_self_iou():
    box = OBB((10, 10, 3.2), (5.17, 2, 0.1), yaw=38.2, pitch=17.32)
    assert obb_iou(box, box) == pytest.approx(1)


def test_scene_metrics_match_by_id_and_penalize_missing_entities():
    source = """scene: metrics
bounds: [8, 8, 8]
objects:
  - box(id="a", class="crate", pos=[2,2,0], size=[2,2,2])
  - box(id="b", class="crate", pos=[4,2,0], size=[2,2,2], rel="next_to:a")
"""
    gt = parse_dsl(source)
    assert evaluate_scene(gt, gt)["relation_accuracy"] == 1
    missing = parse_dsl(source.split('  - box(id="b"')[0])
    for pred, ref in [(gt, missing), (missing, gt)]:
        report = evaluate_scene(pred, ref)
        assert report["iou_3d"] == pytest.approx(0.5)
        assert report["iou_by_id"] == {"a": 1, "b": 0}
        assert report["relation_accuracy"] == 0
    changed = parse_dsl(source.replace("4,2,0", "3,2,0").replace("next_to", "against"))
    report = evaluate_scene(changed, gt)
    assert report["iou_3d"] == pytest.approx(2 / 3)
    assert report["collision_count"] == 1
    assert report["relation_accuracy"] == 0
