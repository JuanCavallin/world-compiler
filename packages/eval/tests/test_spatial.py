import runpy
from pathlib import Path

import numpy as np
import pytest
from sdsl_core.geometry import find_collisions
from sdsl_eval.benchmark import verify_prediction
from sdsl_ingest.spatial import spatiallm_to_scene_ir


def test_spatial():
    scene = spatiallm_to_scene_ir("""wall_0=Wall(-5,0,0,5,0,0,4,0.2)
door_0=Door(wall_0,-3,0,1,1,2)
window_0=Window(wall_0,1,0,2,2,1)
bbox_0=Bbox(chair,0,2,0.5,0,1,1,1)
bbox_1=Bbox(table,0,2,0.5,0,1,1,1)""")
    assert len(scene.objects) == 4 and not find_collisions(scene)
    assert scene.objects[-1].rel == "inside:wall_0"
    verify_prediction(scene)
    with pytest.raises(ValueError):
        spatiallm_to_scene_ir("import os")


def test_calibrate():
    module = runpy.run_path(str(Path(__file__).parents[3] / "ml/3d-encoder/reconstruct.py"))
    rotation = module["calibration"]([0, -1, 0], 2)
    assert np.allclose(rotation @ [0, -1, 0], [0, 0, 1])
    assert np.linalg.det(rotation) == pytest.approx(1)
    with pytest.raises(ValueError):
        module["calibration"]([0, 0, 0], 1)


def test_semantics():
    from sdsl_core.geometry import OBB
    from sdsl_ingest.enrich import apply_predictions, project
    from sdsl_ingest.synthetic import generate

    corners = OBB((0, 0, 2), (1, 1, 1)).corners()
    camera = np.eye(3, 4)
    intrinsic = np.array([[30, 0, 50], [0, 30, 50], [0, 0, 1]])
    assert project(corners, camera, intrinsic, 100, 100) == (40, 40, 60, 60)
    scene = generate(1)
    updated = apply_predictions(
        scene, {"prop_0": {"tags": ["rare"], "gameplay": {"kind": "trigger", "event": "collect"}}}
    )
    assert updated.gameplay[-1].event == "collect"
    with pytest.raises(ValueError):
        apply_predictions(scene, {"prop_0": {"pos": [1, 2, 3]}})


def test_cut_openings():
    from sdsl_core.geometry import obb
    from sdsl_core.openings import cut_openings

    source = """wall_0=Wall(0,0,0,10,0,0,4,0.2)
door_0=Door(wall_0,2,0,1,1,2)
window_0=Window(wall_0,6,0,2,2,1)"""
    scene = cut_openings(spatiallm_to_scene_ir(source))
    assert len(scene.architecture) == 6 and not scene.objects
    assert sum(obb(w).size[0] * w.height for w in scene.architecture) == pytest.approx(36)
    verify_prediction(scene)
    with pytest.raises(ValueError, match="overlaps"):
        cut_openings(spatiallm_to_scene_ir(source.replace("6,0,2", "2,0,2")))
