import numpy as np
import pytest
from sdsl_compilers import blender
from sdsl_core.geometry import find_collisions
from sdsl_ingest.synthetic import export, generate, sample


def test_courses():
    for seed in range(20):
        scene = generate(seed)
        assert not find_collisions(scene)
        assert scene.gameplay and scene.architecture and scene.objects
    assert generate(0) == generate(0) != generate(1)
    cloud = sample(scene, 100, 20)
    assert cloud.shape == (100, 3)
    assert np.array_equal(cloud, sample(scene, 100, 20))


def test_failure_leaves_no_shard(tmp_path, monkeypatch):
    def failed(*args):
        raise RuntimeError("failed")

    monkeypatch.setattr(blender, "render_canonical_views", failed)
    with pytest.raises(RuntimeError, match="failed"):
        export(1, tmp_path, 50)
    assert not list(tmp_path.iterdir())


def test_augmentation():
    from sdsl_ingest.sharegpt import quarter_turn

    scene = generate(1)
    points = sample(scene, 64, 1)
    original = scene
    for _ in range(4):
        scene, points = quarter_turn(scene, points)
        assert not find_collisions(scene)
    assert scene == original
    np.testing.assert_allclose(points, sample(scene, 64, 1), atol=1e-12)
