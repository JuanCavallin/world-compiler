import ast
from pathlib import Path

import pytest
from PIL import Image
from sdsl_compilers.blender import (
    compile_scene,
    find_blender,
    render_canonical_views,
    render_view,
)
from sdsl_core import parse_dsl


@pytest.fixture
def alley():
    source = Path(__file__).resolve().parents[3] / "examples/cyberpunk_alley_01.sdsl"
    return parse_dsl(source.read_text(encoding="utf-8"))


def test_blender_script_is_standalone_and_deterministic(alley, tmp_path):
    source = compile_scene(alley, tmp_path / "scene.py").read_bytes()
    assert source == compile_scene(alley, tmp_path / "other/out.py").read_bytes()
    ast.parse(source)
    assert b"import bpy" in source
    assert b"sdsl_core" not in source
    assert all(item.id.encode() in source for item in alley.entities)


@pytest.mark.parametrize(
    ("pos", "mode"),
    [((0, 0, 0), "som"), ((0, float("inf"), 1), "rgb"), ((1, 2), "rgb"), ((1, 2, 3), "bad")],
)
def test_invalid_probe_rejected_before_launch(alley, tmp_path, pos, mode):
    with pytest.raises(ValueError):
        render_view(alley, tmp_path, pos, (0, 0, 0), mode)


requires_blender = pytest.mark.skipif(not find_blender(), reason="Blender is not installed")


@pytest.mark.blender
@requires_blender
def test_headless_canonical_views(alley, tmp_path):
    paths = render_canonical_views(alley, tmp_path)
    assert [p.stem for p in paths] == ["top", "front", "side", "corner_1", "corner_2", "corner_3"]
    assert len({p.read_bytes() for p in paths}) == 6
    for path in paths:
        with Image.open(path) as image:
            assert image.format == "PNG"
            # Each SoM label has an opaque dark backing, even for occluded objects.
            colors = image.convert("RGB").getcolors(image.width * image.height)
            assert any(count > 5000 and color == (10, 20, 35) for count, color in colors)


@pytest.mark.blender
@requires_blender
@pytest.mark.parametrize("mode", ["rgb", "som", "depth", "wireframe"])
def test_camera_probe(alley, tmp_path, mode):
    path = render_view(alley, tmp_path, (1, 6, 2), (5, 1, 1), mode)
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.convert("L").getextrema()[0] < image.convert("L").getextrema()[1]
        if mode == "depth":
            r, g, b = image.convert("RGB").split()
            assert r.tobytes() == g.tobytes() == b.tobytes()
