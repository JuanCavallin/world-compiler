from pathlib import Path

import pytest
from PIL import Image
from sdsl_core import parse_dsl
from sdsl_eval.benchmark import benchmark
from sdsl_eval.perceptual import render_ssim
from sdsl_eval.terrain import terrain_metrics

SOURCE = (Path(__file__).parents[3] / "examples/cyberpunk_alley_01.sdsl").read_text()


def test_scores(tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "a.sdsl").write_text(SOURCE)
    assert not benchmark(ref, tmp_path / "missing", tmp_path)["a.sdsl"]["valid"]
    score = benchmark(ref, ref, tmp_path)["a.sdsl"]
    assert score["valid"] and score["terrain_recall"] == score["gameplay_recall"] == 1
    assert score["slope_mae_deg"] == score["elevation_mae_m"] == 0
    assert "a.sdsl" in (tmp_path / "scores.md").read_text(encoding="utf8")
    assert (tmp_path / "scores.json").exists()


def test_terrain():
    gt = parse_dsl(SOURCE)
    pred = parse_dsl(SOURCE.split("gameplay:")[0].replace("2.5]", "3.5]"))
    scores = terrain_metrics(pred, gt)
    assert scores["gameplay_recall"] == 0
    assert scores["slope_mae_deg"] > 0
    assert scores["elevation_mae_m"] == pytest.approx(1 / 3)


def test_ssim(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (20, 20), "white").save(a)
    Image.new("RGB", (20, 20), "black").save(b)
    assert render_ssim(a, a) == pytest.approx(1)
    assert render_ssim(a, b) < 0.001
    Image.new("RGB", (20, 21)).save(b)
    with pytest.raises(ValueError):
        render_ssim(a, b)


def test_verified_artifacts(tmp_path):
    folder = tmp_path / "reference"
    folder.mkdir()
    (folder / "level.sdsl").write_text(SOURCE)
    benchmark(folder, folder, tmp_path, export=True)
    for suffix in (".usda", ".model.json", ".py"):
        assert (tmp_path / "compiled" / ("level" + suffix)).is_file()
