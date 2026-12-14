import json
from pathlib import Path

import pytest
from sdsl_cli import main

SAMPLE = Path(__file__).parents[3] / "examples/cyberpunk_alley_01.sdsl"


def test_invalid_input_gives_diagnostics_and_no_artifact(tmp_path, capsys):
    draft = str(SAMPLE.with_suffix(".draft.sdsl"))
    assert main(["validate", draft]) == 1
    assert json.loads(capsys.readouterr().out)["collisions"][0]["a"] == "w1"
    path = tmp_path / "draft.usda"
    assert main(["compile", draft, "-t", "openusd", "-o", str(path)]) == 1
    assert "overlaps" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize(
    "target,suffix", [("rojo", ".model.json"), ("blender", ".py"), ("openusd", ".usda")]
)
def test_cli_compilation(target, suffix, tmp_path, capsys):
    path = tmp_path / ("out" + suffix)
    assert main(["compile", str(SAMPLE), "--target", target, "-o", str(path)]) == 0
    assert path.is_file()
    assert json.loads(capsys.readouterr().out)["path"] == str(path)


def test_verify_round_trip_and_detect_edits(tmp_path, capsys):
    assert main(["verify", str(SAMPLE), "-o", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"]
    for target in ("openusd", "rojo"):
        assert report[target]["iou_3d"] == pytest.approx(1)
        assert report[target]["collision_count"] == 0
        assert report[target]["relation_accuracy"] == 1
    path = tmp_path / "cyberpunk_alley_01.model.json"
    model = json.loads(path.read_text())
    model["Children"][-1]["Properties"]["CFrame"][0] += 2
    path.write_text(json.dumps(model))
    assert main(["verify", str(SAMPLE), "--artifact", str(path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["rojo"]["iou_by_id"]["alley_ambush"] < 0.99
    assert not report["valid"]


def test_verify_catches_semantic_edits_with_perfect_iou(tmp_path, capsys):
    path = tmp_path / "alley.model.json"
    assert main(["compile", str(SAMPLE), "-t", "rojo", "-o", str(path)]) == 0
    capsys.readouterr()
    model = json.loads(path.read_text())
    parts = {p["Name"]: p["Properties"] for p in model["Children"]}
    parts["alley_ambush"]["Attributes"]["event"]["String"] = "other_event"
    parts["dumpster_01"]["CanCollide"] = False
    parts["player_start"]["CFrame"][3:] = [-1, 0, 0, 0, 1, 0, 0, 0, -1]
    path.write_text(json.dumps(model))
    assert main(["verify", str(SAMPLE), "--artifact", str(path)]) == 1
    scores = json.loads(capsys.readouterr().out)["rojo"]
    assert scores["iou_3d"] == pytest.approx(1)
    assert set(scores["semantic_differences"]) == {
        "alley_ambush.event",
        "dumpster_01.collision",
        "player_start.yaw",
    }
