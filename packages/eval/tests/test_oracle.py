import json
from pathlib import Path

import pytest
from sdsl_eval.oracle import corpus, log_session, preferences, reward

TEXT = (Path(__file__).parents[3] / "examples/cyberpunk_alley_01.sdsl").read_text()


def test_verified_logs(tmp_path):
    log = tmp_path / "events.jsonl"
    with pytest.raises(ValueError):
        log_session(log, "test", "invalid")
    assert not log.exists()
    log_session(log, "alley", TEXT)
    assert list(corpus(tmp_path, [log])) == [json.loads(log.read_text())]


def test_dpo_and_rewards():
    pairs = {row["category"]: row for row in preferences(TEXT)}
    assert set(pairs) == {"syntax", "bounds", "penetration", "relation", "floating"}
    assert reward(TEXT, TEXT) == pytest.approx(1)
    assert reward(pairs["syntax"]["rejected"], TEXT) == 0
    assert 0 < reward(pairs["penetration"]["rejected"], TEXT) < 0.2


def test_entry_points(tmp_path, monkeypatch):
    from sdsl_cli import main
    from sdsl_mcp import compile_dsl

    source = tmp_path / "test.sdsl"
    source.write_text(TEXT)
    path = tmp_path / "pairs.jsonl"
    assert (
        main(
            [
                "verify",
                str(source),
                "-o",
                str(tmp_path),
                "--trajectory",
                str(path),
                "--prompt",
                "create",
            ]
        )
        == 0
    )
    monkeypatch.setenv("SDSL_TRAJECTORY_LOG", str(path))
    monkeypatch.setenv("SDSL_OUTPUT_DIR", str(tmp_path))
    compile_dsl(TEXT, "rojo", prompt="revise")
    assert [
        json.loads(line)["messages"][0]["content"] for line in path.read_text().splitlines()
    ] == ["create", "revise"]
