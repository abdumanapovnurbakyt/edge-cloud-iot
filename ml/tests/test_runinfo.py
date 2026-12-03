import json

from dfire import runinfo


def test_write_run_info_keeps_the_git_state_taken_at_the_start(tmp_path):
    start = {"commit": "0123abc", "dirty": False}
    runinfo.write_run_info(tmp_path / "run-info.json", git=start, step="train", seed=42)
    info = json.loads((tmp_path / "run-info.json").read_text(encoding="utf-8"))
    assert info["git"] == start
    assert info["step"] == "train" and info["seed"] == 42


def test_write_run_info_reads_the_git_state_by_default(tmp_path):
    info = runinfo.write_run_info(tmp_path / "run-info.json", step="evaluate")
    assert set(info["git"]) == {"commit", "dirty"}
