"""Exercise run completion with a real subprocess and a temporary database."""
import asyncio
import json

import pytest

from api import run_manager


@pytest.mark.parametrize("exit_code, status", [(0, "COMPLETE"), (1, "FAILED")])
def test_run_completion(tmp_path, monkeypatch, exit_code, status):
    monkeypatch.setattr(run_manager, "DB_PATH", tmp_path / "runs.db")
    run_manager.init_db()
    project = tmp_path / "project [1]"
    project.mkdir()
    (project / "seismic__0101_1200_other_abc").mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"project_folder": str(project)}))
    run_manager.insert_run("abc", config.read_text())
    (tmp_path / "main.py").write_text(
        "import os, pathlib\n"
        "root = pathlib.Path(os.environ['GC_LOG_DIR'])\n"
        f"if {exit_code} == 0:\n"
        "    (root / 'seismic__0101_1200_abc').mkdir()\n"
        f"raise SystemExit({exit_code})\n"
    )

    asyncio.run(run_manager.launch_run("abc", str(config), tmp_path))

    row = run_manager.get_run("abc")
    assert row["status"] == status
    assert row["ended_at"]
    expected = project if exit_code else project / "seismic__0101_1200_abc"
    assert row["output_folder"] == str(expected)
    assert "abc" not in run_manager._processes


@pytest.mark.parametrize("contents", ["{", "{}", "null"])
def test_missing_folder_does_not_prevent_failure_status(tmp_path, monkeypatch, contents):
    monkeypatch.setattr(run_manager, "DB_PATH", tmp_path / "runs.db")
    run_manager.init_db()
    config = tmp_path / "config.json"
    config.write_text(contents)
    run_manager.insert_run("bad", contents)
    (tmp_path / "main.py").write_text("raise SystemExit(1)\n")

    asyncio.run(run_manager.launch_run("bad", str(config), tmp_path))

    row = run_manager.get_run("bad")
    assert row["status"] == "FAILED"
    assert row["ended_at"]
    assert row["output_folder"] is None
