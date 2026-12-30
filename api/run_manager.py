"""SQLite CRUD, subprocess management, and SSE log streaming for simulation runs.

NOTE: This module uses a module-level `_processes` dict to track live subprocesses.
Multi-worker deployments (workers > 1) would split this registry across OS processes,
breaking DELETE /api/runs/{id} and SSE log streaming for cross-worker runs.
Always run with workers=1.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sqlite3
from pathlib import Path
from typing import AsyncGenerator

# DB_PATH is module-level so tests can monkeypatch it.
DB_PATH: Path = Path(__file__).parent.parent / "runs.db"

# In-memory registry of live subprocesses (run_id → Process).
# Must remain a single-worker deployment — see module docstring.
_processes: dict[str, asyncio.subprocess.Process] = {}

# Heartbeat interval for SSE streams (seconds)
HEARTBEAT_INTERVAL = 15

# num_runs is always 1 per submission — not user-configurable
NUM_RUNS = 1


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the runs table if it doesn't already exist."""
    conn = _connect()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id       TEXT PRIMARY KEY,
            status       TEXT NOT NULL,
            config_json  TEXT,
            started_at   TEXT,
            ended_at     TEXT,
            output_folder TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def mark_orphans_failed() -> None:
    """Mark any RUNNING rows as FAILED (called on app startup to clean up orphans)."""
    conn = _connect()
    conn.execute(
        "UPDATE runs SET status='FAILED', ended_at=datetime('now') WHERE status='RUNNING'"
    )
    conn.commit()
    conn.close()


def insert_run(run_id: str, config_json: str) -> None:
    conn = _connect()
    conn.execute(
        "INSERT INTO runs (run_id, status, config_json, started_at) VALUES (?, 'RUNNING', ?, datetime('now'))",
        (run_id, config_json),
    )
    conn.commit()
    conn.close()


def get_run(run_id: str) -> dict | None:
    conn = _connect()
    row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    conn.close()
    if row is None:
        return None
    return dict(row)


def list_runs() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM runs ORDER BY started_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _update_status(run_id: str, status: str, output_folder: str | None = None) -> None:
    conn = _connect()
    if status in ("COMPLETE", "FAILED"):
        if output_folder is not None:
            conn.execute(
                "UPDATE runs SET status=?, ended_at=datetime('now'), output_folder=? WHERE run_id=?",
                (status, output_folder, run_id),
            )
        else:
            conn.execute(
                "UPDATE runs SET status=?, ended_at=datetime('now') WHERE run_id=?",
                (status, run_id),
            )
    else:
        conn.execute("UPDATE runs SET status=? WHERE run_id=?", (status, run_id))
    conn.commit()
    conn.close()


async def launch_run(run_id: str, config_json_path: str, repo_root: Path) -> None:
    """Launch the Synthoseis simulation as an async subprocess.

    Args:
        run_id: Unique identifier for this run (also passed as --run_id).
        config_json_path: Absolute path to the written config JSON file.
        repo_root: Repository root — used as cwd so `python main.py` resolves.
    """
    try:
        config = json.loads(Path(config_json_path).read_text())
        project_folder = config.get("project_folder") if isinstance(config, dict) else None
        if not isinstance(project_folder, str) or not project_folder:
            project_folder = None
    except (OSError, ValueError):
        project_folder = None

    process = await asyncio.create_subprocess_exec(
        "python",
        "main.py",
        "--config",
        str(config_json_path),
        "--run_id",
        run_id,
        cwd=str(repo_root),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env={
            **os.environ,
            # log.py falls back to /scratch when GC_LOG_DIR is unset, which is
            # read-only on macOS. Point it at the project folder instead so the
            # geocrawler.log file lands alongside the run output.
            "GC_LOG_DIR": project_folder or str(repo_root),
        },
    )
    _processes[run_id] = process

    # Wait for the process and update status + output_folder on completion
    return_code = await process.wait()
    _processes.pop(run_id, None)
    final_status = "COMPLETE" if return_code == 0 else "FAILED"

    # Resolve the actual seismic__ subfolder created by Parameters.py.
    # Parameters.py names it  seismic__{MMDD}_{HHMM}_{run_id}  but we don't
    # know the datestamp ahead of time, so we scan now that the run is done.
    resolved_folder = project_folder
    if project_folder and run_id:
        try:
            pattern = re.compile(r"seismic__(?:\d{8}|\d{4}_\d{4})_" + re.escape(run_id))
            matches = (
                path for path in Path(project_folder).expanduser().iterdir()
                if pattern.fullmatch(path.name) and path.is_dir()
            )
            latest = max(matches, key=lambda path: path.stat().st_mtime, default=None)
            if latest is not None:
                resolved_folder = str(latest)
        except (OSError, RuntimeError):
            # Output discovery is optional. Always persist the process exit status.
            pass

    _update_status(run_id, final_status, output_folder=resolved_folder)


async def stream_logs(run_id: str) -> AsyncGenerator[str, None]:
    """Async generator that yields SSE-formatted strings for a run's stdout.

    Sends a heartbeat comment every HEARTBEAT_INTERVAL seconds while waiting
    for the next line of output.
    """
    process = _processes.get(run_id)

    if process is None or process.stdout is None:
        # Process already finished or was never started — emit a quick status
        run = get_run(run_id)
        final_status = run["status"] if run else "FAILED"
        yield f"event: status\ndata: {final_status}\n\n"
        return

    async def _read_line() -> bytes | None:
        try:
            return await asyncio.wait_for(
                process.stdout.readline(), timeout=HEARTBEAT_INTERVAL
            )
        except asyncio.TimeoutError:
            return None

    while True:
        line = await _read_line()
        if line is None:
            # Timeout — send heartbeat
            yield ": heartbeat\n\n"
            continue
        if line == b"":
            # EOF — process finished
            break
        yield f"data: {line.decode(errors='replace').rstrip()}\n\n"

    # Process finished — report final status
    final_status = "COMPLETE" if (process.returncode == 0) else "FAILED"
    yield f"event: status\ndata: {final_status}\n\n"


def cancel_run(run_id: str) -> None:
    """Send SIGTERM to a running process and mark it FAILED in the DB."""
    process = _processes.get(run_id)
    if process is not None:
        try:
            os.kill(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        _processes.pop(run_id, None)
    _update_status(run_id, "FAILED")
