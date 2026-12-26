"""SQLite index + content-addressed files.

Two kinds of artefact live here:

* ``trajectories/<gen_key>.json`` — the expensive half (model calls). Keyed by
  everything that can change what the model was asked, but deliberately *not*
  the checks, so editing a check reuses the trajectory.
* ``results/<trial_id>.json`` — the cheap half (scores). Embeds the trajectory
  so a result is self-contained and reviewable.

SQLite holds an index for fast queries; the JSON files are the source of truth.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from crucible.config import Settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    created    TEXT NOT NULL,
    suite      TEXT,
    agents     TEXT,
    backend    TEXT,
    meta       TEXT
);
CREATE TABLE IF NOT EXISTS trials (
    trial_id   TEXT PRIMARY KEY,
    run_id     TEXT NOT NULL,
    gen_key    TEXT NOT NULL,
    task_id    TEXT NOT NULL,
    suite      TEXT NOT NULL,
    agent      TEXT NOT NULL,
    backend    TEXT NOT NULL,
    model      TEXT,
    seed       INTEGER NOT NULL,
    status     TEXT NOT NULL,
    passed     INTEGER NOT NULL,
    cost_usd   REAL NOT NULL,
    latency_s  REAL NOT NULL,
    created    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trials_run ON trials(run_id);
CREATE INDEX IF NOT EXISTS idx_trials_gen ON trials(gen_key);
"""


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.ensure_dirs()
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.settings.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @staticmethod
    def _write_json(path: Path, payload: dict) -> None:
        """Write atomically so an interrupted run cannot corrupt JSON artefacts."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    # ------------------------------------------------------------------ runs

    def create_run(
        self, run_id: str, *, suite: str, agents: list[str], backend: str, meta: dict
    ) -> None:
        from crucible.util import canonical_json, utc_now

        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs(run_id, created, suite, agents, backend, meta) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, utc_now(), suite, ",".join(agents), backend, canonical_json(meta)),
            )
            conn.commit()

    def latest_run_id(self) -> str | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT run_id FROM runs ORDER BY created DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return row["run_id"] if row else None

    def run_meta(self, run_id: str) -> dict | None:
        from crucible.util import extract_json

        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        meta = dict(row)
        meta["meta"] = extract_json(meta.get("meta") or "{}") or {}
        return meta

    # ---------------------------------------------------------- trajectories

    def trajectory_path(self, gen_key: str) -> Path:
        return self.settings.trajectories_dir / f"{gen_key}.json"

    def has_trajectory(self, gen_key: str) -> bool:
        return self.trajectory_path(gen_key).is_file()

    def save_trajectory(self, gen_key: str, trajectory: dict) -> Path:
        path = self.trajectory_path(gen_key)
        self._write_json(path, trajectory)
        return path

    def load_trajectory(self, gen_key: str) -> dict | None:
        path = self.trajectory_path(gen_key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    # --------------------------------------------------------------- results

    def result_path(self, trial_id: str) -> Path:
        return self.settings.results_dir / f"{trial_id}.json"

    def save_result(self, result: dict) -> Path:
        path = self.result_path(result["trial_id"])
        self._write_json(path, result)
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO trials(trial_id, run_id, gen_key, task_id, suite, "
                "agent, backend, model, seed, status, passed, cost_usd, latency_s, created) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    result["trial_id"],
                    result["run_id"],
                    result["gen_key"],
                    result["task_id"],
                    result["suite"],
                    result["agent"],
                    result["backend"],
                    result.get("model", ""),
                    int(result["seed"]),
                    result["status"],
                    int(bool(result["passed"])),
                    float(result.get("cost_usd", 0.0)),
                    float(result.get("latency_s", 0.0)),
                    result["created"],
                ),
            )
            conn.commit()
        return path

    def load_result(self, trial_id: str) -> dict | None:
        path = self.result_path(trial_id)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def results_for_run(self, run_id: str) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT trial_id FROM trials WHERE run_id = ? ORDER BY task_id, agent, seed",
                (run_id,),
            ).fetchall()
        results = [self.load_result(row["trial_id"]) for row in rows]
        return [result for result in results if result is not None]
