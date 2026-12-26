"""Discover and parse task YAML files."""

from __future__ import annotations

from pathlib import Path

import yaml

from crucible.tasks.schema import Task, TaskError, task_from_dict


def load_task(path: str | Path) -> Task:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TaskError(f"{path}: file not found") from exc
    except yaml.YAMLError as exc:
        raise TaskError(f"{path}: invalid YAML: {exc}") from exc
    if raw is None:
        raise TaskError(f"{path}: empty task file")
    task = task_from_dict(raw, source=str(path))
    return task


def load_suite(tasks_dir: str | Path, suite: str) -> list[Task]:
    if suite.startswith((".", "_")):
        raise TaskError(f"{suite!r}: suite names must not start with '.' or '_'")
    root = Path(tasks_dir).resolve()
    suite_dir = (root / suite).resolve()
    if root != suite_dir and root not in suite_dir.parents:
        raise TaskError(f"{suite!r}: suite path escapes {root}")
    if not suite_dir.is_dir():
        raise TaskError(f"{suite_dir}: no such suite directory")
    tasks = [load_task(path) for path in sorted(suite_dir.glob("*.yaml"))]
    if not tasks:
        raise TaskError(f"{suite_dir}: suite contains no tasks")
    for task in tasks:
        if task.suite != suite:
            raise TaskError(
                f"{task.source}: suite field {task.suite!r} does not match directory {suite!r}"
            )
    return tasks


def load_all(tasks_dir: str | Path) -> dict[str, list[Task]]:
    root = Path(tasks_dir)
    if not root.is_dir():
        raise TaskError(f"{root}: tasks directory not found")
    suites = [
        path.name
        for path in sorted(root.iterdir())
        if path.is_dir() and not path.name.startswith((".", "_"))
    ]
    return {suite: load_suite(root, suite) for suite in suites}
