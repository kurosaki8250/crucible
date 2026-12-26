"""Task registry: the one place that knows where tasks live."""

from __future__ import annotations

from pathlib import Path

from crucible.tasks.loader import load_suite
from crucible.tasks.schema import Task, TaskError


class Registry:
    def __init__(self, tasks_dir: str | Path):
        self.tasks_dir = Path(tasks_dir)
        self._cache: dict[str, list[Task]] = {}

    def suite(self, name: str) -> list[Task]:
        if name not in self._cache:
            self._cache[name] = load_suite(self.tasks_dir, name)
        return self._cache[name]

    def suites(self) -> list[str]:
        return sorted(
            path.name
            for path in self.tasks_dir.iterdir()
            if path.is_dir() and not path.name.startswith((".", "_"))
        )

    def all(self) -> list[Task]:
        tasks: list[Task] = []
        for name in self.suites():
            tasks.extend(self.suite(name))
        return tasks

    def by_id(self, task_id: str) -> Task:
        for task in self.all():
            if task.id == task_id:
                return task
        raise TaskError(f"unknown task id {task_id!r}")

    def select(self, suite: str, ids: list[str] | None = None) -> list[Task]:
        tasks = self.suite(suite)
        if not ids:
            return tasks
        wanted = set(ids)
        selected = [task for task in tasks if task.id in wanted]
        missing = wanted - {task.id for task in selected}
        if missing:
            raise TaskError(f"unknown task ids in suite {suite!r}: {sorted(missing)}")
        return selected
