import pytest

from crucible.config import REPO_ROOT, get_settings
from crucible.tasks.loader import load_suite


@pytest.fixture()
def settings(tmp_path):
    return get_settings(tmp_path / "home")


@pytest.fixture(scope="session")
def vend_tasks():
    tasks = load_suite(REPO_ROOT / "tasks", "vend")
    assert len(tasks) == 10
    return tasks


@pytest.fixture(scope="session")
def task_by_id(vend_tasks):
    return {task.id: task for task in vend_tasks}
