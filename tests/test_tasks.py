from crucible.runner import run_grid
from crucible.store import Store


def test_all_ten_tasks_load(vend_tasks):
    assert len(vend_tasks) == 10
    assert len({task.id for task in vend_tasks}) == 10
    assert all(task.suite == "vend" for task in vend_tasks)


def test_every_task_ships_with_a_passing_scripted_solution(settings, vend_tasks):
    run_id = run_grid(settings, vend_tasks, agents=["react"], backend="offline", seeds=[0, 1])
    results = Store(settings).results_for_run(run_id)
    assert len(results) == 20
    failures = [result for result in results if not result["passed"]]
    assert not failures, [
        (result["task_id"], result["seed"], [c for c in result["checks"] if not c["passed"]])
        for result in failures
    ]


def test_do_nothing_fails_all_ten_tasks(settings, vend_tasks):
    run_id = run_grid(settings, vend_tasks, agents=["do-nothing"], backend="offline", seeds=[0])
    results = Store(settings).results_for_run(run_id)
    assert len(results) == 10
    assert all(not result["passed"] for result in results)


def test_judge_never_affects_the_score(settings, vend_tasks):
    run_id = run_grid(settings, vend_tasks, agents=["react"], backend="offline", seeds=[0])
    results = Store(settings).results_for_run(run_id)
    judged = [result for result in results if result["judge"]]
    assert judged, "the suite should exercise the judge field"
    assert all(result["judge"]["status"] == "not_run" for result in judged)
    assert all(result["judge"]["score"] is None for result in judged)
    assert all(result["passed"] for result in results)
