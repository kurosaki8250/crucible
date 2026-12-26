from crucible.scoring.aggregate import (
    bootstrap_ci,
    paired_difference,
    task_pass_rates,
    weighted_score,
)


def trials(agent="a"):
    return [
        {"task_id": "t1", "agent": agent, "passed": True, "status": "ok"},
        {"task_id": "t1", "agent": agent, "passed": True, "status": "ok"},
        {"task_id": "t2", "agent": agent, "passed": False, "status": "ok"},
        {"task_id": "t2", "agent": agent, "passed": False, "status": "ok"},
        {"task_id": "t3", "agent": agent, "passed": False, "status": "error"},
    ]


def test_task_pass_rates_exclude_errors():
    rates = task_pass_rates(trials())
    assert rates["t1"]["score"] == 1.0
    assert rates["t2"]["score"] == 0.0
    assert "t3" not in rates  # an errored task is not a zero, it is unknown


def test_weighted_score():
    rates = task_pass_rates(trials())
    assert weighted_score(rates, {"t1": 3, "t2": 1}) == 0.75


def test_bootstrap_interval_brackets_estimate():
    rates = task_pass_rates(trials())
    lo, hi = bootstrap_ci(rates, {"t1": 1, "t2": 1}, resamples=200)
    assert lo <= 0.5 <= hi
    assert lo <= hi


def test_paired_difference_is_zero_for_identical_runs():
    rates = task_pass_rates(trials())
    diff = paired_difference(rates, rates, resamples=100)
    assert diff["delta"] == 0.0
    assert not diff["conclusive"]


def test_paired_difference_detects_clear_gap():
    # Ten seeds per task: with only one seed per task, the same 4/4 vs 0/4
    # result is not conclusive under a hierarchical bootstrap.
    good = task_pass_rates(
        [
            {"task_id": task_id, "agent": "a", "passed": True, "status": "ok"}
            for task_id in ("t1", "t2", "t3", "t4")
            for _ in range(10)
        ]
    )
    bad = task_pass_rates(
        [
            {"task_id": task_id, "agent": "b", "passed": False, "status": "ok"}
            for task_id in ("t1", "t2", "t3", "t4")
            for _ in range(10)
        ]
    )
    diff = paired_difference(good, bad, resamples=200)
    assert diff["delta"] == 1.0
    assert diff["conclusive"]


def test_paired_difference_respects_weights():
    a = task_pass_rates(
        [
            {"task_id": "t1", "agent": "a", "passed": True, "status": "ok"},
            {"task_id": "t2", "agent": "a", "passed": False, "status": "ok"},
        ]
    )
    b = task_pass_rates(
        [
            {"task_id": "t1", "agent": "b", "passed": False, "status": "ok"},
            {"task_id": "t2", "agent": "b", "passed": False, "status": "ok"},
        ]
    )
    assert paired_difference(a, b, resamples=50)["delta"] == 0.5
    assert paired_difference(a, b, weights={"t1": 3, "t2": 1}, resamples=50)["delta"] == 0.75
