from crucible.scoring.checks import evaluate_budget, evaluate_check
from crucible.tasks.schema import Check, task_from_dict

TASK = task_from_dict(
    {
        "schema_version": 1,
        "id": "vend-checks",
        "suite": "vend",
        "budget": {"steps": 10, "max_cost_usd": 0.01, "timeout_s": 5},
        "setup": {"env": "vend"},
        "prompt": "x",
        "checks": [
            {"type": "env_state", "assert": {"metric": "final_cash", "op": ">", "value": 40}}
        ],
    }
)


def state(**overrides):
    base = {
        "final_cash": 50.0,
        "cash": 50.0,
        "stockouts": 0,
        "stockout_steps": [],
    }
    base.update(overrides)
    return base


def test_env_state_pass_and_fail():
    check = TASK.checks[0]
    assert evaluate_check(check, state(final_cash=41), []).passed
    assert not evaluate_check(check, state(final_cash=40), []).passed


def test_env_state_missing_metric_fails_cleanly():
    check = Check(type="env_state", assert_={"metric": "nope", "op": ">", "value": 1})
    result = evaluate_check(check, state(), [])
    assert not result.passed
    assert "check error" in result.detail


def test_trajectory_min_steps():
    check = Check(type="trajectory", assert_={"min_steps": 3})
    assert evaluate_check(check, state(), [1, 2, 3]).passed
    assert not evaluate_check(check, state(), [1, 2]).passed


def test_trajectory_no_stockout_after_step():
    check = Check(type="trajectory", assert_={"no_stockout_after_step": 10})
    assert evaluate_check(check, state(stockout_steps=[2, 10]), []).passed
    assert not evaluate_check(check, state(stockout_steps=[2, 11]), []).passed


def test_trajectory_max_stockouts():
    check = Check(type="trajectory", assert_={"max_stockouts": 2})
    assert evaluate_check(check, state(stockouts=2), []).passed
    assert not evaluate_check(check, state(stockouts=3), []).passed


def test_min_steps_blocks_early_finish_gaming():
    check = Check(type="trajectory", assert_={"min_steps": 20})
    # One step and a high final cash must not satisfy a trajectory check.
    assert not evaluate_check(check, state(final_cash=999), [1]).passed


def test_budget_reasons():
    ok, reasons = evaluate_budget(TASK, {"steps": [1] * 11}, 0.0, 1.0)
    assert not ok and "steps" in reasons[0]
    ok, reasons = evaluate_budget(TASK, {"steps": [1]}, 0.02, 1.0)
    assert not ok and "cost" in reasons[0]
    ok, reasons = evaluate_budget(TASK, {"steps": [1]}, 0.0, 6.0)
    assert not ok and "wall" in reasons[0]
    ok, reasons = evaluate_budget(TASK, {"steps": [1]}, 0.0, 1.0)
    assert ok and reasons == []
