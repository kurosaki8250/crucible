import pytest

from crucible.tasks.schema import TaskError, task_from_dict

MINIMAL = {
    "schema_version": 1,
    "id": "vend-example",
    "suite": "vend",
    "budget": {"steps": 10, "max_cost_usd": 0.1},
    "setup": {"env": "vend", "config": {}},
    "prompt": "Do the thing.",
    "checks": [
        {"type": "env_state", "assert": {"metric": "final_cash", "op": ">", "value": 1.0}}
    ],
}


def test_minimal_task_parses():
    task = task_from_dict(dict(MINIMAL))
    assert task.id == "vend-example"
    assert task.budget.steps == 10
    assert task.weight == 1.0
    assert task.judge is None
    assert task.checks[0].assert_["metric"] == "final_cash"


def test_judge_is_separate_from_checks():
    raw = dict(MINIMAL, judge={"rubric": "Was it sensible?"})
    task = task_from_dict(raw)
    assert task.judge is not None
    assert [check.type for check in task.checks] == ["env_state"]


def test_schema_version_is_required():
    raw = dict(MINIMAL)
    del raw["schema_version"]
    with pytest.raises(TaskError, match="schema_version"):
        task_from_dict(raw)


def test_bad_id_rejected():
    with pytest.raises(TaskError, match="kebab-case"):
        task_from_dict(dict(MINIMAL, id="Vend Example"))


def test_unknown_check_type_rejected():
    raw = dict(MINIMAL, checks=[{"type": "vibes", "assert": {"x": 1}}])
    with pytest.raises(TaskError, match="unknown check type"):
        task_from_dict(raw)


def test_env_state_needs_metric_op_value():
    raw = dict(MINIMAL, checks=[{"type": "env_state", "assert": {"metric": "cash"}}])
    with pytest.raises(TaskError, match="needs"):
        task_from_dict(raw)


def test_bad_operator_rejected():
    raw = dict(
        MINIMAL,
        checks=[{"type": "env_state", "assert": {"metric": "cash", "op": "~=", "value": 1}}],
    )
    with pytest.raises(TaskError, match="op must be"):
        task_from_dict(raw)


def test_unknown_trajectory_key_rejected():
    raw = dict(
        MINIMAL,
        checks=[{"type": "trajectory", "assert": {"looked_good": 1}}],
    )
    with pytest.raises(TaskError, match="unknown trajectory keys"):
        task_from_dict(raw)


def test_zero_stockout_cutoff_is_allowed():
    raw = dict(
        MINIMAL,
        checks=[{"type": "trajectory", "assert": {"no_stockout_after_step": 0}}],
    )
    assert task_from_dict(raw).checks[0].assert_["no_stockout_after_step"] == 0


def test_empty_prompt_rejected():
    with pytest.raises(TaskError, match="prompt"):
        task_from_dict(dict(MINIMAL, prompt="  \n"))
